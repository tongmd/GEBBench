#!/usr/bin/env python3
"""Track 3 (B1 & B2): Unified runner for Controlled Ablations on the 210 linked
scene-to-story questions.

Supports any OpenAI-compatible API (ChatAnywhere, OpenRouter, or local tom/kiti vLLM).
Auto-loads CHATANYWHERE_BASE_URL / CHATANYWHERE_API_KEY from arr2027/.env.local
unless overridden via --base / --key.

Arms executed:
  1. direct_nomenu         (1 call, no menu)
  2. same_menu_direct      (1 call, exact 4-motif operational menu)
  3. cot_label_then_match  (1 call, same menu + explicit self-label then choice)
  4. indep_scene_id        (1 call/scene, same 4-motif menu)
  5. indep_story_id        (deduplicated story calls, same 4-motif menu)
  6. decomposed_model_sel  (final call giving model its own independent labels -> choice)
  7. xv_scene_thm_prose    (B2 explicitness control: symbol-stripped prose theorems)

Also computes deterministic `label_equality_match` AND conditional accuracy
`P(arm correct | all 5 independent IDs correct)` on the EXACT same 210 questions!

Usage:
  python3 arr2027/controls/run_controls.py --model gpt-6-luna --tag ca_gpt-6-luna
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

DIR = Path(__file__).resolve().parent
ARR = DIR.parent
REPO = ARR.parent
RES_DIR = DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def load_env_local():
    env_file = ARR / ".env.local"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_IMG_CACHE: Dict[str, str] = {}


def img_b64(rel_path: str, max_side: int = 896) -> str:
    if rel_path not in _IMG_CACHE:
        im = Image.open(REPO / rel_path).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        _IMG_CACHE[rel_path] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return _IMG_CACHE[rel_path]


def call_chat(base: str, key: str, model: str, text: str, image_rel: Optional[str] = None,
              max_tokens: int = 8192, retries: int = 4) -> Dict[str, Any]:
    content: Any
    if image_rel:
        content = [
            {"type": "image_url", "image_url": {"url": img_b64(image_rel)}},
            {"type": "text", "text": text},
        ]
    else:
        content = text

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    url = base.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    last_err = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            raw = msg.get("content") or ""
            usage = body.get("usage") or {}
            if not raw.strip():
                last_err = "empty_content"
                # Bump max_tokens if reasoning exhausted budget
                if "max_tokens" in payload and payload["max_tokens"] < 16384:
                    payload["max_tokens"] = 16384
                    data = json.dumps(payload).encode("utf-8")
                elif "max_completion_tokens" in payload and payload["max_completion_tokens"] < 16384:
                    payload["max_completion_tokens"] = 16384
                    data = json.dumps(payload).encode("utf-8")
                time.sleep(1.5 * (attempt + 1))
                continue
            return {
                "ok": True,
                "raw": raw,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "latency_s": round(time.time() - t0, 3),
            }
        except Exception as e:
            last_err = str(e)
            # Some reasoning models reject temperature=0 or require max_completion_tokens
            if "temperature" in last_err.lower() and "temperature" in payload:
                payload.pop("temperature", None)
                data = json.dumps(payload).encode("utf-8")
            elif "max_completion_tokens" in last_err.lower() and "max_tokens" in payload:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                data = json.dumps(payload).encode("utf-8")
            time.sleep(2.0 * (attempt + 1))
    return {"ok": False, "raw": "", "error": last_err, "prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0}


def parse_json_field(raw: str, key: str, allowed: List[str]) -> Optional[str]:
    if not raw:
        return None
    # Strip spurious newlines/CRs injected inside JSON strings/keys (e.g., Gemini '{"motif\n_id": "alternation"}')
    cleaned = re.sub(r'"([^"]*)"', lambda m: '"' + re.sub(r'[\r\n]+', '', m.group(1)).strip() + '"', raw)
    # Try fenced or bare JSON blocks (last JSON wins if CoT precedes it)
    candidates = re.findall(r"\{[^{}]*\}", cleaned, flags=re.S)
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            # Match key ignoring whitespace/case
            for k, val in obj.items():
                if re.sub(r"\s+", "", str(k)).lower() == key.lower() and isinstance(val, str):
                    v = re.sub(r"\s+", "_", val.strip()) if "_" in allowed[0] else val.strip()
                    if val.strip() in allowed:
                        return val.strip()
                    if v in allowed:
                        return v
                    if val.strip().upper() in allowed:
                        return val.strip().upper()
                    if val.strip().lower() in allowed:
                        return val.strip().lower()
        except Exception:
            pass
    # Fallback regex tolerating whitespace/newlines inside key
    m = re.search(rf'"{key}"\s*:\s*"([^"]+)"', cleaned, flags=re.S | re.I)
    if m:
        v = m.group(1).strip()
        if v in allowed:
            return v
        if v.upper() in allowed:
            return v.upper()
        if v.lower() in allowed:
            return v.lower()
    return None


def fmt_options(opts: Dict[str, str]) -> str:
    return "\n\n".join(f"[{k}]\n{opts[k]}" for k in ("A", "B", "C", "D"))


def run_arm(name: str, tasks: List[Tuple[str, str, Optional[str], str, List[str], str]],
            cache: Dict[str, Dict], base: str, key: str, model: str, workers: int,
            save_fn, max_tokens: int = 8192):
    """tasks: list of (record_id, prompt, image_rel, json_key, allowed, gold_answer)"""
    # Re-parse any existing non-empty cached records with latest parser first!
    for rid, _p, _img, jkey, allowed, gold in tasks:
        if rid in cache and cache[rid].get("raw", "").strip():
            pred = parse_json_field(cache[rid]["raw"], jkey, allowed)
            cache[rid]["pred"] = pred
            cache[rid]["correct"] = (pred == gold)
            cache[rid]["ok"] = True
    todo = [t for t in tasks if t[0] not in cache or not cache[t[0]].get("ok") or not cache[t[0]].get("raw", "").strip()]
    print(f"[{name}] total={len(tasks)} cached={len(tasks)-len(todo)} todo={len(todo)}", flush=True)
    if not todo:
        return

    def _work(t):
        rid, prompt, img, jkey, allowed, gold = t
        r = call_chat(base, key, model, prompt, image_rel=img, max_tokens=max_tokens)
        pred = parse_json_field(r["raw"], jkey, allowed)
        r["id"] = rid
        r["arm"] = name
        r["answer"] = gold
        r["pred"] = pred
        r["correct"] = (pred == gold)
        return r

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, t) for t in todo]
        for fut in as_completed(futs):
            r = fut.result()
            cache[r["id"]] = r
            done += 1
            if done % 25 == 0 or done == len(todo):
                acc = sum(1 for t in tasks if cache.get(t[0], {}).get("correct")) / len(tasks)
                print(f"  [{name}] {done}/{len(todo)} done | running acc={acc:.3f}", flush=True)
                save_fn()


def main():
    load_env_local()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("CHATANYWHERE_BASE_URL", "https://api.chatanywhere.tech/v1"))
    ap.add_argument("--key", default=os.environ.get("CHATANYWHERE_API_KEY", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="Limit paired questions (0=all 210)")
    ap.add_argument("--arms", default="all", help="Comma-separated arms or 'all'")
    args = ap.parse_args()
    if not args.key:
        raise SystemExit("Missing API key (--key or CHATANYWHERE_API_KEY)")

    data = json.loads((DIR / "control_items.json").read_text())
    pqs = data["paired_questions"]
    if args.limit > 0:
        pqs = pqs[:args.limit]
    needed_skeys = {sk for q in pqs for sk in q["story_keys"].values()}
    story_calls = [s for s in data["unique_story_calls"] if s["story_key"] in needed_skeys]

    out_path = RES_DIR / f"{args.tag}.json"
    if out_path.exists():
        store = json.loads(out_path.read_text())
    else:
        store = {"model": args.model, "base": args.base, "tag": args.tag, "records": {}}
    recs = store["records"]

    def save():
        out_path.write_text(json.dumps(store, indent=2))

    selected_arms = set(args.arms.split(",")) if args.arms != "all" else {
        "direct_nomenu", "same_menu_direct", "cot_label_then_match",
        "indep_scene_id", "indep_story_id", "decomposed_model_sel", "xv_scene_thm_prose"
    }

    # 1. direct_nomenu
    if "direct_nomenu" in selected_arms:
        tasks = []
        for q in pqs:
            p = (
                "The composition of this image realizes an abstract structure. Exactly one of the "
                "four short stories below is told in a way that realizes the same structure as the "
                "image. Pick it.\n\n" + fmt_options(q["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            )
            tasks.append((f"direct_nomenu|{q['qid']}", p, q["image"], "choice", ["A", "B", "C", "D"], q["answer_letter"]))
        run_arm("direct_nomenu", tasks, recs, args.base, args.key, args.model, args.workers, save)

    # 2. same_menu_direct (THE critical information-matched control!)
    if "same_menu_direct" in selected_arms:
        tasks = []
        for q in pqs:
            p = (
                "The composition of this image realizes one of the four abstract structural motifs "
                "defined below. Exactly one of the four short stories below realizes the same motif "
                "as the image. Pick that story.\n\n"
                "Candidate structural motifs and definitions:\n" + q["menu_text"] + "\n\n"
                "Candidate stories:\n" + fmt_options(q["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            )
            tasks.append((f"same_menu_direct|{q['qid']}", p, q["image"], "choice", ["A", "B", "C", "D"], q["answer_letter"]))
        run_arm("same_menu_direct", tasks, recs, args.base, args.key, args.model, args.workers, save)

    # 3. cot_label_then_match (1-call explicit self-decomposition with same menu)
    if "cot_label_then_match" in selected_arms:
        tasks = []
        for q in pqs:
            p = (
                "The composition of this image and each of the four candidate stories below realize "
                "one of the four abstract structural motifs defined here:\n" + q["menu_text"] + "\n\n"
                "Step 1: Identify which motif the image realizes.\n"
                "Step 2: Identify which motif each story [A], [B], [C], [D] realizes.\n"
                "Step 3: Select the letter (A-D) whose motif matches the image.\n\n"
                "Candidate stories:\n" + fmt_options(q["options"]) +
                '\n\nEnd with a single JSON object: {"scene_motif": "...", "story_motifs": {"A":"...","B":"...","C":"...","D":"..."}, "choice": "A|B|C|D"}'
            )
            tasks.append((f"cot_label_then_match|{q['qid']}", p, q["image"], "choice", ["A", "B", "C", "D"], q["answer_letter"]))
        run_arm("cot_label_then_match", tasks, recs, args.base, args.key, args.model, args.workers, save, max_tokens=8192)

    # 4. indep_scene_id (4-way, same menu)
    if "indep_scene_id" in selected_arms:
        tasks = []
        for q in pqs:
            p = (
                "The composition of this image realizes one of the four abstract structural motifs "
                "defined below. Pick the motif it realizes.\n\n"
                "Options:\n" + q["menu_text"] +
                '\n\nOutput JSON only (no code block): {"motif_id": "..."}'
            )
            tasks.append((f"indep_scene_id|{q['qid']}", p, q["image"], "motif_id", q["candidate_motifs"], q["source_motif"]))
        run_arm("indep_scene_id", tasks, recs, args.base, args.key, args.model, args.workers, save)

    # 5. indep_story_id (deduplicated 4-way, same menu)
    if "indep_story_id" in selected_arms:
        tasks = []
        for sc in story_calls:
            p = (
                "The telling and structural organization of the short story below realize one of the "
                "four abstract structural motifs defined below. Pick the motif it realizes.\n\n"
                "Story:\n" + sc["text"] + "\n\n"
                "Options:\n" + sc["menu_text"] +
                '\n\nOutput JSON only (no code block): {"motif_id": "..."}'
            )
            tasks.append((f"indep_story_id|{sc['story_key']}", p, None, "motif_id", sc["candidate_motifs"], sc["answer"]))
        run_arm("indep_story_id", tasks, recs, args.base, args.key, args.model, args.workers, save)

    # 6. decomposed_model_sel (model selects A-D given its own independent labels + items)
    if "decomposed_model_sel" in selected_arms:
        tasks = []
        for q in pqs:
            s_pred = recs.get(f"indep_scene_id|{q['qid']}", {}).get("pred") or "UNKNOWN"
            st_preds = {
                L: (recs.get(f"indep_story_id|{q['story_keys'][L]}", {}).get("pred") or "UNKNOWN")
                for L in ("A", "B", "C", "D")
            }
            p = (
                "You previously inspected this image and each of the four candidate stories separately "
                "and assigned the following structural motif labels:\n"
                f"- Image predicted motif: {s_pred}\n"
                f"- Story [A] predicted motif: {st_preds['A']}\n"
                f"- Story [B] predicted motif: {st_preds['B']}\n"
                f"- Story [C] predicted motif: {st_preds['C']}\n"
                f"- Story [D] predicted motif: {st_preds['D']}\n\n"
                "Using both the image, the stories below, and your independent assessments, choose "
                "the single story (A-D) that realizes the same abstract structure as the image.\n\n"
                + fmt_options(q["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            )
            tasks.append((f"decomposed_model_sel|{q['qid']}", p, q["image"], "choice", ["A", "B", "C", "D"], q["answer_letter"]))
        run_arm("decomposed_model_sel", tasks, recs, args.base, args.key, args.model, args.workers, save)

    # 7. B2: xv_scene_thm_prose (symbol-stripped theorem matching)
    if "xv_scene_thm_prose" in selected_arms:
        tasks = []
        for q in pqs:
            if not q.get("xvt_options_prose"):
                continue
            p = (
                "The composition of this image realizes an abstract structure. Exactly one of the "
                "four plain-language mathematical descriptions below characterizes the same structure "
                "as the image. Pick it.\n\n" + fmt_options(q["xvt_options_prose"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            )
            tasks.append((f"xv_scene_thm_prose|{q['qid']}", p, q["image"], "choice", ["A", "B", "C", "D"], q["xvt_answer_letter"]))
        run_arm("xv_scene_thm_prose", tasks, recs, args.base, args.key, args.model, args.workers, save)

    # Compute summary & paired conditional breakdown
    summary = {}
    for arm in ["direct_nomenu", "same_menu_direct", "cot_label_then_match",
                "indep_scene_id", "decomposed_model_sel", "xv_scene_thm_prose"]:
        rs = [recs.get(f"{arm}|{q['qid']}") for q in pqs]
        rs = [r for r in rs if r is not None]
        if rs:
            summary[arm] = {
                "n": len(rs),
                "acc": round(sum(1 for r in rs if r["correct"]) / len(rs), 4),
                "avg_completion_tokens": round(sum(r.get("completion_tokens", 0) for r in rs) / len(rs), 1),
            }

    # Deterministic label-equality matching + All-correct-ID conditional accuracy
    det_correct = 0
    det_abstain = 0
    all_id_ok_qids = []
    for q in pqs:
        sr = recs.get(f"indep_scene_id|{q['qid']}")
        sts = {L: recs.get(f"indep_story_id|{q['story_keys'][L]}") for L in ("A", "B", "C", "D")}
        if sr and all(sts.values()):
            sp = sr.get("pred")
            matches = [L for L, r in sts.items() if sp and r.get("pred") == sp]
            if len(matches) == 1:
                if matches[0] == q["answer_letter"]:
                    det_correct += 1
            else:
                det_abstain += 1
            if sr["correct"] and all(r["correct"] for r in sts.values()):
                all_id_ok_qids.append(q["qid"])

    if len(pqs) > 0 and f"indep_scene_id|{pqs[0]['qid']}" in recs:
        summary["label_equality_deterministic"] = {
            "n": len(pqs),
            "acc": round(det_correct / len(pqs), 4),
            "abstentions": det_abstain,
        }
        cov = len(all_id_ok_qids) / len(pqs)
        cond = {"coverage": round(cov, 4), "n_all_id_correct": len(all_id_ok_qids)}
        for arm in ["direct_nomenu", "same_menu_direct", "cot_label_then_match", "decomposed_model_sel"]:
            if all_id_ok_qids and f"{arm}|{all_id_ok_qids[0]}" in recs:
                c_acc = sum(1 for qid in all_id_ok_qids if recs[f"{arm}|{qid}"]["correct"]) / len(all_id_ok_qids)
                cond[f"{arm}_given_all_id"] = round(c_acc, 4)
        summary["conditional_on_all_id_correct"] = cond

    store["summary"] = summary
    save()
    print("\n=== B1/B2 CONTROL SUMMARY ===", args.tag)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
