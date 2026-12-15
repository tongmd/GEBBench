#!/usr/bin/env python3
"""Track 4 (A1-A5) & Track 5 (D1): Unified runner & analyzer for the full
Categorical Computation Suite (CatLab v2 + Yoneda Exec + Synthesis + Nuisance Scaling).

Auto-loads CHATANYWHERE_BASE_URL / CHATANYWHERE_API_KEY from arr2027/.env.local.
Resumable per-model JSON cache in arr2027/catlab_v2/results/<tag>.json.

Usage:
  python3 arr2027/catlab_v2/run_catlab_v2.py --model gpt-6-luna --tag ca_gpt-6-luna
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
ARR = ROOT.parent
REPO = ARR.parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ARR / "controls"))
from run_controls import call_chat, fmt_options, load_env_local, parse_json_field  # noqa: E402
sys.path.insert(0, str(ROOT))
from build_synthesis_and_scaling import verify_synthesis_output  # noqa: E402
sys.path.insert(0, str(ARR))
from category_spec import MOTIFS  # noqa: E402


def extract_last_json(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    # Strip markdown code fences and spurious newlines injected inside JSON strings/keys
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "")
    cleaned = re.sub(r'"([^"]*)"', lambda m: '"' + re.sub(r'[\r\n]+', ' ', m.group(1)).strip() + '"', cleaned)
    # Also strip spaces inside JSON key names like "motif _id" or "answer "
    cleaned = re.sub(r'"([A-Za-z0-9_\s]+)"\s*:', lambda m: '"' + re.sub(r'\s+', '', m.group(1)) + '":', cleaned)
    # Find balanced JSON object from the right
    starts = [m.start() for m in re.finditer(r"\{", cleaned)]
    for s in reversed(starts):
        sub = cleaned[s:]
        for e in range(len(sub), 0, -1):
            if sub[e - 1] == "}":
                try:
                    obj = json.loads(sub[:e])
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    pass
    return None


def parse_exact_answer(raw: str, answer_type: str) -> Optional[str]:
    obj = extract_last_json(raw)
    if obj and "answer" in obj:
        v = str(obj["answer"]).strip().upper()
        if answer_type == "int":
            m = re.search(r"-?\d+", v)
            return m.group(0) if m else None
        return v
    # Fallback regex
    m = re.search(r'"answer"\s*:\s*"?([^"\n,}]+)"?', raw)
    if m:
        v = m.group(1).strip().upper()
        if answer_type == "int":
            mm = re.search(r"-?\d+", v)
            return mm.group(0) if mm else None
        return v
    return None


def run_batch(name: str, jobs: List[Dict], cache: Dict[str, Dict],
              base: str, key: str, model: str, workers: int, save_fn):
    todo = [j for j in jobs if j["rid"] not in cache or not cache[j["rid"]].get("ok") or not cache[j["rid"]].get("raw", "").strip()]
    print(f"[{name}] total={len(jobs)} cached={len(jobs)-len(todo)} todo={len(todo)}", flush=True)
    if not todo:
        return

    def _work(j):
        r = call_chat(base, key, model, j["prompt"], image_rel=j.get("image"),
                      max_tokens=j.get("max_tokens", 8192))
        mode = j["mode"]
        if mode == "choice":
            pred = parse_json_field(r["raw"], j["jkey"], j["allowed"])
            r["pred"] = pred
            r["correct"] = (pred == j["answer"])
        elif mode == "exact":
            pred = parse_exact_answer(r["raw"], j["answer_type"])
            r["pred"] = pred
            r["correct"] = (pred == str(j["answer"]).upper())
        elif mode == "synthesis":
            obj = extract_last_json(r["raw"])
            ver = verify_synthesis_output(j["item"], obj)
            r["pred"] = obj
            r["verify"] = ver
            r["correct"] = bool(ver.get("passed"))
        r["id"] = j["rid"]
        r["suite"] = name
        r["answer"] = j.get("answer")
        if "meta" in j:
            r["meta"] = j["meta"]
        return r

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, j) for j in todo]
        for fut in as_completed(futs):
            r = fut.result()
            cache[r["id"]] = r
            done += 1
            if done % 30 == 0 or done == len(todo):
                acc = sum(1 for j in jobs if cache.get(j["rid"], {}).get("correct")) / len(jobs)
                print(f"  [{name}] {done}/{len(todo)} done | running acc={acc:.3f}", flush=True)
                save_fn()


def main():
    load_env_local()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("CHATANYWHERE_BASE_URL", "https://api.chatanywhere.tech/v1"))
    ap.add_argument("--key", default=os.environ.get("CHATANYWHERE_API_KEY", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--suites", default="all",
                    help="Comma-separated: endpoint_id,square_thm,square_story_twins,id_vs_change,inverse_thm,composition_thm,composition_story,yoneda_exec,synthesis,nuisance_scaling")
    ap.add_argument("--max-seeds", type=int, default=12, help="Use first K seeds (default 12 = full)")
    args = ap.parse_args()
    if not args.key:
        raise SystemExit("Missing API key")

    all_suites = {
        "endpoint_id", "square_thm", "square_story_twins", "id_vs_change",
        "inverse_thm", "composition_thm", "composition_story",
        "yoneda_exec", "synthesis", "nuisance_scaling",
    }
    suites = all_suites if args.suites == "all" else set(args.suites.split(","))

    cat = json.loads((ROOT / "catlab_v2_items.json").read_text())
    yon = json.loads((ROOT / "yoneda_exec_items.json").read_text())
    syn = json.loads((ROOT / "synthesis_items.json").read_text())
    d1 = json.loads((ROOT / "nuisance_scaling_items.json").read_text())

    out_path = RES_DIR / f"{args.tag}.json"
    store = json.loads(out_path.read_text()) if out_path.exists() else {
        "model": args.model, "base": args.base, "tag": args.tag, "records": {}
    }
    recs = store["records"]

    def save():
        out_path.write_text(json.dumps(store, indent=2))

    # Build jobs per suite
    menu_25 = cat["menu_25"]
    cat_by_task = defaultdict(list)
    for it in cat["items"]:
        if it.get("seed", 0) < args.max_seeds:
            cat_by_task[it["task"]].append(it)

    if "endpoint_id" in suites:
        jobs = [{
            "rid": it["id"], "mode": "choice", "jkey": "motif_id", "allowed": MOTIFS,
            "answer": it["answer"], "image": it["image"],
            "meta": {"edge": it["edge"], "seed": it["seed"], "end": it["end"]},
            "prompt": (
                "This diagram depicts an abstract structural motif. Pick the motif it depicts "
                "from the 25 options below.\n\nOptions:\n" + menu_25 +
                '\n\nOutput JSON only (no code block): {"motif_id": "..."}'
            ),
        } for it in cat_by_task["endpoint_id"]]
        run_batch("endpoint_id", jobs, recs, args.base, args.key, args.model, args.workers, save)

    if "square_thm" in suites:
        jobs = [{
            "rid": it["id"], "mode": "choice", "jkey": "choice", "allowed": ["A", "B", "C", "D"],
            "answer": it["answer"], "image": it["image"],
            "meta": {"edge": it["edge"], "seed": it["seed"], "option_motifs": it["option_motifs"]},
            "prompt": (
                "The image shows one structural change applied to a diagram: BEFORE on the left, "
                "AFTER on the right. Call this change g.\n\n"
                "The mathematical theorem below (proper names masked with □) characterizes the BEFORE structure. "
                "Exactly one of the four theorems below characterizes the structure obtained by applying the SAME change g to it.\n\n"
                "Theorem for BEFORE:\n" + it["before_text"] + "\n\n" + fmt_options(it["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            ),
        } for it in cat_by_task["square_thm"]]
        run_batch("square_thm", jobs, recs, args.base, args.key, args.model, args.workers, save)

    if "square_story_twins" in suites:
        jobs = [{
            "rid": it["id"], "mode": "choice", "jkey": "choice", "allowed": ["A", "B", "C", "D"],
            "answer": it["answer"], "image": it["image"],
            "meta": {"edge": it["edge"], "seed": it["seed"], "option_roles": it["option_roles"],
                     "identity_trap_letter": it["identity_trap_letter"]},
            "prompt": (
                "The image shows one structural change applied to a diagram: BEFORE on the left, "
                "AFTER on the right. Call this change g.\n\n"
                "The micro-story below realizes the BEFORE structure. All four candidate stories below take place "
                "in the SAME narrative world, but only ONE realizes the structure obtained by applying the SAME change g "
                "(beware: one option merely changes surface words while leaving the underlying structure unchanged).\n\n"
                "Story for BEFORE:\n" + it["before_text"] + "\n\n" + fmt_options(it["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            ),
        } for it in cat_by_task["square_story_twins"]]
        run_batch("square_story_twins", jobs, recs, args.base, args.key, args.model, args.workers, save)

    if "id_vs_change" in suites:
        jobs = [{
            "rid": it["id"], "mode": "choice", "jkey": "choice", "allowed": ["A", "B", "C", "D"],
            "answer": it["answer"], "image": it["image"],
            "meta": {"edge": it["edge"], "seed": it["seed"], "arm": it["arm"]},
            "prompt": (
                "The image shows two diagrams: BEFORE on the left, AFTER on the right. "
                "Exactly one statement below accurately describes the relationship between them.\n\n"
                + fmt_options(it["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            ),
        } for it in cat_by_task["id_vs_change"]]
        run_batch("id_vs_change", jobs, recs, args.base, args.key, args.model, args.workers, save)

    if "inverse_thm" in suites:
        jobs = [{
            "rid": it["id"], "mode": "choice", "jkey": "choice", "allowed": ["A", "B", "C", "D"],
            "answer": it["answer"], "image": it["image"],
            "meta": {"edge": it["edge"], "seed": it["seed"], "reversible": it["reversible"]},
            "prompt": (
                "The image shows an INVERSE structural change: starting from the modified state on the left (BEFORE) "
                "and undoing/reversing it to the diagram on the right (AFTER). Call this inverse change g^-1.\n\n"
                "The masked theorem below characterizes the LEFT diagram. Pick the theorem characterizing the RIGHT diagram "
                "obtained by applying the SAME inverse change g^-1.\n\n"
                "Theorem for LEFT:\n" + it["before_text"] + "\n\n" + fmt_options(it["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            ),
        } for it in cat_by_task["inverse_thm"]]
        run_batch("inverse_thm", jobs, recs, args.base, args.key, args.model, args.workers, save)

    for cname in ("composition_thm", "composition_story"):
        if cname in suites:
            v_word = "mathematical theorem (proper names masked with □)" if cname == "composition_thm" else "micro-story"
            jobs = [{
                "rid": it["id"], "mode": "choice", "jkey": "choice", "allowed": ["A", "B", "C", "D"],
                "answer": it["answer"], "image": it["image"],
                "meta": {"chain_id": it["chain_id"], "seed": it["seed"],
                         "stopped_after_step1_letter": it["stopped_after_step1_letter"]},
                "prompt": (
                    "The image shows TWO sequential structural changes: STEP 1 (top row, BEFORE -> AFTER) "
                    "followed by STEP 2 (bottom row, BEFORE -> AFTER).\n\n"
                    f"The {v_word} below characterizes the starting structure. Apply STEP 1 to it, then apply STEP 2 "
                    "to that intermediate result. Pick the single option characterizing the FINAL structure after BOTH steps.\n\n"
                    "Starting structure:\n" + it["before_text"] + "\n\n" + fmt_options(it["options"]) +
                    '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
                ),
            } for it in cat_by_task[cname]]
            run_batch(cname, jobs, recs, args.base, args.key, args.model, args.workers, save)

    if "yoneda_exec" in suites:
        jobs = [{
            "rid": it["id"], "mode": "exact", "answer": it["answer"], "answer_type": it["answer_type"],
            "meta": {"motif_id": it["motif_id"], "seed": it["seed"]},
            "prompt": it["prompt"] + '\n\nOutput JSON only (no code block): {"answer": "..."}',
        } for it in yon]
        run_batch("yoneda_exec", jobs, recs, args.base, args.key, args.model, args.workers, save)

    if "synthesis" in suites:
        jobs = [{
            "rid": it["id"], "mode": "synthesis", "item": it, "answer": "PASS",
            "meta": {"task": it["task"], "motif": it["motif"]},
            "prompt": it["prompt"], "max_tokens": 8192,
        } for it in syn]
        run_batch("synthesis", jobs, recs, args.base, args.key, args.model, args.workers, save)

    if "nuisance_scaling" in suites:
        # Run BOTH Direct Surface Reasoning AND Explicit Abstract-then-Compute on the exact same 96 items!
        jobs_direct, jobs_abs = [], []
        for it in d1:
            atype = "int" if it["answer"].isdigit() else "choice2"
            jobs_direct.append({
                "rid": f"d1_direct|{it['id']}", "mode": "exact", "answer": it["answer"], "answer_type": atype,
                "meta": {"regime": "direct", "scale": it["scale"], "N": it["N"], "family": it["family"]},
                "prompt": it["problem"] + '\n\nSolve directly and end with JSON: {"answer": "..."}',
                "max_tokens": 8192,
            })
            jobs_abs.append({
                "rid": f"d1_abstract|{it['id']}", "mode": "exact", "answer": it["answer"], "answer_type": atype,
                "meta": {"regime": "abstract", "scale": it["scale"], "N": it["N"], "family": it["family"]},
                "prompt": (
                    it["problem"] + "\n\n"
                    "Do NOT simulate element by element. Instead:\n"
                    "1. Abstract away surface labels/nuisance scale into the underlying mathematical invariant/formula z.\n"
                    "2. Compute the answer in O(1) directly from z.\n"
                    'End with JSON: {"invariant": "...", "answer": "..."}'
                ),
                "max_tokens": 8192,
            })
        run_batch("nuisance_direct", jobs_direct, recs, args.base, args.key, args.model, args.workers, save)
        run_batch("nuisance_abstract", jobs_abs, recs, args.base, args.key, args.model, args.workers, save)

    # Summarize all completed suites
    summary: Dict[str, Any] = {}
    by_s = defaultdict(list)
    for r in recs.values():
        by_s[r.get("suite", "unknown")].append(r)

    for sname, rs in sorted(by_s.items()):
        acc = sum(1 for r in rs if r.get("correct")) / len(rs)
        toks = sum(r.get("completion_tokens", 0) for r in rs) / len(rs)
        info = {"n": len(rs), "acc": round(acc, 4), "avg_completion_tokens": round(toks, 1)}
        if sname == "id_vs_change":
            for arm in ("structural", "nuisance"):
                sub = [r for r in rs if r.get("meta", {}).get("arm") == arm]
                if sub:
                    info[f"{arm}_acc"] = round(sum(1 for r in sub if r["correct"]) / len(sub), 4)
        elif sname == "inverse_thm":
            for rev in (True, False):
                sub = [r for r in rs if r.get("meta", {}).get("reversible") is rev]
                if sub:
                    info[f"rev_{rev}_acc"] = round(sum(1 for r in sub if r["correct"]) / len(sub), 4)
        elif sname == "square_story_twins":
            errs = [r for r in rs if not r.get("correct")]
            trap_hits = sum(1 for r in errs if r.get("pred") == r.get("meta", {}).get("identity_trap_letter"))
            info["identity_trap_error_share"] = round(trap_hits / len(errs), 4) if errs else 0.0
        elif sname in ("composition_thm", "composition_story"):
            errs = [r for r in rs if not r.get("correct")]
            s1_hits = sum(1 for r in errs if r.get("pred") == r.get("meta", {}).get("stopped_after_step1_letter"))
            info["stopped_step1_error_share"] = round(s1_hits / len(errs), 4) if errs else 0.0
        elif sname == "synthesis":
            for st in ("synthesis_single", "synthesis_surgery", "synthesis_compositional"):
                sub = [r for r in rs if r.get("meta", {}).get("task") == st]
                if sub:
                    info[f"{st}_acc"] = round(sum(1 for r in sub if r["correct"]) / len(sub), 4)
        elif sname in ("nuisance_direct", "nuisance_abstract"):
            for sc in ("S1_small", "S2_med", "S3_large", "S4_xlarge"):
                sub = [r for r in rs if r.get("meta", {}).get("scale") == sc]
                if sub:
                    info[sc] = {
                        "acc": round(sum(1 for r in sub if r["correct"]) / len(sub), 4),
                        "avg_tok": round(sum(r.get("completion_tokens", 0) for r in sub) / len(sub), 1),
                    }
        summary[sname] = info

    store["summary"] = summary
    save()
    print("\n=== CATLAB V2 + YONEDA + SYNTHESIS + D1 SUMMARY ===", args.tag)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
