#!/usr/bin/env python3
"""High-concurrency, atomic-checkpoint runner for GEB-Bench's
'Abstraction as a Cognitive Tool' experimental suite.

Rules enforced:
  - Already-succeeded items (ok=True, non-empty raw) are NEVER re-run.
  - API failures are logged to `failed_attempts` without blocking independent items,
    and remain separable from completed model predictions (`ok=False` vs `ok=True`).
  - Single-writer atomic file replacement (`.tmp` -> `os.replace`) guarantees zero lost writes.
  - Reuses the 24 completed `comp_story|*` items from `arr2027/catlab_v2/results/ca_<slug>.json`
    for `comp_direct` so zero duplicate evaluations occur.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

DIR = Path(__file__).resolve().parent
ARR = DIR.parent
REPO = ARR.parent
RES_DIR = DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ARR / "controls"))
from run_controls import fmt_options, img_b64, load_env_local, parse_json_field  # noqa: E402
sys.path.insert(0, str(ARR / "catlab_v2"))
sys.path.insert(0, str(ARR))
from category_spec import PROBES
from run_catlab_v2 import extract_last_json  # noqa: E402


def native_parts(content):
    """Keep text, image bytes and their order identical on the Messages API."""
    if isinstance(content, str):
        return content
    blocks = []
    for part in content:
        if part["type"] == "text":
            blocks.append(part)
        else:
            uri, data = part["image_url"]["url"].split(",", 1)
            mime = uri.split(";")[0].removeprefix("data:")
            blocks.append(dict(type="image", source=dict(type="base64", media_type=mime, data=data)))
    return blocks


def needs_recovery(error):
    return bool(re.search(r"empty_content|truncat|\blength\b|^max_tokens$|timed?\s*out", error, re.I))


def recovery_state(record, history):
    # The record and the per-wave log usually describe the same failed attempts.
    # Never count the same truncation twice when resuming a checkpoint.
    recover = needs_recovery(record.get("error") or "")
    truncations = 0
    for attempts in (record.get("failed_attempts", []), history):
        recover |= any(needs_recovery(a["error"]) for a in attempts)
        truncations = max(truncations, sum(
            a["error"] in ("length", "max_tokens")
            for a in attempts if a.get("recovery")
        ))
    return recover, truncations


def call_chat_multi_images(
    base: str, key: str, model: str, parts: List[Dict[str, Any]],
    max_tokens: int = 8192, retries: int = 4, *, recover=False, truncations=0,
) -> Dict[str, Any]:
    """Use provider-specific recovery only after an empty, truncated or timed-out call."""
    import urllib.request

    content = parts[0]["text"] if len(parts) == 1 and parts[0]["type"] == "text" else parts
    attempts_err = []
    token_field = "max_tokens"
    omit_temperature = False
    for attempt in range(retries):
        native = recover and model == "claude-haiku-5-5"
        endpoint = "/messages" if native else "/chat/completions"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": native_parts(content) if native else content}],
            "temperature": 0.2 if truncations >= 2 else 0.0,
            "max_tokens" if native else token_field: 16384 if recover else max_tokens,
        }
        if native:
            headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
            payload["thinking"] = {"type": "disabled"}
        else:
            headers["Authorization"] = f"Bearer {key}"
            if recover and model == "gemini-4-hydrogen":
                payload["reasoning_effort"] = "low"
            if omit_temperature:
                payload.pop("temperature")

        t0 = time.time()
        try:
            req = urllib.request.Request(base.rstrip("/") + endpoint, data=json.dumps(payload).encode(),
                                         headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=240 if recover else 150) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if native:
                raw = "".join(b["text"] for b in body["content"] if b["type"] == "text")
                stop = body.get("stop_reason")
            else:
                choice = body["choices"][0]
                raw = choice["message"].get("content") or ""
                stop = choice.get("finish_reason")
            if stop in ("length", "max_tokens"):
                raise ValueError(stop)
            if not raw.strip():
                raise ValueError("empty_content")
            usage = body.get("usage") or {}
            return {
                "ok": True,
                "raw": raw,
                "prompt_tokens": int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
                "completion_tokens": int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0),
                "latency_s": round(time.time() - t0, 3),
                "failed_attempts": attempts_err,
            }
        except Exception as e:
            error = str(e) or type(e).__name__
            attempts_err.append(dict(attempt=attempt + 1, error=error, ts=round(time.time(), 2),
                                     recovery=recover, endpoint=endpoint, temperature=payload.get("temperature"),
                                     max_tokens=16384 if recover else max_tokens))
            if recover and error in ("length", "max_tokens"):
                truncations += 1
            if needs_recovery(error) or isinstance(e, TimeoutError):
                recover = True
            elif "temperature" in error.lower():
                omit_temperature = True
            elif "max_completion_tokens" in error.lower():
                token_field = "max_completion_tokens"
            if attempt + 1 < retries:
                time.sleep((1.5 if error == "empty_content" else 2.0) * (attempt + 1))

    return {
        "ok": False,
        "raw": "",
        "error": attempts_err[-1]["error"] if attempts_err else "unknown_error",
        "failed_attempts": attempts_err,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_s": 0.0,
    }


def parse_scale_answer(raw: str, answer_type: str) -> Optional[str]:
    if not raw:
        return None
    obj = extract_last_json(raw)
    val = None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.strip().lower() == "answer":
                val = str(v).strip()
                break
    if val is None:
        m = re.search(r'"answer"\s*:\s*"?([^"\n,}]+)"?', raw, flags=re.I)
        if m:
            val = m.group(1).strip()
    if val is None:
        return None
    if answer_type == "int":
        mm = re.search(r"-?\d+", val.replace(",", ""))
        return mm.group(0) if mm else None
    # Normalize ribbon state like "A:UP, B:DOWN, C:UP" -> "A:UP,B:DOWN,C:UP"
    s_norm = re.sub(r"\s+", "", val.upper())
    return s_norm


def parse_encoder_tool(raw: str) -> str:
    if not raw:
        return ""
    obj = extract_last_json(raw)
    if isinstance(obj, dict):
        for k in ("invariant_tool", "invariant", "abstraction", "rule"):
            if k in obj and str(obj[k]).strip():
                return str(obj[k]).strip()
    m = re.search(r'"invariant_tool"\s*:\s*"([^"]+)"', raw, flags=re.S)
    if m:
        return m.group(1).strip()
    return raw.strip()[:450]


def atomic_save(path: Path, payload: Dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, path)


TEACHERS = {
    "gpt-6-luna": "gemini-4-hydrogen",
    "claude-haiku-5-5": "gemini-4-hydrogen",
    "gemini-4-hydrogen": "gpt-6-luna",
}


def succeeded(record):
    return record.get("ok") is True and bool((record.get("raw") or "").strip())


def iso_jobs(items, arm):
    probes = "\n".join(f"- {k}: {v}" for k, v in PROBES)
    for q in items:
        observation = ("A and A' are the BEFORE and AFTER scenes in the attached image."
                       if "a_img" in q else f"A:\n{q['a_text']}\n\nA':\n{q['a_prime_text']}")
        if "b_img" in q:
            observation += "\n\nImage 1 is Base Scene B. Image 2 shows the 2x2 Candidate Scenes [A]-[D]."
        else:
            observation += "\n\nB:\n" + q["b_text"] + "\n\nCandidates for B':\n" + fmt_options(q["options"])
        question = "Observe how A transforms into A'. Apply the exact same structural transformation to B and pick which candidate [A]-[D] is B'."
        if arm == "iso_direct":
            instruction = 'Output JSON only: {"choice":"A|B|C|D"}'
        elif arm == "iso_generic_cot":
            instruction = (
                "Reason step-by-step about what structural relationship changes from A to A', and how "
                "that analogous transformation applies to B, making sure neither to copy A' literally "
                'nor to leave B unchanged. End with JSON: {"choice":"A|B|C|D"}')
        else:
            instruction = (
                "Domain-independent invariants:\n" + q["iso_tool_vocab"] + "\n\nBinary structural properties:\n" + probes +
                "\n\n1. Project A and A' onto their abstract structural invariants. State the abstract operator "
                "δ̂ identifying the properties added, removed, inverted or collapsed from A to A'.\n"
                "2. Project B onto its abstract invariant and apply δ̂ to deduce the target invariant of B'.\n"
                "3. Project candidates [A]-[D] onto their structural invariants and select B'.\n"
                'End with JSON: {"a_motif":"...", "a_prime_motif":"...", "operator_delta":"...", '
                '"b_motif":"...", "b_prime_motif":"...", "choice":"A|B|C|D"}')
        yield dict(rid=arm + "|" + q["id"], parse_mode="choice", answer=q["answer"],
                   images=q["images"], prompt="\n\n".join([question, observation, instruction]),
                   meta={k: q[k] for k in ("level", "voice_pair", "seed", "operator_family",
                                            "option_roles", "option_motifs")})


def execute_jobs(jobs, store, out_path, lock, args):
    # Route reference repairs independently but submit them in the same pool.
    def bucket(rid):
        return store.setdefault("reference_repairs", {}) if rid.startswith("direct_nomenu|") else store["records"]
    fail_log = store.setdefault("api_failure_history", [])
    assert len({j["rid"] for j in jobs}) == len(jobs)
    todo = [j for j in jobs if not succeeded(bucket(j["rid"]).get(j["rid"], {}))]
    print(f"[{args.model}] total={len(jobs)} cached={len(jobs)-len(todo)} todo={len(todo)}", flush=True)

    history = defaultdict(list)
    for event in fail_log:
        history[event["id"]].extend(event["attempts"])

    def run_one(j, recover, truncations):
        parts = [{"type": "image_url", "image_url": {"url": img_b64(im)}} for im in j["images"]]
        parts.append({"type": "text", "text": j["prompt"]})
        r = call_chat_multi_images(args.base, args.key, args.model, parts,
                                   max_tokens=j.get("max_tokens", 8192), retries=4,
                                   recover=recover, truncations=truncations)
        r.update(id=j["rid"], suite=j["rid"].split("|")[0], answer=j["answer"])
        if "meta" in j:
            r["meta"] = j["meta"]
        if r["ok"]:
            if j["parse_mode"] == "choice":
                r["pred"] = parse_json_field(r["raw"], "choice", list("ABCD"))
                r["correct"] = r["pred"] == j["answer"]
            elif j["parse_mode"] == "scale":
                r["pred"] = parse_scale_answer(r["raw"], j["answer_type"])
                r["correct"] = r["pred"] == str(j["answer"]).upper()
            else:
                r["tool_text"] = parse_encoder_tool(r["raw"])
                r["correct"] = bool(r["tool_text"])
        return r

    for wave in range(args.retry_passes + 1):
        if not todo:
            break
        if wave:
            time.sleep(min(2**wave, 30))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = []
            for j in todo:
                rid = j["rid"]
                state = recovery_state(bucket(rid).get(rid, {}), history.get(rid, []))
                pending.append(pool.submit(run_one, j, *state))
            last_save = time.monotonic()
            for done, fut in enumerate(as_completed(pending), 1):
                r = fut.result()
                rid = r["id"]
                if r["failed_attempts"]:
                    history[rid].extend(r["failed_attempts"])
                    fail_log.append(dict(id=rid, wave=wave, ok_eventually=r["ok"], attempts=r["failed_attempts"]))
                recs = bucket(rid)
                prior = recs.get(rid, {}).get("failed_attempts", [])
                r["failed_attempts"] = prior + r["failed_attempts"]
                recs[rid] = r
                if done % 20 == 0 or done == len(todo) or time.monotonic() - last_save > 15:
                    atomic_save(out_path, store, lock)
                    last_save = time.monotonic()
                if done % 100 == 0 or done == len(todo):
                    print(f"[{args.model}] wave={wave} {done}/{len(todo)} last={rid}", flush=True)
        todo = [j for j in todo if not succeeded(bucket(j["rid"])[j["rid"]])]
    return [j["rid"] for j in todo]


def missing_controls(data, model):
    """Keep repairs separate so historical reference files stay untouched."""
    path = ARR / "controls/results" / f"ca_{model}.json"
    ctrl = json.loads(path.read_text())
    assert ctrl["model"] == model
    for q in data["vocab_deconfound"]:
        rid = "direct_nomenu|" + q["qid"]
        if not succeeded(ctrl["records"].get(rid, {})):
            yield dict(rid=rid, parse_mode="choice", answer=q["answer_letter"], images=[q["image"]],
                       prompt="The composition of this image realizes an abstract structure. Exactly one of the "
                              "four short stories below is told in a way that realizes the same structure as the "
                              "image. Pick it.\n\n" + fmt_options(q["options"]) +
                              '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}')


def main():
    load_env_local()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("CHATANYWHERE_BASE_URL", "https://api.chatanywhere.tech/v1"))
    ap.add_argument("--key", default=os.environ.get("CHATANYWHERE_API_KEY", ""))
    ap.add_argument("--model", required=True, choices=TEACHERS)
    ap.add_argument("--retry-passes", type=int, default=4)
    ap.add_argument("--tag", required=True, help="e.g. ct_gpt-6-luna")
    ap.add_argument("--catlab-cache", default="", help="Optional path to ca_<slug>.json to reuse 24 comp_story items")
    ap.add_argument("--teacher-file", default="", help="Optional path to teacher ct_*.json for inherited tool arm")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--suites", default="all",
                    help="Comma-separated: vocab,encode_self,amort_raw,amort_self,amort_inherited,scaling,comp,iso or 'all'")
    args = ap.parse_args()
    if not args.key:
        raise SystemExit("Missing API key")

    data = json.loads((DIR / "cogtools_items.json").read_text())
    out_path = RES_DIR / f"{args.tag}.json"
    if args.tag != "ct_" + args.model or args.workers < 1 or args.retry_passes < 0:
        ap.error("Use the canonical ct_<model> tag, positive workers and nonnegative retry passes")
    writer = (DIR / f".{args.tag}.lock").open("a")
    fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
    store = json.loads(out_path.read_text()) if out_path.exists() else {
        "model": args.model, "tag": args.tag, "base": args.base,
        "records": {}, "api_failure_history": [],
    }
    assert store["model"] == args.model and store["base"] == args.base
    lock = threading.Lock()
    jobs = []
    failed = []
    digest = hashlib.sha256((DIR / "cogtools_items.json").read_bytes()).hexdigest()
    if store.setdefault("items_sha256", digest) != digest:
        raise ValueError("Item manifest has changed since checkpoint creation")

    # Reuse already-completed 24 comp_story records if available
    if not args.catlab_cache:
        args.catlab_cache = ARR / "catlab_v2/results" / f"ca_{args.model}.json"
    if not args.teacher_file:
        args.teacher_file = RES_DIR / f"ct_{TEACHERS[args.model]}.json"
    if Path(args.catlab_cache).exists():
        cache = json.loads(Path(args.catlab_cache).read_text())
        assert cache["model"] == args.model
        old_recs = cache["records"]
        imported = 0
        for k, v in old_recs.items():
            if k.startswith("comp_story|") and v.get("ok") and v.get("raw", "").strip():
                new_k = f"comp_direct|{k}"
                if not succeeded(store["records"].get(new_k, {})):
                    cp = dict(v)
                    cp["id"] = new_k
                    cp["suite"] = "comp_direct"
                    cp["reused_from_catlab"] = True
                    store["records"][new_k] = cp
                    imported += 1
        if imported:
            print(f"[{args.model}] Imported {imported} existing completed comp_story items.", flush=True)
            atomic_save(out_path, store, lock)

    available = {"vocab", "encode_self", "amort_raw", "amort_self", "amort_inherited", "scaling", "comp", "iso"}
    suites = available if args.suites == "all" else set(args.suites.split(","))
    if suites - available:
        ap.error(f"Unknown suites {suites - available}")

    # ------------------------------------------------------------------
    # Suite 1: Pure Abstract Invariant Vocabulary vs Cheat-Sheet Controls
    # ------------------------------------------------------------------
    if "vocab" in suites:
        v_items = data["vocab_deconfound"]

        # 1a. names_only_direct
        jobs_names = [{
            "rid": f"names_only_direct|{q['qid']}",
            "parse_mode": "choice",
            "answer": q["answer_letter"],
            "images": [q["image"]],
            "prompt": (
                "The composition of this image realizes one of the four abstract structural motifs "
                "listed below. Exactly one of the four short stories below realizes the same motif "
                "as the image. Pick that story.\n\n"
                "Candidate motif names:\n" + q["names_menu"] + "\n\n"
                "Candidate stories:\n" + fmt_options(q["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            ),
        } for q in v_items]
        jobs.extend(jobs_names)

        # 1b. invariant_only_direct (PURE voice-agnostic invariant, ZERO story device rules!)
        jobs_inv = [{
            "rid": f"invariant_only_direct|{q['qid']}",
            "parse_mode": "choice",
            "answer": q["answer_letter"],
            "images": [q["image"]],
            "prompt": (
                "The composition of this image realizes one of the four domain-independent abstract "
                "structural invariants defined below. Exactly one of the four short stories below "
                "realizes the same structural invariant as the image. Pick that story.\n\n"
                "Candidate abstract invariants:\n" + q["invariant_menu"] + "\n\n"
                "Candidate stories:\n" + fmt_options(q["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            ),
        } for q in v_items]
        jobs.extend(jobs_inv)

        # 1c. invariant_only_cot (explicit projection onto PURE invariants, ZERO story device rules!)
        jobs_inv_cot = [{
            "rid": f"invariant_only_cot|{q['qid']}",
            "parse_mode": "choice",
            "answer": q["answer_letter"],
            "images": [q["image"]],
            "prompt": (
                "The composition of this image and each of the four candidate stories below realize "
                "one of the four domain-independent abstract structural invariants defined here:\n"
                + q["invariant_menu"] + "\n\n"
                "Step 1: Project the image onto its abstract structural invariant.\n"
                "Step 2: Project each candidate story [A], [B], [C], [D] onto its structural invariant "
                "(attending to how the story is organized rather than its surface topic).\n"
                "Step 3: Select the letter (A-D) whose structural invariant matches the image.\n\n"
                "Candidate stories:\n" + fmt_options(q["options"]) +
                '\n\nEnd with a single JSON object: {"scene_motif": "...", "story_motifs": {"A":"...","B":"...","C":"...","D":"..."}, "choice": "A|B|C|D"}'
            ),
        } for q in v_items]
        jobs.extend(jobs_inv_cot)

        # 1d. misaligned_invariant_direct (negative causal-specificity control)
        jobs_mis = [{
            "rid": f"misaligned_invariant_direct|{q['qid']}",
            "parse_mode": "choice",
            "answer": q["answer_letter"],
            "images": [q["image"]],
            "prompt": (
                "Consider the following four abstract structural concepts as candidate reference tools:\n"
                + q["misaligned_menu"] + "\n\n"
                "Now inspect the image and the four candidate short stories below. Exactly one of the "
                "four short stories realizes the same abstract structure as the image. Pick that story.\n\n"
                "Candidate stories:\n" + fmt_options(q["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            ),
        } for q in v_items]
        jobs.extend(jobs_mis)

    # ------------------------------------------------------------------
    # Suite 2: Encoder Amortization & Linguistic Tool Transmission
    # ------------------------------------------------------------------
    enc_map = {e["motif"]: e for e in data["encoder_amortization"]["encoders"]}
    a_queries = data["encoder_amortization"]["queries"]

    if "encode_self" in suites:
        jobs_enc = [{
            "rid": f"amort_encode|{e['motif']}",
            "parse_mode": "encode",
            "answer": e["motif"],
            "images": [e["exp_a_skeleton_image"]],
            "prompt": (
                "Experience A (the attached diagram) and Experience B (the short story below) "
                "share the exact same underlying abstract structural invariant, even though one is "
                "a graph and the other is a narrative.\n\n"
                "Experience B (Story):\n" + e["exp_b_story_text"] + "\n\n"
                "Construct a reusable, domain-agnostic conceptual tool (at most 2 concise sentences, "
                "<= 45 words) that states ONLY the shared structural relation/invariant so another "
                "reasoner can recognize the same structure in unseen images, stories, or theorems. "
                "Do NOT mention any characters, objects, or graph colors from Experience A or B.\n\n"
                'Output JSON only (no code block): {"invariant_tool": "..."}'
            ),
        } for e in data["encoder_amortization"]["encoders"]]
        failed.extend(execute_jobs(jobs_enc, store, out_path, lock, args))

    if "amort_raw" in suites:
        jobs_raw = []
        for q in a_queries:
            e = enc_map[q["motif"]]
            if q["modality"] == "scene_montage":
                imgs = [e["exp_a_skeleton_image"], q["query_image"]]
                cand_block = (
                    "Image 1 is Experience A (a reference diagram). Image 2 shows four candidate "
                    "visual scenes labeled Candidate [A], Candidate [B], Candidate [C], and Candidate [D]."
                )
            else:
                imgs = [e["exp_a_skeleton_image"]]
                cand_block = "Candidates:\n" + fmt_options(q["options"])
            jobs_raw.append({
                "rid": f"amort_raw|{q['id']}",
                "parse_mode": "choice",
                "answer": q["answer"],
                "images": imgs,
                "meta": {"motif": q["motif"], "k_index": q["k_index"], "modality": q["modality"]},
                "prompt": (
                    "Reference Experience A (attached diagram) and Reference Experience B (story below) "
                    "instantiate the same unnamed abstract structure.\n\n"
                    "Reference Experience B:\n" + e["exp_b_story_text"] + "\n\n"
                    "Exactly one of the four candidates [A]-[D] below instantiates that exact same "
                    "abstract structure. Pick it.\n\n" + cand_block +
                    '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
                ),
            })
        jobs.extend(jobs_raw)

    if "amort_self" in suites:
        jobs_self = []
        for q in a_queries:
            enc_rec = store["records"].get(f"amort_encode|{q['motif']}", {})
            tool_txt = enc_rec.get("tool_text") or parse_encoder_tool(enc_rec.get("raw", ""))
            if not succeeded(enc_rec) or not tool_txt:
                failed.append("amort_self|" + q["id"])
                continue
            if q["modality"] == "scene_montage":
                imgs = [q["query_image"]]
                cand_block = (
                    "The attached image shows four candidate visual scenes labeled "
                    "Candidate [A], Candidate [B], Candidate [C], and Candidate [D]."
                )
            else:
                imgs = []
                cand_block = "Candidates:\n" + fmt_options(q["options"])
            jobs_self.append({
                "rid": f"amort_self|{q['id']}",
                "parse_mode": "choice",
                "answer": q["answer"],
                "images": imgs,
                "meta": {"motif": q["motif"], "k_index": q["k_index"], "modality": q["modality"]},
                "prompt": (
                    "Use the following abstract structural invariant as your cognitive tool:\n"
                    f'"{tool_txt}"\n\n'
                    "Exactly one of the four candidates [A]-[D] below realizes this exact structural "
                    "invariant. Pick it.\n\n" + cand_block +
                    '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
                ),
            })
        jobs.extend(jobs_self)

    if "amort_inherited" in suites:
        teacher = json.loads(Path(args.teacher_file).read_text())
        if teacher["model"] != TEACHERS[args.model] or store.get("teacher_model", teacher["model"]) != teacher["model"]:
            raise ValueError("Incorrect cross-vendor teacher")
        store["teacher_model"] = teacher["model"]
        t_recs = teacher["records"]
        jobs_inh = []
        for q in a_queries:
            t_enc = t_recs.get(f"amort_encode|{q['motif']}", {})
            tool_txt = t_enc.get("tool_text") or parse_encoder_tool(t_enc.get("raw", ""))
            if not succeeded(t_enc) or not tool_txt:
                failed.append("amort_inherited|" + q["id"])
                continue
            if q["modality"] == "scene_montage":
                imgs = [q["query_image"]]
                cand_block = (
                    "The attached image shows four candidate visual scenes labeled "
                    "Candidate [A], Candidate [B], Candidate [C], and Candidate [D]."
                )
            else:
                imgs = []
                cand_block = "Candidates:\n" + fmt_options(q["options"])
            jobs_inh.append({
                "rid": f"amort_inherited|{q['id']}",
                "parse_mode": "choice",
                "answer": q["answer"],
                "images": imgs,
                "meta": {"teacher_model": teacher["model"], "tool_sha256": hashlib.sha256(tool_txt.encode()).hexdigest(),
                         "motif": q["motif"], "k_index": q["k_index"], "modality": q["modality"]},
                "prompt": (
                    "Use the following abstract structural invariant (transmitted from an upstream encoder) "
                    "as your cognitive tool:\n"
                    f'"{tool_txt}"\n\n'
                    "Exactly one of the four candidates [A]-[D] below realizes this exact structural "
                    "invariant. Pick it.\n\n" + cand_block +
                    '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
                ),
            })
        jobs.extend(jobs_inh)

    # ------------------------------------------------------------------
    # Suite 3: Asymptotic Scale Invariance N in {8, 32, 128, 512, 2048}
    # ------------------------------------------------------------------
    if "scaling" in suites:
        sc_items = data["asymptotic_scaling"]

        # 3a. default_unconstrained
        jobs_def = [{
            "rid": f"scale_default|{it['id']}",
            "parse_mode": "scale",
            "answer_type": it["answer_type"],
            "answer": it["answer"],
            "images": [],
            "meta": {"family": it["family"], "N": it["N"], "seed": it["seed"]},
            "prompt": (
                it["problem"] +
                '\n\nEnd your response with JSON: {"answer": "..."}'
            ),
        } for it in sc_items]
        jobs.extend(jobs_def)

        # 3b. concrete_trace
        jobs_trace = [{
            "rid": f"scale_trace|{it['id']}",
            "parse_mode": "scale",
            "answer_type": it["answer_type"],
            "answer": it["answer"],
            "images": [],
            "meta": {"family": it["family"], "N": it["N"], "seed": it["seed"]},
            "prompt": (
                "Solve the problem below by concretely simulating the surface steps/elements "
                "sequentially from the start without jumping straight to an unverified shortcut formula.\n\n"
                + it["problem"] +
                '\n\nEnd your response with JSON: {"answer": "..."}'
            ),
        } for it in sc_items]
        jobs.extend(jobs_trace)

        # 3c. invariant_tool
        jobs_tool = [{
            "rid": f"scale_invariant_tool|{it['id']}",
            "parse_mode": "scale",
            "answer_type": it["answer_type"],
            "answer": it["answer"],
            "images": [],
            "meta": {"family": it["family"], "N": it["N"], "seed": it["seed"]},
            "prompt": (
                "Use abstraction as a cognitive tool to solve the problem below in O(1) or O(log N) work:\n"
                "1. Formulate the minimal algebraic, group-orbit, parity, or recursive invariant z "
                "(in <= 3 concise lines) that eliminates surface scale N.\n"
                "2. Evaluate z directly in closed form without enumerating N surface steps.\n\n"
                + it["problem"] +
                '\n\nEnd your response with a single JSON object: {"invariant": "...", "answer": "..."}'
            ),
        } for it in sc_items]
        jobs.extend(jobs_tool)

    # ------------------------------------------------------------------
    # Suite 4: Compositional Stepping-Stones (n = 72 across 6 chains)
    # ------------------------------------------------------------------
    if "comp" in suites:
        c_items = data["compositional_stepping_stones"]["items"]

        # 4a. comp_direct
        jobs_cd = [{
            "rid": f"comp_direct|{it['id']}",
            "parse_mode": "choice",
            "answer": it["answer"],
            "images": [it["image"]],
            "meta": {
                "chain_id": it["chain_id"], "seed": it["seed"],
                "m0": it["m0"], "m1": it["m1"], "m2": it["m2"],
                "step1_letter": it["stopped_after_step1_letter"],
            },
            "prompt": (
                "This figure shows a TWO-STEP structural transformation: STEP 1 changes BEFORE into an "
                "intermediate structure, and STEP 2 changes that intermediate structure into a final structure.\n\n"
                "Below is a short story realizing the initial BEFORE structure (Step 0). Pick the candidate "
                "story (A-D) that realizes the FINAL structure after applying BOTH Step 1 AND Step 2 in order.\n\n"
                "Initial story (Step 0):\n" + it["before_text"] + "\n\n"
                "Candidate final stories:\n" + fmt_options(it["options"]) +
                '\n\nOutput JSON only (no code block): {"choice": "A|B|C|D"}'
            ),
        } for it in c_items]
        jobs.extend(jobs_cd)

        # 4b. comp_generic_cot (extra reasoning tokens WITHOUT abstract motif vocabulary)
        jobs_ccot = [{
            "rid": f"comp_generic_cot|{it['id']}",
            "parse_mode": "choice",
            "answer": it["answer"],
            "images": [it["image"]],
            "meta": {
                "chain_id": it["chain_id"], "seed": it["seed"],
                "m0": it["m0"], "m1": it["m1"], "m2": it["m2"],
                "step1_letter": it["stopped_after_step1_letter"],
            },
            "prompt": (
                "This figure shows a TWO-STEP structural transformation: STEP 1 changes BEFORE into an "
                "intermediate structure, and STEP 2 changes that intermediate structure into a final structure.\n\n"
                "Below is a short story realizing the initial BEFORE structure (Step 0). Reason carefully "
                "step-by-step about both visual edits and how each candidate story is constructed, making "
                "sure not to stop after the first edit, then select the candidate story (A-D) that realizes "
                "the FINAL structure after BOTH Step 1 AND Step 2.\n\n"
                "Initial story (Step 0):\n" + it["before_text"] + "\n\n"
                "Candidate final stories:\n" + fmt_options(it["options"]) +
                '\n\nEnd your response with a single JSON object: {"choice": "A|B|C|D"}'
            ),
        } for it in c_items]
        jobs.extend(jobs_ccot)

        # 4c. comp_abstract_tool (explicit projection through abstract motif space M)
        jobs_ctool = [{
            "rid": f"comp_abstract_tool|{it['id']}",
            "parse_mode": "choice",
            "answer": it["answer"],
            "images": [it["image"]],
            "meta": {
                "chain_id": it["chain_id"], "seed": it["seed"],
                "m0": it["m0"], "m1": it["m1"], "m2": it["m2"],
                "step1_letter": it["stopped_after_step1_letter"],
            },
            "prompt": (
                "This figure shows a TWO-STEP structural transformation (STEP 1 followed by STEP 2). "
                "Use the domain-independent abstract motif invariants below as intermediate cognitive stepping stones:\n\n"
                "Reference abstract invariants:\n" + it["stepping_stone_vocab"] + "\n\n"
                "1. Identify the initial motif m0 (BEFORE of Step 1), the intermediate motif m1 (AFTER of Step 1 / BEFORE of Step 2), "
                "and the final composed motif m2 (AFTER of Step 2).\n"
                "2. Identify which abstract motif each candidate story [A], [B], [C], [D] realizes in its narrative form.\n"
                "3. Select the candidate story that realizes the FINAL composed motif m2 (do NOT select m0 or intermediate m1).\n\n"
                "Initial story (Step 0):\n" + it["before_text"] + "\n\n"
                "Candidate final stories:\n" + fmt_options(it["options"]) +
                '\n\nEnd your response with a single JSON object: '
                '{"m0": "...", "m1": "...", "m2": "...", "story_motifs": {"A":"...","B":"...","C":"...","D":"..."}, "choice": "A|B|C|D"}'
            ),
        } for it in c_items]
        jobs.extend(jobs_ctool)

    if "iso" in suites:
        for arm in ("iso_direct", "iso_generic_cot", "iso_abstract_tool"):
            jobs.extend(iso_jobs(data["categorical_isomorphism"]["items"], arm))

    if "vocab" in suites:
        jobs.extend(missing_controls(data, args.model))
    atomic_save(out_path, store, lock)
    failed.extend(execute_jobs(jobs, store, out_path, lock, args))
    atomic_save(out_path, store, lock)
    print(f"{args.tag} records={len(store['records'])} api_fail={len(failed)}", flush=True)
    if failed:
        raise SystemExit("Persistent failures or missing encoders: " + ", ".join(failed))


if __name__ == "__main__":
    main()
