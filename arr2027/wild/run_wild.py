#!/usr/bin/env python3
"""Track 3 (B3): Runner for In-the-Wild Natural Structural Examples (80 items).

Runs both:
  - wild_id      (25-way structural identification on authentic natural/literary texts)
  - wild_xv_thm  (4-way cross-voice matching: natural text -> masked theorem)

Usage:
  python3 arr2027/wild/run_wild.py --model gpt-6-luna --tag ca_gpt-6-luna
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARR = ROOT.parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ARR / "controls"))
from run_controls import call_chat, fmt_options, load_env_local, parse_json_field  # noqa: E402
sys.path.insert(0, str(ARR))
from category_spec import MOTIFS  # noqa: E402


def main():
    load_env_local()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("CHATANYWHERE_BASE_URL", "https://api.chatanywhere.tech/v1"))
    ap.add_argument("--key", default=os.environ.get("CHATANYWHERE_API_KEY", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    data = json.loads((ROOT / "wild_items.json").read_text())
    menu_25 = data["menu_25"]
    items = data["items"]

    out_path = RES_DIR / f"{args.tag}.json"
    store = json.loads(out_path.read_text()) if out_path.exists() else {
        "model": args.model, "tag": args.tag, "records": {}
    }
    recs = store["records"]

    def _work(it):
        if it["task"] == "wild_id":
            prompt = (
                "The naturally occurring example below realizes an abstract structural motif. "
                "Pick the single best-fitting motif from the 25 options below.\n\n"
                f"Example ({it['title']}):\n{it['text']}\n\n"
                f"Options:\n{menu_25}\n\n"
                'Output JSON only (no code block): {"motif_id": "..."}'
            )
            r = call_chat(args.base, args.key, args.model, prompt, max_tokens=4096)
            pred = parse_json_field(r["raw"], "motif_id", MOTIFS)
        else:
            prompt = (
                "The naturally occurring example below realizes an abstract structure. Exactly one "
                "of the four masked mathematical theorems below characterizes the same abstract structure.\n\n"
                f"Example ({it['title']}):\n{it['text']}\n\n"
                f"{fmt_options(it['options'])}\n\n"
                'Output JSON only (no code block): {"choice": "A|B|C|D"}'
            )
            r = call_chat(args.base, args.key, args.model, prompt, max_tokens=4096)
            pred = parse_json_field(r["raw"], "choice", ["A", "B", "C", "D"])
        r["id"] = it["id"]
        r["task"] = it["task"]
        r["motif"] = it["motif"]
        r["answer"] = it["answer"]
        r["pred"] = pred
        r["correct"] = (pred == it["answer"])
        return r

    todo = [it for it in items if it["id"] not in recs or not recs[it["id"]].get("ok") or not recs[it["id"]].get("raw", "").strip()]
    print(f"[wild:{args.tag}] total={len(items)} todo={len(todo)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_work, it) for it in todo]):
            r = fut.result()
            recs[r["id"]] = r
            out_path.write_text(json.dumps(store, indent=2))

    summary = {}
    for t in ("wild_id", "wild_xv_thm"):
        rs = [r for r in recs.values() if r["task"] == t]
        summary[t] = {
            "n": len(rs),
            "acc": round(sum(1 for r in rs if r["correct"]) / len(rs), 4) if rs else 0.0,
        }
    # Conditional matching accuracy on wild items where wild_id was correct!
    id_ok_motifs = {r["id"].split("|")[1] for r in recs.values() if r["task"] == "wild_id" and r["correct"]}
    cond_xv = [r for r in recs.values() if r["task"] == "wild_xv_thm" and r["id"].split("|")[1] in id_ok_motifs]
    if cond_xv:
        summary["wild_xv_given_id_correct"] = {
            "n": len(cond_xv),
            "acc": round(sum(1 for r in cond_xv if r["correct"]) / len(cond_xv), 4),
        }
    store["summary"] = summary
    out_path.write_text(json.dumps(store, indent=2))
    print(f"=== B3 IN-THE-WILD SUMMARY ({args.tag}) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
