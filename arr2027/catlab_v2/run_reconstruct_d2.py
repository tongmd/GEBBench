#!/usr/bin/env python3
"""Track 5 (D2): Failure-Driven Conceptual Reconstruction Probe.

Directly operationalizes Section 06 of gebbench.stonezhang.com:
  "When an abstraction fails at another scale or under a counterfactual intervention,
   the agent should learn to reconstruct its representation."

Protocol (multi-turn, exact-match):
  1. Take items where the model FAILED on `square_story_twins` (edge g, seed s).
  2. Give minimal counterexample feedback on THAT failed item (explaining WHY the
     chosen option failed the structural invariant of g, without giving away future items).
  3. Test TWO immediate follow-ups in the same conversation context:
       (a) Local Same-Voice Transfer: a NEW seed s' of the SAME edge g in story_twins.
       (b) Cross-Voice Conceptual Transfer: a NEW seed s' of the SAME edge g in theorem voice
           (and an inverse/composition probe on edge g!).
  Measures: Local Patching Gain vs True Cross-Voice Conceptual Reconstruction Gain!

Usage:
  python3 arr2027/catlab_v2/run_reconstruct_d2.py \
      --catlab-result arr2027/catlab_v2/results/ca_gpt-6-luna.json \
      --model gpt-6-luna --tag d2_gpt-6-luna
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
ARR = ROOT.parent
sys.path.insert(0, str(ARR / "controls"))
from run_controls import fmt_options, img_b64, load_env_local, parse_json_field  # noqa: E402


def call_multi_turn(base: str, key: str, model: str, messages: List[Dict], max_tokens: int = 8192) -> str:
    payload = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    data = json.dumps(payload).encode("utf-8")
    url = base.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = body["choices"][0]["message"].get("content") or ""
            if raw.strip():
                return raw
        except Exception as e:
            if "temperature" in str(e).lower() and "temperature" in payload:
                payload.pop("temperature", None)
                data = json.dumps(payload).encode("utf-8")
            time.sleep(2 * (attempt + 1))
    return ""


def main():
    load_env_local()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("CHATANYWHERE_BASE_URL", "https://api.chatanywhere.tech/v1"))
    ap.add_argument("--key", default=os.environ.get("CHATANYWHERE_API_KEY", ""))
    ap.add_argument("--catlab-result", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-episodes", type=int, default=36)
    args = ap.parse_args()

    cat = json.loads((ROOT / "catlab_v2_items.json").read_text())
    man = json.loads((ROOT / "pairs" / "manifest_v2.json").read_text())
    edge_change = {p["edge"]: p["change"] for p in man["pairs"]}
    by_id = {it["id"]: it for it in cat["items"]}
    res = json.loads(Path(args.catlab_result).read_text())["records"]

    # Collect failed square_story_twins episodes where we have a fresh seed (s+1)%12
    failed = [
        r for r in res.values()
        if r.get("suite") == "square_story_twins" and not r.get("correct")
    ][: args.max_episodes]

    episodes = []
    for r in failed:
        it0 = by_id[r["id"]]
        e, s = it0["edge"], it0["seed"]
        s_next = (s + 1) % 12
        it_same = by_id[f"sq_twin|{e}|s{s_next}"]
        it_xvoice = by_id[f"sq_thm|{e}|s{s_next}"]

        # Turn 1: replay failed item + model's wrong choice + minimal structural counterexample
        p0 = (
            "Previously, on this structural change g (BEFORE -> AFTER), you selected option "
            f"[{r.get('pred')}], which was INCORRECT. The true structural change g is: {edge_change[e]}. "
            f"The correct option was [{it0['answer']}] because it enacts that exact structural change rather than "
            "a surface rewrite or a different structural edit.\n\n"
            "Now revise your internal rule for structural change g and solve a NEW instance in the SAME story voice:\n\n"
            "Story for BEFORE:\n" + it_same["before_text"] + "\n\n" + fmt_options(it_same["options"]) +
            '\n\nOutput JSON only: {"choice": "A|B|C|D"}'
        )
        msg_same = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_b64(it_same["image"])}},
                {"type": "text", "text": p0},
            ],
        }]
        raw_same = call_multi_turn(args.base, args.key, args.model, msg_same)
        pred_same = parse_json_field(raw_same, "choice", ["A", "B", "C", "D"])

        # Turn 2 (Cross-voice transfer of reconstructed concept): new theorem instance of SAME edge g
        p_xv = (
            "Now apply your revised understanding of the SAME structural change g to a DIFFERENT voice "
            "(a masked mathematical theorem):\n\n"
            "Theorem for BEFORE:\n" + it_xvoice["before_text"] + "\n\n" + fmt_options(it_xvoice["options"]) +
            '\n\nOutput JSON only: {"choice": "A|B|C|D"}'
        )
        msg_xv = msg_same + [
            {"role": "assistant", "content": raw_same},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_b64(it_xvoice["image"])}},
                {"type": "text", "text": p_xv},
            ]},
        ]
        raw_xv = call_multi_turn(args.base, args.key, args.model, msg_xv)
        pred_xv = parse_json_field(raw_xv, "choice", ["A", "B", "C", "D"])

        base_same_ok = bool(res.get(it_same["id"], {}).get("correct"))
        base_xv_ok = bool(res.get(it_xvoice["id"], {}).get("correct"))
        episodes.append({
            "failed_id": it0["id"], "edge": e,
            "same_voice_id": it_same["id"], "baseline_same_ok": base_same_ok,
            "post_feedback_same_ok": (pred_same == it_same["answer"]),
            "xvoice_id": it_xvoice["id"], "baseline_xvoice_ok": base_xv_ok,
            "post_feedback_xvoice_ok": (pred_xv == it_xvoice["answer"]),
        })

    n = len(episodes)
    summary = {
        "n_episodes": n,
        "same_voice_baseline_acc": round(sum(x["baseline_same_ok"] for x in episodes) / n, 4) if n else 0,
        "same_voice_post_feedback_acc": round(sum(x["post_feedback_same_ok"] for x in episodes) / n, 4) if n else 0,
        "xvoice_baseline_acc": round(sum(x["baseline_xvoice_ok"] for x in episodes) / n, 4) if n else 0,
        "xvoice_post_feedback_acc": round(sum(x["post_feedback_xvoice_ok"] for x in episodes) / n, 4) if n else 0,
    }
    out_path = ROOT / "results" / f"{args.tag}.json"
    out_path.write_text(json.dumps({"model": args.model, "summary": summary, "episodes": episodes}, indent=2))
    print("=== D2 CONCEPTUAL RECONSTRUCTION SUMMARY ===", args.tag)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
