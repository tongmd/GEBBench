#!/usr/bin/env python3
"""Track 2 (U1 & U2): Score double-blind human annotations, compute IAA
(Cohen's kappa, Krippendorff's alpha, Jaccard on valid sets S(x)), derive the
Gold Uniqueness Subset, and recompute exact item-ID intersections and
set-valued matching accuracy on model results.

Usage:
  python3 arr2027/blind_annotator/score_blind_iaa.py \
      arr2027/blind_annotator/submissions/blind_annotations_*.json
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

DIR = Path(__file__).resolve().parent
REPO = DIR.parent.parent
OUT = DIR.parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def cohens_kappa(a: List[str], b: List[str]) -> float:
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    labels = set(ca) | set(cb)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    return 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)


def krippendorff_alpha_nominal(ratings: List[List[str]]) -> float:
    """ratings: list of annotator label lists (shape R x N)."""
    R = len(ratings)
    N = len(ratings[0])
    # Observed disagreement Do
    Do_num = 0.0
    Do_den = 0.0
    all_vals = []
    for j in range(N):
        vals = [ratings[r][j] for r in range(R) if ratings[r][j] is not None]
        m = len(vals)
        if m < 2:
            continue
        all_vals.extend(vals)
        disagree = sum(1 for i in range(m) for k in range(i + 1, m) if vals[i] != vals[k])
        Do_num += 2.0 * disagree / (m - 1)
        Do_den += m
    if Do_den == 0:
        return 0.0
    Do = Do_num / Do_den
    cnt = Counter(all_vals)
    tot = len(all_vals)
    De = 1.0 - sum(c * (c - 1) for c in cnt.values()) / (tot * (tot - 1)) if tot > 1 else 0.0
    return 1.0 if De == 0 else 1.0 - Do / De


def main():
    files = []
    for arg in sys.argv[1:]:
        files.extend(glob.glob(arg))
    if not files:
        print("Usage: score_blind_iaa.py <annotations_A1.json> <annotations_A2.json> ...")
        sys.exit(1)

    key = {x["blind_id"]: x for x in json.loads((DIR / "PRIVATE_KEY.json").read_text())}
    subs = [json.loads(Path(f).read_text()) for f in sorted(files)]
    bids = sorted(key.keys())

    # Primary ratings matrix (R x N)
    prim_mat = []
    valid_sets: Dict[str, List[Set[str]]] = defaultdict(list)
    for s in subs:
        row = []
        for b in bids:
            ans = s["answers"].get(b, {})
            p = ans.get("primary")
            row.append(p)
            vs = set()
            if p and p != "NONE_OR_UNCLEAR":
                vs.add(p)
            for sec in ans.get("additional_valid", []):
                if sec != "NONE_OR_UNCLEAR":
                    vs.add(sec)
            valid_sets[b].append(vs)
        prim_mat.append(row)

    # Compute IAA
    alpha_all = krippendorff_alpha_nominal(prim_mat)
    pairwise_kappa = {}
    for i in range(len(subs)):
        for j in range(i + 1, len(subs)):
            pair_a, pair_b = [], []
            for k in range(len(bids)):
                if prim_mat[i][k] and prim_mat[j][k]:
                    pair_a.append(prim_mat[i][k])
                    pair_b.append(prim_mat[j][k])
            if pair_a:
                k_name = f"{subs[i]['annotator_id']}_vs_{subs[j]['annotator_id']}"
                pairwise_kappa[k_name] = round(cohens_kappa(pair_a, pair_b), 4)

    # Voice-stratified uniqueness & Gold Subset
    by_voice = defaultdict(lambda: Counter())
    gold_unique_orig_ids = []
    consensus_valid_map = {}

    for idx_b, b in enumerate(bids):
        meta = key[b]
        v = meta["voice"]
        intended = meta["intended_motif"]
        prims = [prim_mat[r][idx_b] for r in range(len(subs)) if prim_mat[r][idx_b]]
        sets = valid_sets[b]
        union_s = set().union(*sets) if sets else set()
        inter_s = set.intersection(*sets) if sets else set()
        consensus_valid_map[meta["orig_id"]] = {
            "intended": intended,
            "voice": v,
            "human_primary_votes": prims,
            "union_valid": sorted(union_s),
            "intersection_valid": sorted(inter_s),
        }
        by_voice[v]["total"] += 1
        unanimous_primary = len(prims) == len(subs) and len(set(prims)) == 1
        unanimous_intended = unanimous_primary and prims[0] == intended
        strict_unique = unanimous_intended and all(len(s) == 1 for s in sets)
        if strict_unique:
            by_voice[v]["strict_unique_intended"] += 1
            gold_unique_orig_ids.append(meta["orig_id"])
        elif unanimous_intended:
            by_voice[v]["primary_intended_with_co_motif"] += 1
        elif intended in union_s:
            by_voice[v]["intended_in_valid_set_only"] += 1
        else:
            by_voice[v]["disagree_with_intended"] += 1

    # Unique-intersection audit on existing crossvoice items
    v2 = json.loads((REPO / "eval" / "items_v2.json").read_text())
    scene_to_xv = {}
    for it in v2["items"]:
        if it["task"] == "crossvoice":
            scene_to_xv[it["image"]] = it

    unique_intersection_check = Counter()
    for b in bids:
        meta = key[b]
        if meta["voice"] != "scene":
            continue
        xv = scene_to_xv.get(meta["image"])
        if not xv:
            continue
        s_x = set(consensus_valid_map[meta["orig_id"]]["union_valid"])
        ans_letter = xv["answer"]
        distractor_motifs = {m for l, m in xv["option_motifs"].items() if l != ans_letter}
        overlap = s_x & distractor_motifs
        unique_intersection_check["checked_scenes"] += 1
        if meta["intended_motif"] in s_x and not overlap:
            unique_intersection_check["strict_unique_intersection"] += 1
        elif overlap:
            unique_intersection_check["distractor_collides_with_co_motif"] += 1

    report = {
        "n_annotators": len(subs),
        "annotators": [s["annotator_id"] for s in subs],
        "n_items": len(bids),
        "krippendorff_alpha_primary": round(alpha_all, 4),
        "pairwise_cohens_kappa": pairwise_kappa,
        "by_voice_uniqueness": {v: dict(c) for v, c in by_voice.items()},
        "gold_unique_count": len(gold_unique_orig_ids),
        "gold_unique_orig_ids": gold_unique_orig_ids,
        "unique_intersection_audit": dict(unique_intersection_check),
        "item_consensus_map": consensus_valid_map,
    }
    out_path = OUT / "u1_u2_blind_iaa_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "item_consensus_map"}, indent=2))


if __name__ == "__main__":
    main()
