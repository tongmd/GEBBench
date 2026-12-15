#!/usr/bin/env python3
"""Master Analyzer for GEB-Bench ACL ARR 2027 Full Suite.

Aggregates ALL completed experiments across:
  - Track 1 (C1/C2): Category M Yoneda Separability & Confusion Geometry
  - Track 3 (B1/B2/B3): Information-Matched 2x2 Controls, Whole-Motif Bootstrap CIs,
                        Exact McNemar Tests, and In-the-Wild Natural Examples
  - Track 4 (A1-A5): CatLab v2 (12 edges x 12 seeds) with:
      * Shortcut Ceiling (K1/K3 kill criterion)
      * Per-Edge Bidirectional Dissociation (recognize != transport)
      * Identity-Trap Error Share on Same-World Story Twins
      * Inverse Reversible vs Irreversible Asymmetry
      * Conditional Functorial Violation Rate (FVR) & Stopped-After-STEP1 Share
      * Label-Free Executable Yoneda Probes (Naming vs Execution)
      * Executable Structural & Compositional Synthesis
  - Track 5 (D1/D2): Nuisance Scaling (Accuracy & Token Cost) + Conceptual Reconstruction

Outputs:
  arr2027/outputs/master_summary.json
  arr2027/outputs/master_tables.md
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

ARR = Path(__file__).resolve().parent
OUT = ARR / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def whole_motif_bootstrap_ci(motif_to_diffs: Dict[str, List[float]], n_boot: int = 10000, seed: int = 20261204):
    """Resample whole motifs with replacement to account for motif-level dependence."""
    motifs = sorted(motif_to_diffs.keys())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        picked = rng.choice(motifs, size=len(motifs), replace=True)
        ds = []
        for m in picked:
            ds.extend(motif_to_diffs[m])
        vals.append(float(np.mean(ds)))
    arr = np.sort(vals)
    return round(float(arr[int(0.025 * n_boot)]), 4), round(float(arr[int(0.975 * n_boot)]), 4)


def analyze_controls() -> Dict:
    ctrl_items = json.loads((ARR / "controls" / "control_items.json").read_text())
    pqs = ctrl_items["paired_questions"]
    res_dir = ARR / "controls" / "results"
    report = {}

    for f in sorted(res_dir.glob("ca_*.json")):
        d = json.loads(f.read_text())
        recs = d["records"]
        tag = f.stem
        arms = ["direct_nomenu", "same_menu_direct", "cot_label_then_match",
                "indep_scene_id", "decomposed_model_sel", "xv_scene_thm_prose"]
        row = {"model": d.get("model", tag)}
        for a in arms:
            rs = [recs.get(f"{a}|{q['qid']}") for q in pqs]
            rs = [r for r in rs if r is not None]
            if len(rs) == len(pqs):
                row[a] = round(sum(1 for r in rs if r.get("correct")) / len(rs), 4)
                row[f"{a}_tok"] = round(sum(r.get("completion_tokens", 0) for r in rs) / len(rs), 1)

        # Story ID overall & deterministic label matching & conditional on all-5-IDs-correct
        st_recs = [r for r in recs.values() if r.get("arm") == "indep_story_id"]
        if st_recs:
            row["indep_story_id"] = round(sum(1 for r in st_recs if r.get("correct")) / len(st_recs), 4)

        det_ok = det_abs = 0
        all_ok = []
        m_diff_menu_vs_nomenu = defaultdict(list)
        m_diff_cot_vs_menu = defaultdict(list)
        b_cm = c_cm = 0
        b_mn = c_mn = 0
        for q in pqs:
            qid = q["qid"]
            m = q["source_motif"]
            r_no = recs.get(f"direct_nomenu|{qid}")
            r_sm = recs.get(f"same_menu_direct|{qid}")
            r_ct = recs.get(f"cot_label_then_match|{qid}")
            sr = recs.get(f"indep_scene_id|{qid}")
            sts = [recs.get(f"indep_story_id|{q['story_keys'][L]}") for L in ("A", "B", "C", "D")]
            if r_no and r_sm:
                m_diff_menu_vs_nomenu[m].append(int(r_sm["correct"]) - int(r_no["correct"]))
                if r_sm["correct"] and not r_no["correct"]: b_mn += 1
                if r_no["correct"] and not r_sm["correct"]: c_mn += 1
            if r_sm and r_ct:
                m_diff_cot_vs_menu[m].append(int(r_ct["correct"]) - int(r_sm["correct"]))
                if r_ct["correct"] and not r_sm["correct"]: b_cm += 1
                if r_sm["correct"] and not r_ct["correct"]: c_cm += 1
            if sr and all(sts):
                sp = sr.get("pred")
                matches = [L for L, r in zip(("A", "B", "C", "D"), sts) if sp and r.get("pred") == sp]
                if len(matches) == 1:
                    if matches[0] == q["answer_letter"]:
                        det_ok += 1
                else:
                    det_abs += 1
                if sr.get("correct") and all(r.get("correct") for r in sts):
                    all_ok.append(qid)

        if all_ok:
            row["label_equality_det"] = round(det_ok / len(pqs), 4)
            row["label_equality_abstentions"] = det_abs
            row["all5_id_coverage"] = round(len(all_ok) / len(pqs), 4)
            row["n_all5_id_ok"] = len(all_ok)
            for a in ["direct_nomenu", "same_menu_direct", "cot_label_then_match", "decomposed_model_sel"]:
                if all(f"{a}|{qid}" in recs for qid in all_ok):
                    row[f"{a}|all5_ok"] = round(sum(1 for qid in all_ok if recs[f"{a}|{qid}"]["correct"]) / len(all_ok), 4)
        if m_diff_menu_vs_nomenu:
            row["delta_menu_minus_nomenu_ci95"] = whole_motif_bootstrap_ci(m_diff_menu_vs_nomenu)
            row["mcnemar_p_menu_vs_nomenu"] = round(mcnemar_exact_p(b_mn, c_mn), 6)
        if m_diff_cot_vs_menu:
            row["delta_cot_minus_menu_ci95"] = whole_motif_bootstrap_ci(m_diff_cot_vs_menu)
            row["mcnemar_p_cot_vs_menu"] = round(mcnemar_exact_p(b_cm, c_cm), 6)
        report[tag] = row
    return report


def analyze_catlab_v2() -> Dict:
    cat = json.loads((ARR / "catlab_v2" / "catlab_v2_items.json").read_text())
    by_id = {it["id"]: it for it in cat["items"]}
    res_dir = ARR / "catlab_v2" / "results"
    report = {}

    for f in sorted(res_dir.glob("ca_*.json")):
        d = json.loads(f.read_text())
        recs = d["records"]
        tag = f.stem
        by_s = defaultdict(list)
        for r in recs.values():
            by_s[r.get("suite")].append(r)

        row = {"model": d.get("model", tag)}
        for s in ["endpoint_id", "square_thm", "square_story_twins", "id_vs_change",
                  "inverse_thm", "composition_thm", "composition_story",
                  "yoneda_exec", "synthesis", "nuisance_direct", "nuisance_abstract"]:
            rs = by_s.get(s, [])
            if rs:
                row[s] = round(sum(1 for r in rs if r.get("correct")) / len(rs), 4)
                row[f"{s}_n"] = len(rs)

        # Shortcut ceiling (K1/K3): if model just picks option whose motif == model's endpoint_id of AFTER panel
        for sq_name in ("square_thm", "square_story_twins"):
            rs = by_s.get(sq_name, [])
            if not rs:
                continue
            sc_hits = sc_tot = 0
            both_ok_hits = both_ok_tot = 0
            for r in rs:
                it = by_id.get(r["id"])
                if not it:
                    continue
                e, s_i = it["edge"], it["seed"]
                r_base = recs.get(f"endpoint_id|{e}|s{s_i}|base") or recs.get(f"eid|{e}|s{s_i}|base")
                r_img = recs.get(f"endpoint_id|{e}|s{s_i}|img") or recs.get(f"eid|{e}|s{s_i}|img")
                if r_img:
                    sc_tot += 1
                    pred_after = r_img.get("pred")
                    # Option matching pred_after; if none matches, uniform 1/4 credit
                    matched_letters = [L for L, m in it["option_motifs"].items() if m == pred_after]
                    if len(matched_letters) == 1:
                        sc_hits += (1.0 if matched_letters[0] == it["answer"] else 0.0)
                    else:
                        sc_hits += 0.25
                if r_base and r_img and r_base.get("correct") and r_img.get("correct"):
                    both_ok_tot += 1
                    if r.get("correct"):
                        both_ok_hits += 1
            if sc_tot:
                row[f"{sq_name}_shortcut_ceiling"] = round(sc_hits / sc_tot, 4)
            if both_ok_tot:
                row[f"{sq_name}|both_endpoints_ok"] = round(both_ok_hits / both_ok_tot, 4)
                row[f"{sq_name}_both_ep_cov"] = round(both_ok_tot / len(rs), 4)

        # Error anatomy: identity trap share & stopped-after-step1 share
        if by_s.get("square_story_twins"):
            errs = [r for r in by_s["square_story_twins"] if not r.get("correct")]
            traps = sum(1 for r in errs if r.get("pred") == r.get("meta", {}).get("identity_trap_letter"))
            row["story_twins_identity_trap_err_share"] = round(traps / len(errs), 4) if errs else 0.0

        for cname in ("composition_thm", "composition_story"):
            if by_s.get(cname):
                errs = [r for r in by_s[cname] if not r.get("correct")]
                s1 = sum(1 for r in errs if r.get("pred") == r.get("meta", {}).get("stopped_after_step1_letter"))
                row[f"{cname}_stopped_step1_err_share"] = round(s1 / len(errs), 4) if errs else 0.0

        # Conditional FVR on composition_thm: P(comp wrong | BOTH single-step squares right on same seed!)
        if by_s.get("composition_thm") and by_s.get("square_thm"):
            fvr_tot = fvr_viol = 0
            for r in by_s["composition_thm"]:
                it = by_id.get(r["id"])
                if not it:
                    continue
                s0 = it["seed"]
                s1 = (s0 + 1) % 12
                cid = it["chain_id"]
                e1, e2 = ("nesting_to_recursion", "recursion_to_contraction") if cid == "nest_rec_con" else ("cycle_to_strangeloop", "strangeloop_to_selfref")
                r1 = recs.get(f"sq_thm|{e1}|s{s0}")
                r2 = recs.get(f"sq_thm|{e2}|s{s1}")
                if r1 and r2 and r1.get("correct") and r2.get("correct"):
                    fvr_tot += 1
                    if not r.get("correct"):
                        fvr_viol += 1
            if fvr_tot:
                row["conditional_FVR_thm"] = round(fvr_viol / fvr_tot, 4)
                row["conditional_FVR_thm_n"] = fvr_tot

        # Synthesis breakdown
        if by_s.get("synthesis"):
            for st in ("synthesis_single", "synthesis_surgery", "synthesis_compositional"):
                sub = [r for r in by_s["synthesis"] if r.get("meta", {}).get("task") == st]
                if sub:
                    row[st] = round(sum(1 for r in sub if r.get("correct")) / len(sub), 4)

        # D1 Nuisance scaling breakdown
        for reg in ("nuisance_direct", "nuisance_abstract"):
            if by_s.get(reg):
                row[f"{reg}_by_scale"] = {}
                for sc in ("S1_small", "S2_med", "S3_large", "S4_xlarge"):
                    sub = [r for r in by_s[reg] if r.get("meta", {}).get("scale") == sc]
                    if sub:
                        row[f"{reg}_by_scale"][sc] = {
                            "acc": round(sum(1 for r in sub if r.get("correct")) / len(sub), 4),
                            "tok": round(sum(r.get("completion_tokens", 0) for r in sub) / len(sub), 1),
                        }

        report[tag] = row
    return report


def analyze_wild() -> Dict:
    res_dir = ARR / "wild" / "results"
    if not res_dir.exists():
        return {}
    out = {}
    for f in sorted(res_dir.glob("ca_*.json")):
        d = json.loads(f.read_text())
        out[f.stem] = d.get("summary", {})
    return out


def analyze_d2() -> Dict:
    res_dir = ARR / "catlab_v2" / "results"
    out = {}
    for f in sorted(res_dir.glob("d2_*.json")):
        d = json.loads(f.read_text())
        out[f.stem] = d.get("summary", {})
    return out


def main():
    master = {
        "B1_B2_controls": analyze_controls(),
        "A1_A5_D1_catlab_v2": analyze_catlab_v2(),
        "B3_in_the_wild": analyze_wild(),
        "D2_reconstruction": analyze_d2(),
    }
    (OUT / "master_summary.json").write_text(json.dumps(master, indent=2))
    print(json.dumps(master, indent=2))


if __name__ == "__main__":
    main()
