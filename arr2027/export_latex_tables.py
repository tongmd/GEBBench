#!/usr/bin/env python3
"""Export clean, publication-ready ACL ARR 2027 LaTeX tables from
arr2027/outputs/master_summary.json and c1/c2 outputs.

Outputs:
  arr2027/tables/tab_b1_controls.tex
  arr2027/tables/tab_catlab_v2.tex
  arr2027/tables/tab_d2_wild.tex
"""
from __future__ import annotations

import json
from pathlib import Path

ARR = Path(__file__).resolve().parent
OUT = ARR / "outputs"
TAB = ARR / "tables"
TAB.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    ("ca_gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("ca_gpt-6-luna", "GPT-6 Luna"),
    ("ca_deepseek-v4.1-flash", "DeepSeek-V4.1-Flash"),
    ("ca_glm-5.3-flash", "GLM-5.3-Flash"),
    ("ca_gemini-3.8-flash", "Gemini 3.8 Flash"),
    ("ca_claude-haiku-5-5", "Claude Haiku 5.5"),
]


def pct(v) -> str:
    return f"{100*v:.1f}" if isinstance(v, (int, float)) else "--"


def tok(v) -> str:
    return f"{v:.0f}" if isinstance(v, (int, float)) else "--"


def main():
    m = json.loads((OUT / "master_summary.json").read_text())
    b1 = m["B1_B2_controls"]
    cat = m["A1_A5_D1_catlab_v2"]
    wild = m["B3_in_the_wild"]
    d2 = m["D2_reconstruction"]

    # Table 1: B1/B2 Controlled Ablations
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"Model & Direct (No Menu) & Direct (Same Menu) & 1-Call CoT & Decomp. Sel. & Label Eq. & Prose Thm (B2) & Tok $\Delta$ (Menu) \\",
        r"\midrule",
    ]
    for tag, name in MODEL_ORDER:
        r = b1.get(tag, {})
        if "direct_nomenu" not in r:
            continue
        t_delta = "--"
        if "direct_nomenu_tok" in r and "same_menu_direct_tok" in r and r["direct_nomenu_tok"] > 0:
            dp = 100 * (r["same_menu_direct_tok"] - r["direct_nomenu_tok"]) / r["direct_nomenu_tok"]
            t_delta = f"{dp:+.0f}\\%"
        lines.append(
            f"{name} & {pct(r.get('direct_nomenu'))} & {pct(r.get('same_menu_direct'))} & "
            f"{pct(r.get('cot_label_then_match'))} & {pct(r.get('decomposed_model_sel'))} & "
            f"{pct(r.get('label_equality_det'))} & {pct(r.get('xv_scene_thm_prose'))} & {t_delta} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{Information- and call-matched controls on the 210 linked scene-to-story questions (\%).} Supplying the exact 4-motif operational menu (\emph{Same Menu}) improves every model while cutting reasoning tokens by 20--50\% on three frontier reasoning models, yet leaves a substantial residual gap closed only by explicit projection into abstract labels (\emph{1-Call CoT} / \emph{Decomposed}).}",
        r"\label{tab:b1-controls}",
        r"\end{table*}",
    ]
    (TAB / "tab_b1_controls.tex").write_text("\n".join(lines) + "\n")

    # Table 2: CatLab v2 Categorical Computation Hierarchy
    lines2 = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\begin{tabular}{@{}lccccccccc@{}}",
        r"\toprule",
        r"Model & Yoneda & Edit vs Nuis. & Endp. ID & Sq. Thm & Sq. Twins & Inv. $g^{-1}$ & Comp. Thm & Comp. Story & Synthesis \\",
        r"\midrule",
    ]
    for tag, name in MODEL_ORDER:
        r = cat.get(tag, {})
        if "composition_story" not in r:
            continue
        lines2.append(
            f"{name} & {pct(r.get('yoneda_exec'))} & {pct(r.get('id_vs_change'))} & "
            f"{pct(r.get('endpoint_id'))} & {pct(r.get('square_thm'))} & "
            f"{pct(r.get('square_story_twins'))} & {pct(r.get('inverse_thm'))} & "
            f"{pct(r.get('composition_thm'))} & \\textbf{{{pct(r.get('composition_story'))}}} & "
            f"{pct(r.get('synthesis'))} \\\\"
        )
    lines2 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{Categorical computation hierarchy across 1,520 exact-match items (\%).} Even models achieving 99--100\% on label-free Yoneda execution, structural synthesis, and edit detection suffer a severe cliff on two-step cross-voice morphism composition in the narrative voice (\emph{Comp. Story}), where 50--100\% of errors abort after Step~1.}",
        r"\label{tab:catlab-v2}",
        r"\end{table*}",
    ]
    (TAB / "tab_catlab_v2.tex").write_text("\n".join(lines2) + "\n")

    # Table 3: B3 In-the-Wild + D2 Conceptual Reconstruction
    lines3 = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Model & Wild ID & Wild Match$|{\rm ID}$ & D2 Same ($\Delta$) & D2 X-Voice ($\Delta$) \\",
        r"\midrule",
    ]
    for tag, name in MODEL_ORDER:
        w = wild.get(tag, {})
        dk = "d2_" + tag.replace("ca_", "")
        dr = d2.get(dk, {})
        if not w and not dr:
            continue
        wid = pct(w.get("wild_id", {}).get("acc")) if w else "--"
        wxv = pct(w.get("wild_xv_given_id_correct", {}).get("acc")) if w else "--"
        if dr and dr.get("n_episodes"):
            ds = f"{100*dr['same_voice_post_feedback_acc']:.1f} (+{100*(dr['same_voice_post_feedback_acc']-dr['same_voice_baseline_acc']):.0f})"
            dx = f"{100*dr['xvoice_post_feedback_acc']:.1f} (+{100*(dr['xvoice_post_feedback_acc']-dr['xvoice_baseline_acc']):.0f})"
        else:
            ds = dx = "--"
        lines3.append(f"{name} & {wid} & {wxv} & {ds} & {dx} \\\\")
    lines3 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{Generalization to naturally occurring examples (B3, $n{=}40$) and failure-driven conceptual reconstruction (D2).} Matching accuracy drops 13--39\,pp below recognition on non-synthetic examples; counterexample feedback yields large cross-voice reconstruction gains on reasoning models.}",
        r"\label{tab:wild-d2}",
        r"\end{table}",
    ]
    (TAB / "tab_d2_wild.tex").write_text("\n".join(lines3) + "\n")
    print(f"Exported 3 ACL LaTeX tables -> {TAB}")


if __name__ == "__main__":
    main()
