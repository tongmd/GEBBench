#!/usr/bin/env python3
"""Generate publication-ready ACL ARR 2027 figures (PDF + 300 DPI PNG) from
arr2027/outputs/master_summary.json and c2_category_geometry.json.

Re-runnable anytime as additional models finish!
Outputs: arr2027/figures/fig{1..4}_*.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARR = Path(__file__).resolve().parent
OUT = ARR / "outputs"
FIG = ARR / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PAL = {
    "ca_gpt-6-luna": ("GPT-6 Luna", "#2b5c8f"),
    "ca_gemini-4-hydrogen": ("Gemini 4 Hydrogen", "#6b4c9a"),
    "ca_gemini-3.8-flash": ("Gemini 3.8 Flash", "#c44e34"),
    "ca_claude-haiku-5-5": ("Claude Haiku 5.5", "#2f855a"),
    "ca_glm-5.3-flash": ("GLM-5.3-Flash", "#d69e2e"),
    "ca_deepseek-v4.1-flash": ("DeepSeek-V4.1-Flash", "#718096"),
}


def save(fig, stem: str):
    fig.tight_layout()
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG / stem}.pdf/.png")


def fig1_category_geometry():
    c2 = json.loads((OUT / "c2_category_geometry.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Panel A: Error enrichment by category hop distance
    hops = ["1-Hop\n(Generating Morphism)", "2-Hop", "3+ Hops"]
    keys = ["hop_1", "hop_2", "hop_3plus"]
    vals = [c2["error_concentration_by_category_hop"][k]["enrichment"] for k in keys]
    colors = ["#b3402a", "#7a8b99", "#b8c0c8"]
    bars = ax1.bar(hops, vals, color=colors, width=0.55, edgecolor="#222", linewidth=0.7)
    ax1.axhline(1.0, color="#333", linestyle=":", linewidth=1.2, label="Uniform chance (1.0x)")
    for b, v in zip(bars, vals):
        y_txt = v + 0.06 if abs(v - 1.0) > 0.25 else (v - 0.16 if v < 1.0 else v + 0.08)
        col_t = "#111"
        ax1.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.2f}x", ha="center", va="bottom", fontweight="bold", color=col_t)
    ax1.set_ylabel("Error Enrichment (Observed / Chance)")
    ax1.set_ylim(0, 2.95)
    ax1.set_title(f"(a) {c2['total_id_errors']:,} ID Errors Concentrate on 1-Hop Morphisms")
    ax1.legend(frameon=False, loc="upper right", fontsize=9)

    # Panel B: 1-hop enrichment across all 4 voices
    v_order = [("theorem2motif", "Theorem"), ("skeleton2motif", "Skeleton"),
               ("scene2motif", "Scene"), ("story2motif", "Story")]
    v_labels = [x[1] for x in v_order]
    v_vals = [c2["voice_1hop_enrichment"][x[0]]["enrichment"] for x in v_order]
    bars2 = ax2.bar(v_labels, v_vals, color="#2b5c8f", width=0.55, edgecolor="#222", linewidth=0.7)
    ax2.axhline(1.0, color="#333", linestyle=":", linewidth=1.2)
    for b, v in zip(bars2, v_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}x", ha="center", va="bottom", fontweight="bold")
    ax2.set_ylabel("1-Hop Morphism Error Enrichment")
    ax2.set_ylim(0, 3.1)
    ax2.set_title(f"(b) Uniform Across All Voices (Mantel p={c2['mantel_p_category_dist']})")
    save(fig, "fig1_category_geometry")


def fig2_b1_controls(master: dict):
    b1 = master["B1_B2_controls"]
    ready = [k for k in PAL if k in b1 and "direct_nomenu" in b1[k] and "same_menu_direct" in b1[k]]
    if not ready:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # Panel A: Accuracy ladder across models
    arms = [("direct_nomenu", "Direct\n(No Menu)"), ("same_menu_direct", "Direct\n(Same Menu)"),
            ("cot_label_then_match", "1-Call CoT\n(Label->Match)"), ("decomposed_model_sel", "Decomposed\n(Model Sel.)")]
    x = np.arange(len(arms))
    w = 0.72 / max(len(ready), 1)
    for i, tag in enumerate(ready):
        lbl, col = PAL[tag]
        vals = [100 * b1[tag].get(a[0], np.nan) for a in arms]
        offset = (i - (len(ready) - 1) / 2) * w
        bars = ax1.bar(x + offset, vals, width=w * 0.92, label=lbl, color=col, edgecolor="#222", linewidth=0.5)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax1.axhline(25, color="#888", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([a[1] for a in arms], fontsize=8.8)
    ax1.set_ylabel("Scene-to-Story Accuracy (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Information vs. Explicit Abstraction Controls (n=210)")
    ax1.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))

    # Panel B: Token cost reduction vs accuracy gain when supplying abstract menu (direct_nomenu -> same_menu_direct)
    tok_ready = [k for k in ready if "direct_nomenu_tok" in b1[k] and "same_menu_direct_tok" in b1[k]]
    y_pos = np.arange(len(tok_ready))
    deltas_acc = [100 * (b1[k]["same_menu_direct"] - b1[k]["direct_nomenu"]) for k in tok_ready]
    pct_tok = [100 * (b1[k]["same_menu_direct_tok"] - b1[k]["direct_nomenu_tok"]) / max(b1[k]["direct_nomenu_tok"], 1) for k in tok_ready]
    ax2.barh(y_pos - 0.18, deltas_acc, height=0.34, color="#2f855a", label="Accuracy Gain (+pp)", edgecolor="#222", linewidth=0.5)
    ax2.barh(y_pos + 0.18, pct_tok, height=0.34, color="#b3402a", label="Reasoning Token Change (%)", edgecolor="#222", linewidth=0.5)
    ax2.axvline(0, color="#222", linewidth=0.9)
    for y, da, dt in zip(y_pos, deltas_acc, pct_tok):
        ax2.text(da + 1.2, y - 0.18, f"+{da:.1f}pp", va="center", ha="left", fontsize=8, fontweight="bold", color="#22543d")
        ha = "right" if dt < 0 else "left"
        dx = -1.2 if dt < 0 else 1.2
        ax2.text(dt + dx, y + 0.18, f"{dt:+.0f}%", va="center", ha=ha, fontsize=8, fontweight="bold", color="#742a2a")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([PAL[k][0] for k in tok_ready], fontsize=8.8)
    ax2.set_xlim(-68, 66)
    ax2.set_xlabel("Change from Direct (No Menu) -> Direct (Same Menu)")
    ax2.set_title("(b) Abstract Vocabulary Cuts Cost While Raising Accuracy", pad=22)
    ax2.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.005))
    save(fig, "fig2_b1_controls_and_tokens")


def fig3_catlab_hierarchy(master: dict):
    cat = master["A1_A5_D1_catlab_v2"]
    ready = [k for k in PAL if k in cat and "composition_story" in cat[k]]
    if not ready:
        return

    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    stages = [
        ("yoneda_exec", "L1: Yoneda\nExec (200)"),
        ("id_vs_change", "L1: Edit vs\nNuisance (288)"),
        ("endpoint_id", "L1: Endpoint\nID (288)"),
        ("square_thm", "L2: 1-Step\nTheorem (144)"),
        ("square_story_twins", "L2: 1-Step\nTwins (144)"),
        ("inverse_thm", "L2: Inverse\ng^-1 (144)"),
        ("composition_thm", "L3: 2-Step\nTheorem (24)"),
        ("composition_story", "L3: 2-Step\nStory (24)"),
        ("synthesis", "L4: Exec.\nSynthesis (72)"),
    ]
    x = np.arange(len(stages))
    w = 0.82 / len(ready)
    for i, tag in enumerate(ready):
        lbl, col = PAL[tag]
        vals = [100 * cat[tag].get(s[0], np.nan) for s in stages]
        offset = (i - (len(ready) - 1) / 2) * w
        bars = ax.bar(x + offset, vals, width=w * 0.90, label=lbl, color=col, edgecolor="#222", linewidth=0.5)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(25, color="#999", linestyle=":", linewidth=1.1, label="4-way chance (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in stages], fontsize=8.8)
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Categorical Computation Cliff: Isolated Execution Succeeds, 2-Step Cross-Voice Composition Collapses", pad=26)
    ax.legend(frameon=False, ncol=len(ready) + 1, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.4)
    save(fig, "fig3_catlab_hierarchy")


def fig4_d2_reconstruction(master: dict):
    d2 = master["D2_reconstruction"]
    tags = [k for k in sorted(d2.keys()) if d2[k].get("n_episodes", 0) > 0]
    if not tags:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    x = np.arange(len(tags))
    short_names = {
        "d2_claude-haiku-5-5": "Claude\nHaiku 5.5",
        "d2_deepseek-v4.1-flash": "DeepSeek\nV4.1-Flash",
        "d2_gemini-3.8-flash": "Gemini 3.8\nFlash",
        "d2_gemini-4-hydrogen": "Gemini 4\nHydrogen",
        "d2_gpt-6-luna": "GPT-6\nLuna",
    }
    labels = [short_names.get(k, k) for k in tags]
    w = 0.34

    sb = [100 * d2[k]["same_voice_baseline_acc"] for k in tags]
    sp = [100 * d2[k]["same_voice_post_feedback_acc"] for k in tags]
    ax1.bar(x - w / 2, sb, w, label="Pre-Feedback (Fresh Seed)", color="#b8c0c8", edgecolor="#222", linewidth=0.6)
    ax1.bar(x + w / 2, sp, w, label="Post-Counterexample", color="#2b5c8f", edgecolor="#222", linewidth=0.6)
    for i, (b, p) in enumerate(zip(sb, sp)):
        ax1.text(i + w / 2, p + 1.5, f"{p:.1f}%\n(+{p-b:.0f})", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 115); ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Same-Voice Revision (Story Twins, n=36)")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")

    xb = [100 * d2[k]["xvoice_baseline_acc"] for k in tags]
    xp = [100 * d2[k]["xvoice_post_feedback_acc"] for k in tags]
    ax2.bar(x - w / 2, xb, w, label="Pre-Feedback (Fresh Seed)", color="#b8c0c8", edgecolor="#222", linewidth=0.6)
    ax2.bar(x + w / 2, xp, w, label="Post-Counterexample", color="#b3402a", edgecolor="#222", linewidth=0.6)
    for i, (b, p) in enumerate(zip(xb, xp)):
        ax2.text(i + w / 2, p + 1.5, f"{p:.1f}%\n(+{p-b:.0f})", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 115); ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Cross-Voice Conceptual Transfer (Story -> Theorem)")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "fig4_d2_reconstruction")


def main():
    master = json.loads((OUT / "master_summary.json").read_text())
    fig1_category_geometry()
    fig2_b1_controls(master)
    fig3_catlab_hierarchy(master)
    fig4_d2_reconstruction(master)


if __name__ == "__main__":
    main()
