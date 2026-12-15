#!/usr/bin/env python3
"""Matched comparisons, token accounting, vector plots and booktabs tables.

The five experiments require complete matched sets. The separate historical
wild/reconstruction block uses only available summaries, never live calls.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, ScalarFormatter
import numpy as np
from scipy.stats import binomtest

from run_cogtools import TEACHERS, succeeded, parse_encoder_tool

DIR = Path(__file__).resolve().parent
ARR = DIR.parent
OUT_DIR, TAB_DIR, FIG_DIR = DIR / "outputs", DIR / "tables", ARR / "figures"
MODELS = [
    ("gpt-6-luna", "GPT-6 Luna", "#2b5c8f"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen", "#6b4c9a"),
    ("claude-haiku-5-5", "Claude Haiku 5.5", "#2f855a"),
]
VOCAB = "ct1_vocab_deconfound"
AMORT = "ct2_amortization"
SCALE = "ct3_asymptotic_scaling"
COMP = "ct4_compositional_stepping_stones"
ISO = "ct5_categorical_isomorphism"
SQUARE, XOBJ = "cross_voice_functorial_square", "cross_object_operator_isomorphism"
SIZES = [8, 32, 128, 512, 2048]
VOCAB_ARMS = {
    "direct_nomenu": "direct_nomenu", "misaligned_invariant": "misaligned_invariant_direct",
    "names_only": "names_only_direct", "full_operational_menu": "same_menu_direct",
    "full_operational_cot": "cot_label_then_match", "invariant_only_direct": "invariant_only_direct",
    "invariant_only_cot": "invariant_only_cot",
}
AMORT_ARMS = {"raw": "amort_raw", "self_tool": "amort_self", "inherited_tool": "amort_inherited"}
SCALE_ARMS = ("scale_default", "scale_trace", "scale_invariant_tool")
COMP_ARMS = ("comp_direct", "comp_generic_cot", "comp_abstract_tool")
ISO_ARMS = ("iso_direct", "iso_generic_cot", "iso_abstract_tool")
VOICE_LABELS = {
    "scene_to_story": "Scene to story", "story_to_scene": "Story to scene",
    "story_to_theorem": "Story to theorem", "story_to_story_xobj": "Story to story",
    "scene_to_story_xobj": "Scene to story", "story_to_theorem_xobj": "Story to theorem",
}
BOOT, SEED = 5000, 42


def exact_mcnemar_p(xs, ys):
    wins = sum(not x and y for x, y in zip(xs, ys, strict=True))
    losses = sum(x and not y for x, y in zip(xs, ys, strict=True))
    return float(binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.


def bootstrap_diff_ci(xs, ys, n_boot=BOOT, seed=SEED, groups=None):
    """Percentile interval for mean paired difference, optionally sampling entire clusters."""
    assert len(xs) == len(ys) > 0
    diff = np.asarray(ys, float) - np.asarray(xs, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(len(diff), size=(n_boot, len(diff)))
        means = diff[idx].mean(axis=1)
    else:
        _, cluster = np.unique(groups, return_inverse=True)
        sums = np.bincount(cluster, weights=diff)
        counts = np.bincount(cluster)
        idx = rng.integers(len(sums), size=(n_boot, len(sums)))
        means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def comparison(xs, ys, groups):
    return dict(n=len(xs), delta=(sum(ys)-sum(xs))/len(xs),
                wins=sum(not x and y for x, y in zip(xs, ys)),
                losses=sum(x and not y for x, y in zip(xs, ys)),
                p=exact_mcnemar_p(xs, ys), ci95=bootstrap_diff_ci(xs, ys),
                n_clusters=len(set(groups)), cluster_ci95=bootstrap_diff_ci(xs, ys, groups=groups))


def tokens(rs):
    p = sum(r["prompt_tokens"] for r in rs)
    c = sum(r["completion_tokens"] for r in rs)
    return dict(n=len(rs), prompt_tokens=p, completion_tokens=c, total_tokens=p+c,
                avg_prompt_tok=p/len(rs), avg_completion_tok=c/len(rs),
                avg_total_tok=(p+c)/len(rs), tok=c/len(rs))


def check_result(recs, rid):
    r = recs.get(rid, {})
    if not succeeded(r):
        raise ValueError(f"Missing or failed response {rid}")
    if any(not isinstance(r.get(k), int) or r[k] < 0 for k in ("completion_tokens", "prompt_tokens")):
        raise ValueError(f"Invalid usage for {rid}")
    return r


def summarize(items, recs, arms, cluster_key):
    if not isinstance(arms, dict):
        arms = {a: a for a in arms}
    groups = [cluster_key(q) for q in items]
    assert len({q.get("id", q.get("qid")) for q in items}) == len(items) > 0
    out, vectors, copies = {}, {}, {}
    for arm, prefix in arms.items():
        rs, errors = [], Counter()
        offered = Counter()
        is_copy = []
        for q in items:
            rid = prefix + "|" + q.get("id", q.get("qid"))
            r = check_result(recs, rid)
            answer = q.get("answer", q.get("answer_letter"))
            assert r["answer"] == answer and (r.get("pred") == answer) == r["correct"], rid
            rs.append(r)
            roles = q.get("option_roles", {})
            offered.update(roles.values())
            if not r["correct"]:
                role = roles.get(r.get("pred"), "other" if r.get("pred") else "unparsed")
                errors[role] += 1
            is_copy.append(roles.get(r.get("pred")) == "target_copy_trap")
        vectors[arm] = [r["correct"] for r in rs]
        copies[arm] = is_copy
        n_err = len(items) - sum(vectors[arm])
        assert sum(errors.values()) == n_err
        stats = out[arm] = dict(**tokens(rs), acc=sum(vectors[arm])/len(rs),
                                n_correct=sum(vectors[arm]), n_errors=n_err,
                                unparsed=errors["unparsed"])
        if offered:
            stats["traps"] = {
                role: dict(count=errors[role], offered=offered[role],
                           share_of_errors=errors[role]/n_err if n_err else "no errors",
                           rate_when_offered=errors[role]/offered[role])
                for role in sorted(offered) if role != "gold"
            }
        if "stopped_step1" in offered:
            stats.update(n_step1_truncation=errors["stopped_step1"],
                         step1_truncation_share=stats["traps"]["stopped_step1"]["share_of_errors"])
    out["comparisons"] = {
        y+"_vs_"+x: comparison(vectors[x], vectors[y], groups) for x, y in combinations(arms, 2)
    }
    if "target_copy_trap" in offered:
        out["target_copy_comparisons"] = {
            y+"_vs_"+x: comparison(copies[x], copies[y], groups) for x, y in combinations(arms, 2)
        }
    return out


def breakdown(qs, key, *args):
    return {str(v): summarize([q for q in qs if q[key] == v], *args)
            for v in sorted({q[key] for q in qs})}


def amortization(data, recs, teacher, teacher_recs):
    queries = data["queries"]
    motifs = [e["motif"] for e in data["encoders"]]
    assert len(set(motifs)) == 25 and len(queries) == 125
    assert len({(q["motif"], q["k_index"]) for q in queries}) == 125
    def encoders(source):
        return [check_result(source, "amort_encode|" + m) for m in motifs]
    own, other = encoders(recs), encoders(teacher_recs)
    for q in queries:
        meta = check_result(recs, "amort_inherited|" + q["id"])["meta"]
        txt = parse_encoder_tool(teacher_recs["amort_encode|" + q["motif"]]["raw"])
        assert meta["teacher_model"] == teacher and meta["tool_sha256"] == hashlib.sha256(txt.encode()).hexdigest()
    args = (recs, AMORT_ARMS, lambda q: q["motif"])
    out = summarize(queries, *args)
    out.update(n_encoders=25, teacher_model=teacher, encoder=tokens(own), teacher_encoder=tokens(other),
               by_modality=breakdown(queries, "modality", *args), by_k=breakdown(queries, "k_index", *args))
    for arm in AMORT_ARMS:
        out[arm]["by_modality"] = {k: v[arm]["acc"] for k, v in out["by_modality"].items()}
    for kind in ("completion", "total"):
        field = kind + "_tokens"
        curves = {}
        for arm, upfront in [("raw", 0), ("self_tool", out["encoder"][field]),
                             ("inherited_tool", out["teacher_encoder"][field]), ("recipient_only", 0)]:
            src = "inherited_tool" if arm == "recipient_only" else arm
            curve = []
            for k in range(1, 6):
                step = out["by_k"][str(k)][src]
                assert step["n"] == 25
                upfront += step[field]
                curve.append(upfront/25)
            curves[arm] = curve
        out[f"cumulative_{kind}_tok_k1_5"] = curves
        crossover = {arm: next((k for k, (r, t) in enumerate(zip(curves["raw"], c), 1) if t <= r), ">5")
                     for arm, c in curves.items() if arm != "raw"}
        out[f"breakeven_{kind}"] = crossover
        out[f"breakeven_k_{kind}_tok"] = crossover["self_tool"]
    return out


def historical():
    result = {}
    for path in sorted((ARR / "wild/results").glob("ca_*.json")):
        slug = path.stem[3:]
        wild = json.loads(path.read_text())["summary"]
        entry = result[slug] = {"wild_id": wild["wild_id"]["acc"],
                                "wild_match_given_id": wild["wild_xv_given_id_correct"]["acc"]}
        d = ARR / "catlab_v2/results" / f"d2_{slug}.json"
        if d.exists():
            entry["d2"] = json.loads(d.read_text())["summary"]
    return result


def analyze_all():
    path = DIR / "cogtools_items.json"
    data = json.loads(path.read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    vocab = data["vocab_deconfound"]
    scaling = data["asymptotic_scaling"]
    comp = data["compositional_stepping_stones"]["items"]
    iso = data["categorical_isomorphism"]["items"]
    assert (len(vocab), len(scaling), len(comp), len(iso)) == (210, 100, 72, 192)
    assert Counter(q["level"] for q in iso) == {SQUARE: 96, XOBJ: 96}
    summary = {key: {} for key in (VOCAB, AMORT, SCALE, COMP, ISO, "coverage")}
    summary["methods"] = dict(
        items_sha256=digest, resamples=BOOT, seed=SEED,
        paired="Second arm minus first in item order, named treatment_vs_reference. Two-sided exact McNemar, unadjusted.",
        ci="Percentile 95% paired item bootstrap. Additional cluster intervals resample source motifs, encoder motifs, family-seed pairs, chains or edge/pair IDs.",
        rates="Accuracy and error shares are fractions. Unparsed answers count as errors. Trap rates use items offering each trap.",
        cost="Means use reported prompt and completion tokens. Curves charge one encoder per motif including the teacher for inherited tools. Recipient-only costs exclude teacher induction. Break-even uses the first observed cost at or below raw.",
        scaling="Least squares slope of log mean completion tokens on log N across five sizes.")
    summary["wild_and_d2_6models"] = historical()
    stores = {m: json.loads((DIR / "results" / f"ct_{m}.json").read_text()) for m, _, _ in MODELS}
    for slug, label, _ in MODELS:
        s = stores[slug]
        teacher = TEACHERS[slug]
        assert s["model"] == slug and s["teacher_model"] == teacher and s["items_sha256"] == digest
        recs = s["records"]
        if len(recs) != 2332 or not all(map(succeeded, recs.values())):
            raise ValueError(f"{slug} has {sum(map(succeeded, recs.values()))} successes, expected 2332")
        ctrl = json.loads((ARR / "controls/results" / f"ca_{slug}.json").read_text())
        assert ctrl["model"] == slug
        repairs = s.get("reference_repairs", {})
        assert all(not succeeded(ctrl["records"].get(k, {})) for k in repairs)
        reused = sum(bool(r.get("reused_from_catlab")) for r in recs.values())
        assert reused == 24
        summary["coverage"][slug] = dict(records=len(recs), api_fail=0, reused_composition=reused,
                                         reference_repairs=len(repairs), teacher_model=teacher,
                                         recorded_failed_attempts=sum(len(h["attempts"]) for h in s["api_failure_history"]),
                                         arms=dict(Counter(k.split("|")[0] for k in recs)))
        one = summarize(vocab, {**ctrl["records"], **repairs, **recs}, VOCAB_ARMS, lambda q: q["source_motif"])
        for a in ("invariant_only_direct", "invariant_only_cot"):
            one[a]["token_savings_pct"] = {
                b: {kind: 100*(1-one[a][kind]/one[b][kind]) for kind in ("completion_tokens", "total_tokens")}
                for b in ("direct_nomenu", "full_operational_menu", "full_operational_cot")}
        two = amortization(data["encoder_amortization"], recs, teacher, stores[teacher]["records"])
        args = recs, SCALE_ARMS, lambda q: f"{q['family']}|{q['seed']}"
        three = summarize(scaling, *args)
        three["by_N"] = breakdown(scaling, "N", *args)
        for arm in SCALE_ARMS:
            curve = {str(n): three["by_N"][str(n)][arm] for n in SIZES}
            assert all(v["n"] == 20 and v["tok"] > 0 for v in curve.values())
            alpha = np.polyfit(np.log(SIZES), np.log([v["tok"] for v in curve.values()]), 1)[0]
            three[arm].update(overall_acc=three[arm]["acc"], overall_tok=three[arm]["tok"],
                              by_N=curve, token_scaling_exponent_alpha=float(alpha))
        args = recs, COMP_ARMS, lambda q: q["chain_id"]
        four = summarize(comp, *args)
        four["by_chain"] = breakdown(comp, "chain_id", *args)
        args = recs, ISO_ARMS, lambda q: q.get("pair_id", q.get("edge_id"))
        five = summarize(iso, *args)
        five["by_level"] = breakdown(iso, "level", *args)
        five["by_voice_pair"] = breakdown(iso, "voice_pair", *args)
        five["by_full_delta_match"] = breakdown(
            [dict(q, equal_delta=q["delta_a"] == q["delta_b"]) for q in iso if q["level"] == XOBJ],
            "equal_delta", *args)
        for key, stats in zip((VOCAB, AMORT, SCALE, COMP, ISO), (one, two, three, four, five)):
            summary[key][slug] = dict(label=label, **stats)
    return summary


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5,
    "axes.titleweight": "semibold", "axes.titlepad": 9, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbc4ce", "axes.labelcolor": "#26364a",
    "text.color": "#172a40", "xtick.color": "#425469", "ytick.color": "#425469",
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.axisbelow": True,
    "grid.linewidth": .65, "grid.color": "#e4e9ee", "pdf.fonttype": 42,
})
MARKERS = ("o", "s", "^")
ARM_COLORS = ("#52657a", "#b96822", "#007b70")
STYLES = ("--", ":", "-")
VOCAB_NAMES = {
    "misaligned_invariant": "Misaligned invariants", "direct_nomenu": "No menu",
    "names_only": "Names only", "invariant_only_direct": "Pure invariants",
    "invariant_only_cot": "Pure invariants + reasoning",
    "full_operational_menu": "Operational menu", "full_operational_cot": "Operational menu + reasoning",
}
ARM_NAMES = ("Direct", "Generic CoT", "Abstract tool")
COST_NAMES = ("Raw examples", "Self-induced tool", "Inherited tool")
SCALE_NAMES = ("Default", "Concrete trace", "Invariant tool")


def save_fig(fig, name):
    stem = FIG_DIR / ("fig_cogtool_" + name)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.08)
    fig.savefig(stem.with_suffix(".png"), dpi=360, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def model_legend(fig):
    marks = [Line2D([], [], linestyle="none", marker=mk, color=c, label=name)
             for (_, name, c), mk in zip(MODELS, MARKERS)]
    fig.legend(handles=marks, loc="lower center", ncol=3, frameon=False, handletextpad=.3)


def arm_legend(fig, names):
    marks = [Line2D([], [], marker=mk, markersize=5, linestyle=ls, color=c, label=name)
             for name, mk, ls, c in zip(names, MARKERS, STYLES, ARM_COLORS)]
    fig.legend(handles=marks, loc="lower center", ncol=3, frameon=False)


def dot_panel(ax, labels, values, title, unit, accuracy=False):
    ys = np.arange(len(labels))
    for j, ((_, _, color), marker) in enumerate(zip(MODELS, MARKERS)):
        ax.scatter(values[j], ys + .21*(j-1), marker=marker, s=29, color=color, zorder=3,
                   edgecolor="white", linewidth=.45)
    ax.set_yticks(ys, labels)
    ax.set_ylim(len(ys)-.48, -.52)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left")
    ax.set_xlabel(unit)
    ax.grid(axis="x")
    if accuracy:
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.axvline(25, ls=":", color="#8592a1", linewidth=1)
    for y in ys[1::2]:
        ax.axhspan(y-.48, y+.48, color="#f5f7fa", zorder=-2)


def plot_all_figures(s):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.85), sharey=True)
    fig.subplots_adjust(left=.26, right=.98, bottom=.24, top=.89, wspace=.18)
    acc = [[100*s[VOCAB][m][a]["acc"] for a in VOCAB_NAMES] for m, _, _ in MODELS]
    tok = [[s[VOCAB][m][a]["tok"] for a in VOCAB_NAMES] for m, _, _ in MODELS]
    dot_panel(axes[0], list(VOCAB_NAMES.values()), acc, "Pure abstract invariants", "Accuracy (%)", True)
    dot_panel(axes[1], list(VOCAB_NAMES.values()), tok, "Completion cost", "Mean completion tokens (log scale)")
    axes[1].set_xscale("log")
    axes[1].xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axes[1].xaxis.set_major_formatter(ScalarFormatter())
    model_legend(fig)
    save_fig(fig, "invariants")

    fig, axes = plt.subplots(2, 3, figsize=(8.85, 4.65), sharey="row", height_ratios=[1.6, 1])
    fig.subplots_adjust(left=.095, right=.98, top=.91, bottom=.16, wspace=.14, hspace=.43)
    for j, (m, label, color) in enumerate(MODELS):
        stats = s[AMORT][m]
        ax, bars = axes[:, j]
        ax.set_title(label, color=color)
        for i, arm in enumerate(AMORT_ARMS):
            ax.plot(range(1, 6), np.array(stats["cumulative_total_tok_k1_5"][arm])/1000,
                    marker=MARKERS[i], ms=4.5, lw=1.7, ls=STYLES[i], color=ARM_COLORS[i])
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Queries per motif ($K$)")
        ax.grid(axis="y")
        b = bars.bar(range(3), [100*stats[a]["acc"] for a in AMORT_ARMS], color=ARM_COLORS, width=.63)
        bars.bar_label(b, fmt="%.1f", padding=2, fontsize=8)
        bars.set_xticks(range(3), ["Raw", "Self", "Inherited"])
        bars.set_ylim(0, 116)
        bars.set_yticks([0, 50, 100])
        bars.grid(axis="y")
    # Let all three panels contribute to the shared upper limit before fixing the baseline.
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Cumulative tokens\n(thousands per motif)")
    axes[1, 0].set_ylabel("Accuracy (%)")
    arm_legend(fig, COST_NAMES)
    save_fig(fig, "amortization")

    fig, axes = plt.subplots(2, 3, figsize=(8.85, 4.75), sharex=True, sharey="row")
    fig.subplots_adjust(top=.91, bottom=.22, left=.105, right=.98, wspace=.13, hspace=.16)
    for j, (m, label, color) in enumerate(MODELS):
        axes[0, j].set_title(label, color=color)
        for i, arm in enumerate(SCALE_ARMS):
            curve = s[SCALE][m][arm]["by_N"]
            for row, key, factor in [(0, "acc", 100), (1, "tok", 1)]:
                ax = axes[row, j]
                ax.plot(SIZES, [factor*curve[str(n)][key] for n in SIZES],
                        color=ARM_COLORS[i], ls=STYLES[i], marker=MARKERS[i], ms=4.8, lw=1.65,
                        markerfacecolor="white" if i != 2 else ARM_COLORS[i])
                ax.grid(axis="y")
        axes[0, j].set_ylim(-4, 105)
        axes[1, j].set_yscale("log")
        axes[1, j].set_xscale("log", base=2)
        axes[1, j].set_xticks(SIZES, [str(n) for n in SIZES])
        axes[1, j].set_xlabel("Problem size ($N$)")
    axes[0, 0].set_ylabel("Exact accuracy (%)")
    axes[1, 0].set_ylabel("Completion tokens\n(log scale)")
    axes[1, 0].yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axes[1, 0].yaxis.set_major_formatter(ScalarFormatter())
    arm_legend(fig, SCALE_NAMES)
    save_fig(fig, "scaling")

    fig, axes = plt.subplots(1, 3, figsize=(9.45, 3.75), gridspec_kw={"width_ratios": [1.75, 1, 1]})
    fig.subplots_adjust(top=.88, bottom=.255, left=.075, right=.985, wspace=.39)
    for ax, title, ylabel in zip(axes, ("Analogy transfer", "Target copying", "Two-step composition"),
                                 ("Accuracy (%)", "Cross-object errors (%)", "Accuracy (%)")):
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 25, 50, 75, 100])
    for i, arm in enumerate(ISO_ARMS):
        offset = (i-1)*.245
        ix = np.array([0, 1, 2, 3.45, 4.45, 5.45])
        vals = [100*s[ISO][m]["by_level"][level][arm]["acc"] for level in (SQUARE, XOBJ) for m, _, _ in MODELS]
        copies = [100*s[ISO][m]["by_level"][XOBJ][arm]["traps"]["target_copy_trap"]["share_of_errors"]
                  for m, _, _ in MODELS]
        comps = [100*s[COMP][m][COMP_ARMS[i]]["acc"] for m, _, _ in MODELS]
        for ax, x, y in zip(axes, (ix, np.arange(3), np.arange(3)), (vals, copies, comps)):
            ax.bar(x + offset, y, color=ARM_COLORS[i], width=.225)
    short = ["Luna", "Hydrogen", "Haiku"]
    axes[0].set_xticks(ix, short*2, fontsize=7.3)
    axes[0].axvline(2.725, color="#c2ccd6", lw=.8)
    for x, name in [(.24, "Cross-voice"), (.76, "Cross-object")]:
        axes[0].text(x, -.17, name, transform=axes[0].transAxes, ha="center", fontsize=8.7)
    for ax in axes[1:]:
        ax.set_xticks(range(3), short, fontsize=7.3)
    patches = [Patch(facecolor=c, label=name)
               for name, c in zip(("Direct", "Generic CoT", "Abstract morphism tool"), ARM_COLORS)]
    fig.legend(handles=patches, loc="lower center", ncol=3, frameon=False)
    save_fig(fig, "isomorphism_and_composition")


def pct(rate):
    return f"{rate*100:.1f}" if isinstance(rate, (int, float)) else rate


def booktabs(name, headers, rows, left=2):
    cols = "l"*left + "r"*(len(headers)-left)
    lines = [r"\begin{tabular}{@{}" + cols + "@{}}", r"\toprule"]
    for row in [headers, None, *rows]:
        if row is None:
            lines.append(r"\midrule")
            continue
        assert len(row) == len(headers) and all(str(cell).strip() for cell in row)
        lines.append(" & ".join(map(str, row)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / f"cogtool_{name}.tex").write_text("\n".join(lines)+"\n")


def tables(s):
    def grouped(make):
        rows = []
        for m, label, _ in MODELS:
            if rows:
                rows.append(None)
            rows.extend(make(m, label))
        return rows

    def accuracy(key, arms, labels, extra=lambda r: []):
        def rows(m, label):
            for a, name in zip(arms, labels, strict=True):
                v = s[key][m][a]
                yield [label, name, v["n"], pct(v["acc"]), f"{v['avg_prompt_tok']:.0f}",
                       f"{v['tok']:.1f}", *extra(v)]
        return grouped(rows)

    common = ["Model", "Condition", "$n$", r"Acc. (\%)", "Input tokens", "Output tokens"]
    booktabs("invariants", common, accuracy(VOCAB, VOCAB_NAMES, VOCAB_NAMES.values()))
    booktabs("amortization", common, accuracy(AMORT, AMORT_ARMS, COST_NAMES))
    names = {m: label for m, label, _ in MODELS}
    def costs(m, label):
        block = s[AMORT][m]
        for arm, name in zip(AMORT_ARMS, COST_NAMES):
            encoder = {"raw": "None", "self_tool": label, "inherited_tool": names[block["teacher_model"]]}[arm]
            cost = block["cumulative_total_tok_k1_5"][arm]
            k = "Reference" if arm == "raw" else "$" + str(block["breakeven_total"][arm]) + "$"
            yield [label, encoder, *[f"{v:.0f}" for v in cost], k]
    booktabs("cumulative_tokens", ["Recipient", "Encoder", *[f"$K={k}$" for k in range(1, 6)], "$K^*$"], grouped(costs))
    booktabs("scaling", common+[r"$\alpha$"], accuracy(
        SCALE, SCALE_ARMS, SCALE_NAMES, lambda v: [f"{v['token_scaling_exponent_alpha']:.3f}"]))
    booktabs("composition", common+[r"Step 1 share (\%)"], accuracy(
        COMP, COMP_ARMS, ARM_NAMES, lambda v: [pct(v["step1_truncation_share"])]))
    booktabs("isomorphism", common, accuracy(ISO, ISO_ARMS, ARM_NAMES))
    def breakdown_rows(m, label):
        stats = s[ISO][m]
        for level, title in [(SQUARE, "Cross-voice"), (XOBJ, "Cross-object")]:
            for voice, name in VOICE_LABELS.items():
                if (level == XOBJ) == voice.endswith("_xobj"):
                    st = stats["by_voice_pair"][voice]
                    yield [label, title, name, st[ISO_ARMS[0]]["n"], *[pct(st[a]["acc"]) for a in ISO_ARMS]]
    booktabs("voice_pairs", ["Model", "Level", "Transfer", "$n$", "Direct", "Generic CoT", "Abstract tool"],
             grouped(breakdown_rows), left=3)
    def traps(m, label):
        for a, name in zip(ISO_ARMS, ARM_NAMES):
            st = s[ISO][m]["by_level"][XOBJ][a]
            yield [label, name, st["n_errors"], *[pct(st["traps"][role]["share_of_errors"]) for role in
                   ("target_copy_trap", "source_copy_trap", "identity_trap", "wrong_operator")], st["unparsed"]]
    booktabs("cross_object_errors", ["Model", "Condition", "Errors", r"Target (\%)", r"Source (\%)",
                                    r"Identity (\%)", r"Wrong edit (\%)", "Invalid"], grouped(traps))
    def tests(m, label):
        for task, block, contrast in [
            ("Pure invariants", s[VOCAB][m], "invariant_only_direct_vs_direct_nomenu"),
            ("Self-induced tool", s[AMORT][m], "self_tool_vs_raw"),
            ("Inherited tool", s[AMORT][m], "inherited_tool_vs_raw"),
            ("Scale invariance", s[SCALE][m], "scale_invariant_tool_vs_scale_default"),
            ("Composition", s[COMP][m], "comp_abstract_tool_vs_comp_direct"),
            ("Composition", s[COMP][m], "comp_abstract_tool_vs_comp_generic_cot"),
            ("Isomorphism", s[ISO][m], "iso_abstract_tool_vs_iso_direct"),
            ("Isomorphism", s[ISO][m], "iso_abstract_tool_vs_iso_generic_cot"),
        ]:
            st = block["comparisons"][contrast]
            ref = contrast.split("_vs_")[1]
            ref = {"direct_nomenu": "No menu", "raw": "Raw", "scale_default": "Default"}.get(
                ref, "Generic CoT" if ref.endswith("cot") else "Direct")
            lo, hi = st["ci95"]
            p = st["p"]
            yield [label, task, ref, f"${100*st['delta']:+.1f}$", f"$[{100*lo:.1f}, {100*hi:.1f}]$",
                   "$<0.001$" if p < .001 else f"${p:.3f}$"]
    booktabs("paired_accuracy", ["Model", "Tool", "Reference", r"$\Delta$ (pp)", r"95\% CI (pp)", "$p$"],
             grouped(tests), left=3)


def main():
    for directory in (OUT_DIR, FIG_DIR, TAB_DIR):
        directory.mkdir(exist_ok=True)
    s = analyze_all()
    contents = json.dumps(s, indent=2, allow_nan=False)
    (OUT_DIR / "cogtools_summary.json").write_text(contents+"\n")
    plot_all_figures(s)
    tables(s)
    for m, name, _ in MODELS:
        print(name, s["coverage"][m]["records"], "api_fail=0")
        for key, arms in [(VOCAB, VOCAB_ARMS), (AMORT, AMORT_ARMS), (SCALE, SCALE_ARMS),
                          (COMP, COMP_ARMS), (ISO, ISO_ARMS)]:
            print("  ", "  ".join(f"{a}={pct(s[key][m][a]['acc'])}%" for a in arms))


if __name__ == "__main__":
    main()
