"""Rescore completed experiments, print all estimates and export paper assets."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from build_functor_iso_and_loop import BOUNDARIES, PAIRS, test_forms
from run_functor_iso_and_loop import (
    ARR,
    HERE,
    ITEMS,
    MODELS,
    ROOT,
    atomic,
    complete,
    dynamic_jobs,
    fi_path,
    heldout_jobs,
    read,
    score,
    static_jobs,
)
from run_primary_big3 import (
    TASKS,
    history_path,
    inputs,
    primary_path,
    reference,
    summary,
)

sys.path.insert(0, str(ROOT))
import figstyle

FIG = ARR / "figures"
TABLE = HERE / "tables"
NAMES = ["GPT-6 Luna", "Gemini 4 Hydrogen", "Claude Haiku 5.5"]
EXACT = ["exact_iso_direct", "exact_iso_cot", "exact_iso_functor_tool"]
SQUARE = ["xvoice_sq_direct", "xvoice_sq_abstract_tool"]
IMAGINE = ["recomb_raw_exemplars", "recomb_abstract_tools"]
LOOP = ["loop_eval_z0", "loop_eval_z1"]
DOMAINS = ["lo_shu", "catalan", "fano", "cyclic_group"]
VOICES = ["heldout_story", "heldout_theorem", "heldout_scene_montage", "heldout_wild_artifact"]
DIRECTIONS = ["theorem_to_story", "scene_to_theorem"]


def primary(model, items):
    result = read(primary_path(model))
    rows = result["records"]
    assert result["model"] == model and len(rows) == len(items) == 1156
    assert result["summary"] == summary(rows)
    assert list(items) == [r["id"] for r in rows]
    for row in rows:
        q = items[row["id"]]
        assert complete(row) and row["correct"] == (row["pred"] == q["answer"])
        assert all(row[k] == q[k] for k in ("task", "split", "answer"))
    tasks = {}
    for t in TASKS:
        subset = [r for r in rows if r["task"] == t]
        count = sum(r["correct"] for r in subset)
        acc = count / len(subset)
        chance = 1 / 4 if t in reference.CHOICE_TASKS or t == "scene2motif_family4" else 1 / 25
        tasks[t] = dict(
            n=len(subset),
            correct=count,
            accuracy=acc,
            chance=chance,
            kappa=(acc - chance) / (1 - chance),
            unparsed=sum(r["pred"] is None for r in subset),
        )
    log = history_path(model)
    history = read(log) if log.exists() else {}
    settings = history.get("recovery_settings", {}).values()
    # Older runs used short strings. Group structured overrides by exact configuration.
    counts = Counter(
        s if isinstance(s, str) else json.dumps(s, sort_keys=True) for s in settings
    )
    return dict(
        tasks=tasks,
        vision_average=mean(v["accuracy"] for v in tasks.values()),
        macro_kappa=mean(v["kappa"] for v in tasks.values()),
        n=len(rows),
        api_fail=0,
        recovery_settings=dict(counts),
        failed_attempts=len(history.get("api_failure_history", [])),
    )


def validated(model, data):
    out = read(fi_path(model))
    assert (
        out["model"] == model and out["items_sha256"] == hashlib.sha256(ITEMS.read_bytes()).hexdigest()
    )
    records = out["records"]
    assert len(records) == out["completed"] == 552 and out["api_fail"] == 0
    jobs = [*static_jobs(data), *dynamic_jobs(data, records), *heldout_jobs(data, records)]
    assert {a + "|" + q["id"] for a, q, _ in jobs} == set(records)
    rows = []
    for a, q, prompt in jobs:
        r = records[a + "|" + q["id"]]
        assert complete(r) and r["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
        recomputed = score(a, q, r["raw"])
        assert all(r[k] == v for k, v in recomputed.items())
        rows.append(
            dict(**q, arm=a, model=model, **{k: v for k, v in recomputed.items() if k != "answer"})
        )
    assert sum(len(r["failed_attempts"]) for r in records.values()) == len(out["api_failure_history"])
    quality = dict(
        completed=len(records),
        api_fail=0,
        failed_attempts=len(out["api_failure_history"]),
        native_messages=sum(bool(r.get("native")) for r in records.values()),
        disabled_thinking=sum(r.get("thinking") == {"type": "disabled"} for r in records.values()),
        reduced_reasoning=sum(r.get("reasoning_effort") == "low" for r in records.values()),
        served_models=dict(Counter(r["served_model"] for r in records.values())),
    )
    for arm in ["loop_encode_z0", "loop_reconstruct_z1"]:
        tools = [r for r in rows if r["arm"] == arm]
        quality[arm] = dict(
            n=len(tools),
            mean_words=mean(r["words"] for r in tools),
            above_50_words=sum(r["words"] > 50 for r in tools),
            parse_fallback=sum(not r["json_tool"] for r in tools),
        )
    return rows, quality


def rate(rows, field):
    n = len(rows)
    k = sum(r[field] for r in rows)
    return dict(n=n, count=k, rate=k / n)


def compare(rows, arms):
    """Pair by model and item. Changes are descriptive and use unrounded proportions."""
    out = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        stats = rate(sub, "correct")
        if arm in LOOP:
            stats["foil"] = rate(sub, "foil_confusion")
        if arm in IMAGINE:
            stats.update(first=rate(sub, "z1"), second=rate(sub, "z2"))
        else:
            stats["unparsed"] = sum(r["pred"] is None for r in sub)
        out[arm] = stats
    contrasts = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1 :]:

            def index(arm):
                return {(r["model"], r["id"]): r for r in rows if r["arm"] == arm}

            x, y = index(a), index(b)
            assert x.keys() == y.keys() and len(x) == out[a]["n"]
            gains = sum(y[k]["correct"] and not x[k]["correct"] for k in x)
            losses = sum(x[k]["correct"] and not y[k]["correct"] for k in x)
            diff = dict(n=len(x), gained=gains, lost=losses, delta_pp=100 * (gains - losses) / len(x))
            if a in LOOP:
                diff["foil_delta_pp"] = (
                    100 * sum(y[k]["foil_confusion"] - x[k]["foil_confusion"] for k in x) / len(x)
                )
            contrasts[b + "_minus_" + a] = diff
    out["paired"] = contrasts
    return out


def report(rows):
    def grouped(arms, **groups):
        a = [r for r in rows if r["arm"] in arms]
        return {
            "all": compare(a, arms),
            **{
                field: {str(k): compare([r for r in a if r[field] == k], arms) for k in values}
                for field, values in groups.items()
            },
        }

    return dict(
        exact=grouped(EXACT, domain=DOMAINS, steps=[1, 2]),
        square=grouped(SQUARE, voice_pair=DIRECTIONS),
        imagination=grouped(IMAGINE, pair_id=PAIRS),
        loop=grouped(LOOP, voice=VOICES, target=[m for m, _ in BOUNDARIES]),
    )


def summarize():
    test_forms()
    data = read(ITEMS)
    _, items = inputs()
    full = []
    models = {}
    for m in MODELS:
        rows, quality = validated(m, data)
        full.extend(rows)
        models[m] = dict(**report(rows), quality=quality, primary=primary(m, items))
    return dict(
        models=models,
        pooled=report(full),
        protocol=dict(
            items_sha256=hashlib.sha256(ITEMS.read_bytes()).hexdigest(),
            primary="Unweighted mean of eight task accuracies before rounding",
            chance="Uniform choice among 25 identification or 4 matching and family options",
            imagination="Exact structural form only. Narrative quality and relevance are ungraded.",
            loop="Foil selections divided by all queries. Both tools use the same candidate order.",
            pooled="Descriptive counts over model and item pairs, with no independence assumption.",
        ),
    )


def rates(group, arms, key=None):
    return [100 * (group[arm][key] if key else group[arm])["rate"] for arm in arms]


def table(path, header, body):
    lines = [
        r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for name, vals in body:
        assert len(vals) + 1 == len(header)
        if name == "Pooled":
            lines.append(r"\midrule")
        lines.append(" & ".join([name] + [f"{v:.1f}" for v in vals]) + r" \\")
    path.write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))


def tables(s):
    TABLE.mkdir(exist_ok=True)
    a, b = [], []
    for name, d in zip([*NAMES, "Pooled"], [*s["models"].values(), s["pooled"]], strict=True):
        a.append(
            (
                name,
                rates(d["exact"]["all"], EXACT)
                + sum([rates(d["square"]["voice_pair"][v], SQUARE) for v in DIRECTIONS], []),
            )
        )
        b.append(
            (
                name,
                rates(d["imagination"]["all"], IMAGINE)
                + rates(d["loop"]["all"], LOOP)
                + rates(d["loop"]["all"], LOOP, "foil"),
            )
        )
    table(
        TABLE / "tab_functor_iso.tex",
        [
            "Model",
            "Direct",
            "CoT",
            r"$\Phi$",
            r"Th$\to$St",
            r"Th$\to$St tool",
            r"Sc$\to$Th",
            r"Sc$\to$Th tool",
        ],
        a,
    )
    table(
        TABLE / "tab_imagination_loop.tex",
        ["Model", "Examples", "Rules", r"Acc. $z_0$", r"Acc. $z_1$", r"Foil $z_0$", r"Foil $z_1$"],
        b,
    )


def export(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / (name + "." + ext), dpi=360, pad_inches=0.06)
    plt.close(fig)


def fig_exact(s):
    figstyle.use()
    fig, axes = plt.subplots(
        1, 2, figsize=(7.25, 2.6), gridspec_kw={"width_ratios": [3, 4], "wspace": 0.11}
    )
    cmap = LinearSegmentedColormap.from_list("accuracy", ["#f6f7f4", "#cfe6e4", "#659eaa", "#174467"])
    keys = [
        "All four domains",
        "Lo Shu grid",
        "Binary trees",
        "Fano plane",
        "Cyclic group",
        "One step",
        "Two steps",
    ]
    pool = s["pooled"]["exact"]
    left = [
        rates(group, EXACT) for group in [pool["all"], *pool["domain"].values(), *pool["steps"].values()]
    ]
    # Columns in both panels are experimental conditions. Separate panels use the same scale.
    for ax, values, rows, cols, title in [
        (axes[0], left, keys, ["Direct", "CoT", r"$\Phi$ tool"], "Exact transport"),
        (
            axes[1],
            [
                sum([rates(d["square"]["voice_pair"][v], SQUARE) for v in DIRECTIONS], [])
                for d in [*s["models"].values(), s["pooled"]]
            ],
            [*NAMES, "Pooled"],
            ["Direct", "Tool", "Direct", "Tool"],
            "Cross-voice transfer",
        ),
    ]:
        ax.grid(False)
        ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(rows)), rows)
        if ax is axes[1]:
            ax.yaxis.tick_right()
            for x, t in [(0.5, "Theorem → story"), (2.5, "Scene → theorem")]:
                ax.text(x, -0.56, t, ha="center", va="bottom", fontsize=8)
            ax.axvline(1.5, color="white", lw=3)
        else:
            for y in [0.5, 4.5]:
                ax.axhline(y, color="white", lw=2.5)
        ax.set_title(title + " (%)", pad=19, weight="bold")
        ax.tick_params(length=0, pad=4)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{v:.1f}",
                    color="white" if v >= 70 else "#102d41",
                    va="center",
                    ha="center",
                    weight="bold" if v == max(row) and ax is axes[0] else "normal",
                )
    export(fig, "fig_exact_isomorphism")


def fig_loop(s):
    figstyle.use()
    fig, axes = plt.subplots(
        1, 3, figsize=(8.2, 2.55), gridspec_kw={"width_ratios": [1.32, 1, 1], "wspace": 0.65}
    )
    pool = s["pooled"]
    labels = [
        "Mirror + initials",
        "Cycle + voices",
        "Defect + initials",
        "Twist + voices",
        "Repeat + initials",
        "Depth + mirror",
    ]
    voices = ["Story", "Theorem", "Scene", "Artifact"]
    teal, orange = "#156871", "#bd5127"
    for ax, rows, tags, title, legend in [
        (
            axes[0],
            [rates(g, IMAGINE) for g in pool["imagination"]["pair_id"].values()],
            labels,
            "Both constraints met (%)",
            ["Examples", "Rules"],
        ),
        (
            axes[1],
            [rates(g, LOOP) for g in pool["loop"]["voice"].values()],
            voices,
            "Correct choice (%)",
            ["Initial", "Revised"],
        ),
        (
            axes[2],
            [rates(g, LOOP, "foil") for g in pool["loop"]["voice"].values()],
            voices,
            "Foil choice (%)",
            ["Initial", "Revised"],
        ),
    ]:
        ax.grid(False)
        ax.grid(axis="x", color="#d8dede")
        ax.set_xlim(-3, 103)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks(range(len(tags)), tags)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, weight="bold", pad=9)
        for y, (a, b) in enumerate(rows):
            ax.plot([a, b], [y, y], lw=1.8, color="#96a9b1")
            ax.scatter(a, y, s=34, marker="o", facecolor="white", edgecolor=teal, lw=1.4, zorder=3)
            ax.scatter(b, y, s=22, marker="D", facecolor=orange, edgecolor="white", lw=0.35, zorder=4)
        handles = [
            Line2D([], [], marker="o", mfc="white", mec=teal, ls="none", mew=1.3),
            Line2D([], [], marker="D", color=orange, ls="none"),
        ]
        ax.legend(handles, legend, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    export(fig, "fig_imagination_and_loop")


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    s = summarize()
    atomic(HERE / "outputs/functor_iso_summary.json", s)
    tables(s)
    fig_exact(s)
    fig_loop(s)
    print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
