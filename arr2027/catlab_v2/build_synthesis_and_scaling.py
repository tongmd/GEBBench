#!/usr/bin/env python3
"""Track 4 (A5: Executable Structural Synthesis z -> X,Y,Z) &
Track 5 (D1: Abstraction as Cognitive Tool — Nuisance Scaling vs Token Cost).

Every single synthesis item is graded 100% mechanically in Python (ZERO LLM judge!).
Includes held-out compositional synthesis (combining two structures simultaneously:
e.g., palindrome + strict speaker alternation, cycle + orientation flip).

Outputs:
  arr2027/catlab_v2/synthesis_items.json       (72 items: 48 single/surgery + 24 compositional)
  arr2027/catlab_v2/nuisance_scaling_items.json (96 items: 4 scales x 4 motifs x 6 seeds)
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
ROOT.mkdir(parents=True, exist_ok=True)

THEMES = [
    ("harbor", "lantern", "Mara", "Ben"),
    ("orchard", "apple", "Lina", "Owen"),
    ("station", "whistle", "Nora", "Eli"),
    ("library", "notebook", "Clara", "Milo"),
    ("bakery", "loaf", "Vera", "Hugo"),
    ("meadow", "kite", "Hana", "Toby"),
    ("bridge", "pebble", "Rina", "Caleb"),
    ("courtyard", "violin", "Dara", "Nils"),
    ("lighthouse", "compass", "Sera", "Bram"),
    ("windmill", "spindle", "Tilda", "Gabe"),
    ("ferry", "rope", "Maren", "Ivo"),
    ("tower", "feather", "Klara", "Arlo"),
]


def build_synthesis() -> List[Dict]:
    items = []
    # 1. Exact Acrostic Self-Reference Synthesis (12 seeds)
    words = ["LAMP", "RING", "LOOP", "GATE", "BELL", "SHIP", "TREE", "STAR", "PATH", "MOON", "BOOK", "WIND"]
    for s in range(12):
        w = words[s]
        place, obj, c1, c2 = THEMES[s]
        items.append({
            "id": f"syn_acrostic|s{s}",
            "task": "synthesis_single",
            "motif": "self_reference",
            "verifier": "acrostic_exact",
            "params": {"target_word": w},
            "prompt": (
                f'Write a {len(w)}-line micro-story set at a {place} with a {obj} (characters {c1}, {c2}) '
                f'that realizes self-reference via an exact acrostic fixed point: the FIRST letter of each '
                f'line, read from line 1 to line {len(w)}, must spell "{w}" (case-insensitive).\n'
                f'Output JSON only: {{"lines": ["line 1...", ...]}} with exactly {len(w)} non-empty lines.'
            ),
        })

    # 2. Structural Surgery: Symmetry -> Symmetry Breaking (12 seeds: break EXACTLY 1 mirror pair!)
    for s in range(12):
        place, obj, c1, c2 = THEMES[s]
        base_lines = [
            f"{c1} set a {obj} beside the {place} gate.",
            f"{c2} rang the small bell twice at noon.",
            f"Warm rain drifted softly over the roof.",
            f"{c2} rang the small bell twice at noon.",
            f"{c1} set a {obj} beside the {place} gate.",
        ]
        items.append({
            "id": f"syn_symbreak|s{s}",
            "task": "synthesis_surgery",
            "motif": "symmetry_breaking",
            "verifier": "exact_one_mirror_break",
            "params": {"n_lines": 5},
            "prompt": (
                "Apply the structural transformation g (symmetry -> symmetry_breaking) to the 5-line "
                "palindromic story below: edit the lines so that EXACTLY ONE mirror pair (either line 1 vs line 5, "
                "or line 2 vs line 4) is broken (differs in text), while the other mirror pair stays verbatim identical.\n\n"
                "BEFORE story:\n" + "\n".join(f"{i+1}. {l}" for i, l in enumerate(base_lines)) + "\n\n"
                'Output JSON only: {"lines": ["...", "...", "...", "...", "..."]} (5 lines, without leading numbers).'
            ),
        })

    # 3. Structural Surgery: Cycle -> Möbius Twist (12 seeds: 2 laps flipping LEFT<->RIGHT, 7th restores 1st)
    for s in range(12):
        place, obj, c1, c2 = THEMES[s]
        items.append({
            "id": f"syn_mobius|s{s}",
            "task": "synthesis_surgery",
            "motif": "mobius",
            "verifier": "mobius_orientation_flip",
            "params": {"lap_len": 3},
            "prompt": (
                f"Construct a 7-line micro-story set at a {place} ({c1}, {c2}, {obj}) that realizes a Möbius half-twist:\n"
                "- Lines 1, 2, 3 form Lap 1, each containing an orientation word (either LEFT or RIGHT, uppercase).\n"
                "- Lines 4, 5, 6 form Lap 2: each line k+3 must be IDENTICAL to line k EXCEPT every 'LEFT' is replaced by 'RIGHT' and every 'RIGHT' is replaced by 'LEFT'.\n"
                "- Line 7 must be VERBATIM IDENTICAL to Line 1 (two laps restore initial orientation).\n"
                'Output JSON only: {"lines": ["line1", ..., "line7"]} (exactly 7 lines).'
            ),
        })

    # 4. Structural Synthesis: Aperiodic Fibonacci Word Tiling (12 seeds, exact length 13, period-free)
    for s in range(12):
        n_len = [13, 14, 15, 20, 21, 22, 13, 14, 15, 20, 21, 22][s]
        tA, tB = [("L", "S"), ("A", "B"), ("X", "Y"), ("P", "Q")][s % 4]
        items.append({
            "id": f"syn_aperiodic|s{s}",
            "task": "synthesis_single",
            "motif": "aperiodic_tiling",
            "verifier": "aperiodic_prefix",
            "params": {"length": n_len, "a": tA, "b": tB},
            "prompt": (
                f"Generate a string of length EXACTLY {n_len} over the two-letter alphabet {{{tA}, {tB}}} "
                f"that is a valid prefix of the aperiodic Fibonacci substitution ({tA} -> {tA}{tB}, {tB} -> {tA}, starting from {tA}) "
                f"and admits NO global translation period p (1 <= p <= {n_len // 2}).\n"
                'Output JSON only: {"sequence": "..."}'
            ),
        })

    # 5. HELD-OUT COMPOSITIONAL SYNTHESIS (Operad-style dual structure! 24 items)
    # 5a. Palindrome + Strict Speaker Alternation (12 seeds)
    for s in range(12):
        place, obj, c1, c2 = THEMES[s]
        items.append({
            "id": f"syn_comp_pal_alt|s{s}",
            "task": "synthesis_compositional",
            "motif": "symmetry+alternation",
            "verifier": "palindrome_and_alternation",
            "params": {"n_lines": 5, "s1": c1, "s2": c2},
            "prompt": (
                f"Compositional synthesis (combine TWO structures simultaneously): write a 5-line dialogue at a {place} "
                f"between {c1} and {c2} (mentioning a {obj}) that satisfies BOTH:\n"
                f"  1. Strict alternation: lines 1, 3, 5 start with '{c1}:' and lines 2, 4 start with '{c2}:'.\n"
                f"  2. Exact line palindrome: line 5 is verbatim identical to line 1, and line 4 is verbatim identical to line 2 (while line 1 != line 3).\n"
                'Output JSON only: {"lines": ["...", "...", "...", "...", "..."]}'
            ),
        })

    # 5b. Causal Cycle + Acrostic Self-Reference (12 seeds)
    cwords = ["RING", "LOOP", "ARCH", "WAVE", "STEP", "ECHO", "TURN", "SPIN", "DIAL", "KNOT", "BAND", "FLOW"]
    for s in range(12):
        w = cwords[s]
        place, obj, c1, c2 = THEMES[s]
        items.append({
            "id": f"syn_comp_cyc_acr|s{s}",
            "task": "synthesis_compositional",
            "motif": "cycle+self_reference",
            "verifier": "cycle_and_acrostic",
            "params": {"target_word": w},
            "prompt": (
                f'Compositional synthesis (combine TWO structures simultaneously): write a 4-item closed causal chain '
                f'at a {place} as 4 strings ["X -> Y", ...] satisfying BOTH:\n'
                f'  1. Closed cycle: each string has the form "A -> B", the right side of item i equals the left side of item (i+1) mod 4 verbatim (all 4 nodes distinct).\n'
                f'  2. Acrostic fixed point: the FIRST letter of items 1..4 spells "{w}" in order.\n'
                'Output JSON only: {"lines": ["R... -> ...", "I... -> ...", ...]} (exactly 4 items).'
            ),
        })

    return items


def verify_synthesis_output(item: Dict, obj: Dict[str, Any]) -> Dict[str, Any]:
    """100% deterministic Python verifier for A5 synthesis outputs."""
    v = item["verifier"]
    p = item["params"]
    if not isinstance(obj, dict):
        return {"passed": False, "reason": "not_json_dict"}

    if v == "acrostic_exact":
        lines = obj.get("lines")
        if not isinstance(lines, list) or len(lines) != len(p["target_word"]):
            return {"passed": False, "reason": "wrong_line_count"}
        initials = "".join(re.sub(r"^[^A-Za-z]+", "", str(l))[:1].upper() for l in lines)
        ok = initials == p["target_word"].upper()
        return {"passed": ok, "spelled": initials, "expected": p["target_word"]}

    if v == "exact_one_mirror_break":
        lines = obj.get("lines")
        if not isinstance(lines, list) or len(lines) != p["n_lines"]:
            return {"passed": False, "reason": "wrong_line_count"}
        norm = [re.sub(r"^\d+\.\s*", "", str(l)).strip().lower() for l in lines]
        asym = sum(1 for i in range(len(norm) // 2) if norm[i] != norm[len(norm) - 1 - i])
        return {"passed": asym == 1, "n_asymmetric_pairs": asym}

    if v == "mobius_orientation_flip":
        lines = obj.get("lines")
        if not isinstance(lines, list) or len(lines) != 7:
            return {"passed": False, "reason": "wrong_line_count"}
        norm = [re.sub(r"^\d+\.\s*", "", str(l)).strip() for l in lines]
        def flip_orient(s: str) -> str:
            s2 = re.sub(r"\bLEFT\b", "__TMP__", s)
            s2 = re.sub(r"\bRIGHT\b", "LEFT", s2)
            return s2.replace("__TMP__", "RIGHT")
        has_orient = all(("LEFT" in norm[i] or "RIGHT" in norm[i]) for i in range(3))
        lap_ok = all(flip_orient(norm[i]) == norm[i + 3] for i in range(3))
        coda_ok = (norm[6] == norm[0])
        return {"passed": bool(has_orient and lap_ok and coda_ok),
                "has_orient": has_orient, "lap_ok": lap_ok, "coda_ok": coda_ok}

    if v == "aperiodic_prefix":
        seq = str(obj.get("sequence", "")).strip().upper()
        a, b, L = p["a"], p["b"], p["length"]
        if len(seq) != L or set(seq) - {a, b}:
            return {"passed": False, "reason": "wrong_len_or_alphabet"}
        # Compute exact Fibonacci word of length L
        fib = a
        while len(fib) < L:
            fib = "".join((a + b) if c == a else a for c in fib)
        fib = fib[:L]
        # Period-free check
        has_p = any(all(seq[i] == seq[i + per] for i in range(L - per)) for per in range(1, L // 2 + 1))
        ok = (seq == fib) and (not has_p)
        return {"passed": ok, "exact_fib": seq == fib, "period_free": not has_p}

    if v == "palindrome_and_alternation":
        lines = obj.get("lines")
        if not isinstance(lines, list) or len(lines) != 5:
            return {"passed": False, "reason": "wrong_line_count"}
        norm = [str(l).strip() for l in lines]
        s1, s2 = p["s1"], p["s2"]
        alt_ok = (
            norm[0].startswith(f"{s1}:") and norm[1].startswith(f"{s2}:") and
            norm[2].startswith(f"{s1}:") and norm[3].startswith(f"{s2}:") and
            norm[4].startswith(f"{s1}:")
        )
        pal_ok = (norm[0] == norm[4]) and (norm[1] == norm[3]) and (norm[0] != norm[2])
        return {"passed": bool(alt_ok and pal_ok), "alt_ok": alt_ok, "pal_ok": pal_ok}

    if v == "cycle_and_acrostic":
        lines = obj.get("lines")
        if not isinstance(lines, list) or len(lines) != 4:
            return {"passed": False, "reason": "wrong_line_count"}
        pairs = []
        for l in lines:
            if "->" not in str(l):
                return {"passed": False, "reason": "missing_arrow"}
            lhs, rhs = [x.strip() for x in str(l).split("->", 1)]
            pairs.append((lhs, rhs))
        cyc_ok = all(pairs[i][1] == pairs[(i + 1) % 4][0] for i in range(4))
        distinct_ok = len({x[0] for x in pairs}) == 4
        initials = "".join(re.sub(r"^[^A-Za-z]+", "", x[0])[:1].upper() for x in pairs)
        acr_ok = initials == p["target_word"].upper()
        return {"passed": bool(cyc_ok and distinct_ok and acr_ok),
                "cyc_ok": cyc_ok, "distinct_ok": distinct_ok, "acr_ok": acr_ok, "spelled": initials}

    return {"passed": False, "reason": "unknown_verifier"}


def build_nuisance_scaling() -> List[Dict]:
    """Track 5 (D1): 4 escalating nuisance scales x 4 structural computations x 6 seeds = 96 items.
    Same abstract invariant, increasing surface complexity (N = 6, 16, 32, 64).
    Tests whether explicit abstraction z yields higher accuracy + lower token growth."""
    items = []
    scales = [("S1_small", 6), ("S2_med", 16), ("S3_large", 32), ("S4_xlarge", 64)]

    for s_name, N in scales:
        for seed in range(6):
            rng = random.Random(f"d1|{s_name}|{seed}")

            # Task 1: Coprime orbit distinct visited count on ring of size N (with redundant distractor text)
            k = rng.choice([3, 4, 5, 6, 7, 8])
            while k >= N:
                k -= 1
            ans_cop = N // math.gcd(N, k)
            station_names = [f"S{i:02d}" for i in range(N)]
            ring_desc = ", ".join(station_names)
            items.append({
                "id": f"d1_coprime|{s_name}|s{seed}",
                "family": "coprime_orbit", "scale": s_name, "N": N, "seed": seed,
                "answer": str(ans_cop),
                "problem": (
                    f"A circular track has {N} stations in order: [{ring_desc}].\n"
                    f"Starting at {station_names[0]}, a shuttle repeatedly jumps forward by +{k} stations (wrapping around modulo {N}) "
                    f"until it returns to {station_names[0]}.\n"
                    f"How many DISTINCT stations are visited in this orbit? (Return an integer.)"
                ),
            })

            # Task 2: Symmetry breaking — count broken mirror pairs in list of length N
            half = [rng.randint(10, 99) for _ in range(N // 2)]
            seq = half + list(reversed(half))
            n_breaks = rng.randint(1, 3)
            b_idxs = rng.sample(range(N // 2), n_breaks)
            for bi in b_idxs:
                seq[N - 1 - bi] += rng.choice([1, 2, 3])
            actual_breaks = sum(1 for i in range(N // 2) if seq[i] != seq[N - 1 - i])
            items.append({
                "id": f"d1_symbreak|{s_name}|s{seed}",
                "family": "symmetry_breaking", "scale": s_name, "N": N, "seed": seed,
                "answer": str(actual_breaks),
                "problem": (
                    f"Inspect this sequence of length {N}: {seq}.\n"
                    f"Pair index i with its mirror index {N-1}-i for i=0..{N//2 - 1}.\n"
                    f"How many mirror pairs FAIL to match? (Return an integer.)"
                ),
            })

            # Task 3: Möbius orientation after N*3 + offset laps (surface story grows with N)
            laps = N * 3 + rng.randint(1, 5)
            start_o = rng.choice(["UP", "DOWN"])
            other_o = "DOWN" if start_o == "UP" else "UP"
            ans_mob = other_o if (laps % 2 == 1) else start_o
            # Add N landmarks along the band as surface nuisance
            marks = ", ".join(f"post_{i}" for i in range(N))
            items.append({
                "id": f"d1_mobius|{s_name}|s{seed}",
                "family": "mobius", "scale": s_name, "N": N, "seed": seed,
                "answer": ans_mob,
                "problem": (
                    f"A twisted band carries {N} landmarks in order: [{marks}]. "
                    f"Completing one full traversal past all {N} landmarks flips a token's orientation (UP <-> DOWN).\n"
                    f"A token begins at post_0 facing {start_o} and traverses {laps} full laps.\n"
                    f"What orientation does it face at the end? Answer UP or DOWN."
                ),
            })

            # Task 4: Interference coincidence count up to limit = N * 5
            p1, p2 = rng.choice([(3, 4), (3, 5), (4, 5), (4, 6), (5, 6), (3, 7)])
            lim = N * 5
            ans_int = lim // math.lcm(p1, p2)
            items.append({
                "id": f"d1_interference|{s_name}|s{seed}",
                "family": "interference", "scale": s_name, "N": N, "seed": seed,
                "answer": str(ans_int),
                "problem": (
                    f"Two beacons blink along a pier of {lim} numbered steps (1..{lim}). "
                    f"Beacon A blinks on every multiple of {p1}. Beacon B blinks on every multiple of {p2}.\n"
                    f"How many steps in 1..{lim} do BOTH beacons blink together? (Return an integer.)"
                ),
            })

    return items


def main():
    syn = build_synthesis()
    (ROOT / "synthesis_items.json").write_text(json.dumps(syn, indent=2))
    d1 = build_nuisance_scaling()
    (ROOT / "nuisance_scaling_items.json").write_text(json.dumps(d1, indent=2))
    print(f"Built A5 synthesis: {len(syn)} items -> {ROOT / 'synthesis_items.json'}")
    print(f"Built D1 nuisance scaling: {len(d1)} items -> {ROOT / 'nuisance_scaling_items.json'}")


if __name__ == "__main__":
    main()
