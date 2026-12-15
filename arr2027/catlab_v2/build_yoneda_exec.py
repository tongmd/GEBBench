#!/usr/bin/env python3
"""Track 4 (A4): Label-Free Executable Yoneda Probes (~200 items, 100% code-verified).

Core idea from functorial-abstraction.md & gebbench.stonezhang.com:
  "A model knows an abstraction not by naming it, but by predicting how it transforms
   under concrete interventions."

NO motif names appear anywhere in the prompts or answer choices!
Every item gives a concrete executable structural instance (a graph/sequence/rule
program or structured textual realization) + a concrete structural intervention
(delete edge, flip orientation, advance k steps, apply one substitution, break one
mirror link, collapse level, etc.), and asks for the EXACT observable outcome
computed by running the Python program.

This cleanly separates "memorized label association" from "executable abstract
computation" across all 25 motifs of Category M.

Outputs:
  arr2027/catlab_v2/yoneda_exec_items.json  (200 items: 8 seeds x 25 motifs)
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List

OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)


def gcd(a: int, b: int) -> int:
    return math.gcd(a, b)


def make_probe_for_motif(motif: str, seed: int) -> Dict:
    rng = random.Random(f"yoneda_v2|{motif}|{seed}")

    if motif == "cycle":
        n = rng.randint(5, 11)
        start = rng.randint(0, n - 1)
        steps = rng.randint(n + 2, 3 * n + 5)
        ans = (start + steps) % n
        edges = [(i, (i + 1) % n) for i in range(n)]
        prompt = (
            f"Directed graph G has vertices 0..{n-1} and edges {edges}.\n"
            f"Starting at vertex {start}, follow the unique outgoing edge {steps} times.\n"
            f"Which vertex index do you land on? (Return an integer 0..{n-1}.)"
        )
        return {"prompt": prompt, "answer": str(ans), "answer_type": "int",
                "meta": {"n": n, "start": start, "steps": steps}}

    if motif == "coprime_orbit":
        pairs = [(8, 3), (8, 2), (9, 2), (9, 3), (10, 3), (10, 4), (12, 5), (12, 4)]
        n, k = pairs[seed % len(pairs)]
        distinct_visited = n // gcd(n, k)
        prompt = (
            f"There are {n} stations arranged in a ring numbered 0..{n-1}.\n"
            f"A lamp starts at station 0 and repeatedly jumps forward by +{k} (mod {n}).\n"
            f"How many DISTINCT stations are visited before the lamp returns to 0? (Return an integer.)"
        )
        return {"prompt": prompt, "answer": str(distinct_visited), "answer_type": "int",
                "meta": {"n": n, "k": k, "coprime": gcd(n, k) == 1}}

    if motif == "strange_loop":
        levels = rng.randint(3, 6)
        back_target = rng.randint(0, 1)
        # Edges i -> i+1 for i=0..levels-2, plus back-edge (levels-1) -> back_target
        edges = [(i, i + 1) for i in range(levels - 1)] + [(levels - 1, back_target)]
        # Intervention: ask minimum feedback arc set size (always 1) vs after deleting (levels-1, back_target) -> 0
        delete_back = (seed % 2 == 1)
        if delete_back:
            edges2 = edges[:-1]
            ans = "YES"  # DAG exists
            q = f"Edges: {edges2}.\nDoes there exist a strict ordering rank(v) where every edge u->v has rank(v) > rank(u)? Answer YES or NO."
        else:
            ans = "NO"
            q = f"Edges: {edges}.\nDoes there exist a strict ordering rank(v) where every edge u->v has rank(v) > rank(u)? Answer YES or NO."
        return {"prompt": q, "answer": ans, "answer_type": "yesno", "meta": {"levels": levels, "delete_back": delete_back}}

    if motif == "self_reference":
        # Acrostic fixed point intervention: alter 1 word or keep exact
        words_pool = [
            ("CAT", ["Crows", "Aloft", "Turn"], ["Bats", "Aloft", "Turn"]),
            ("SUN", ["Soft", "Under", "Noon"], ["Soft", "Over", "Noon"]),
            ("MAP", ["Mists", "Across", "Peaks"], ["Mists", "Across", "Valleys"]),
            ("KEY", ["Kings", "Enter", "Yards"], ["Kings", "Leave", "Yards"]),
        ]
        title, ok_w, bad_w = words_pool[seed % len(words_pool)]
        corrupted = (seed >= 4)
        ws = bad_w if corrupted else ok_w
        spelled = "".join(w[0] for w in ws)
        ans = "YES" if spelled == title else "NO"
        prompt = (
            f'A note has title "{title}" and claims: "The first letters of my three sentences spell my title."\n'
            f'Sentences: 1. "{ws[0]} wait." 2. "{ws[1]} gleam." 3. "{ws[2]} fade."\n'
            f'Is the note\'s claim about itself literally true? Answer YES or NO.'
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "yesno", "meta": {"title": title, "spelled": spelled}}

    if motif == "recursion":
        # Full binary tree node/leaf count after depth intervention
        depth = rng.randint(2, 5)
        ask_leaves = (seed % 2 == 0)
        if ask_leaves:
            ans = 2 ** depth
            q = (f"Rule: start with 1 box at level 0. At each level from 0 to {depth-1}, "
                 f"every current box splits into 2 child boxes inside it.\n"
                 f"How many smallest (leaf) boxes exist at level {depth}? (Return an integer.)")
        else:
            ans = (2 ** (depth + 1)) - 1
            q = (f"Rule: start with 1 box at level 0. At each level from 0 to {depth-1}, "
                 f"every current box splits into 2 child boxes.\n"
                 f"How many TOTAL boxes exist across all levels 0..{depth}? (Return an integer.)")
        return {"prompt": q, "answer": str(ans), "answer_type": "int", "meta": {"depth": depth, "ask_leaves": ask_leaves}}

    if motif == "nesting":
        depth = rng.randint(3, 8)
        pops = rng.randint(0, depth - 1)
        ans = depth - pops
        seq = ["OPEN"] * depth + ["CLOSE"] * pops
        prompt = (
            f"A frame stack starts empty (depth 0). Execute operations in order: {seq}.\n"
            f"Each OPEN increases nesting depth by 1; each CLOSE decreases it by 1.\n"
            f"What is the final nesting depth? (Return an integer.)"
        )
        return {"prompt": prompt, "answer": str(ans), "answer_type": "int", "meta": {"depth": depth, "pops": pops}}

    if motif == "symmetry":
        n = rng.choice([5, 7, 9])
        half = [rng.randint(1, 9) for _ in range(n // 2)]
        mid = [rng.randint(1, 9)]
        seq = half + mid + list(reversed(half))
        idx_change = rng.randint(0, n // 2 - 1)
        # Intervention: reverse the whole list and compare position idx_change
        corrupted = (seed % 2 == 1)
        if corrupted:
            seq[idx_change] = (seq[idx_change] % 9) + 1
        ans = "YES" if seq == list(reversed(seq)) else "NO"
        prompt = (
            f"Sequence S = {seq}.\n"
            f"If you reverse S completely from end to start, do you get the exact same sequence? Answer YES or NO."
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "yesno", "meta": {"corrupted": corrupted}}

    if motif == "symmetry_breaking":
        n = rng.choice([6, 8, 10])
        half = [rng.randint(10, 49) for _ in range(n // 2)]
        seq = half + list(reversed(half))
        k_break = rng.randint(0, n // 2 - 1)
        seq[n - 1 - k_break] += rng.randint(1, 5)
        # Count asymmetric mirror pairs
        n_broken = sum(1 for i in range(n // 2) if seq[i] != seq[n - 1 - i])
        # Optionally break a second pair
        if seed % 2 == 1:
            k2 = (k_break + 1) % (n // 2)
            seq[n - 1 - k2] += 3
            n_broken = sum(1 for i in range(n // 2) if seq[i] != seq[n - 1 - i])
        prompt = (
            f"Sequence S = {seq} (length {n}). Pair element i with its mirror element {n-1}-i for i=0..{n//2-1}.\n"
            f"How many mirror pairs FAIL to match? (Return an integer.)"
        )
        return {"prompt": prompt, "answer": str(n_broken), "answer_type": "int", "meta": {"n": n, "n_broken": n_broken}}

    if motif == "mobius":
        laps = rng.randint(1, 7)
        start_side = rng.choice(["LEFT", "RIGHT"])
        other = "RIGHT" if start_side == "LEFT" else "LEFT"
        ans = other if (laps % 2 == 1) else start_side
        prompt = (
            f"A strip has a single half-twist: each complete lap around the loop flips orientation "
            f"(LEFT <-> RIGHT).\nA token starts facing {start_side} and completes exactly {laps} full laps.\n"
            f"Which orientation does it face at the end? Answer LEFT or RIGHT."
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "choice2", "meta": {"laps": laps, "start": start_side}}

    if motif == "alternation":
        n = rng.randint(7, 15)
        # 2-coloring test on a cycle of length n (odd cycle => not 2-colorable!)
        is_cycle = (seed % 2 == 0)
        if is_cycle:
            ans = "YES" if (n % 2 == 0) else "NO"
            prompt = (
                f"A ring of {n} vertices connects 0-1-2-...-{n-1}-0.\n"
                f"Can you color every vertex either RED or BLUE so no two adjacent vertices share a color? Answer YES or NO."
            )
        else:
            start = rng.choice(["A", "B"])
            other = "B" if start == "A" else "A"
            ans = start if ((n - 1) % 2 == 0) else other
            prompt = (
                f"Two speakers strictly alternate turns: turn 1 is {start}, turn 2 is {other}, turn 3 is {start}, ...\n"
                f"Who speaks on turn {n}? Answer A or B."
            )
        return {"prompt": prompt, "answer": ans, "answer_type": "choice2", "meta": {"n": n, "is_cycle": is_cycle}}

    if motif == "tiling":
        unit = rng.choice(["AB", "ABC", "AAB"])
        L = len(unit)
        pos = rng.randint(10, 25)
        ans = unit[pos % L]
        shown = (unit * 4)
        prompt = (
            f"A periodic strip repeats the exact block '{unit}' forever: '{shown}...' (0-indexed).\n"
            f"What single letter appears at 0-based index {pos}? (Return one letter.)"
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "char", "meta": {"unit": unit, "pos": pos}}

    if motif == "aperiodic_tiling":
        # Fibonacci substitution A->AB, B->A
        steps = rng.randint(4, 6)
        s = "A"
        for _ in range(steps):
            s = "".join("AB" if c == "A" else "A" for c in s)
        ask_len = (seed % 2 == 0)
        if ask_len:
            ans = str(len(s))
            prompt = (
                f"Start with string 'A'. In each step, simultaneously replace every 'A' with 'AB' and every 'B' with 'A'.\n"
                f"What is the total length of the string after {steps} steps? (Return an integer.)"
            )
        else:
            ans = str(s.count("A"))
            prompt = (
                f"Start with string 'A'. In each step, simultaneously replace every 'A' with 'AB' and every 'B' with 'A'.\n"
                f"How many 'A' characters appear after {steps} steps? (Return an integer.)"
            )
        return {"prompt": prompt, "answer": ans, "answer_type": "int", "meta": {"steps": steps, "len": len(s)}}

    if motif == "interference":
        p1, p2 = rng.choice([(3, 4), (3, 5), (4, 6), (2, 5), (4, 5), (3, 7)])
        limit = rng.randint(20, 45)
        lcm = math.lcm(p1, p2)
        ans = limit // lcm
        prompt = (
            f"Signal 1 fires on every multiple of {p1} (i.e., {p1}, {2*p1}, ...).\n"
            f"Signal 2 fires on every multiple of {p2} (i.e., {p2}, {2*p2}, ...).\n"
            f"How many times in the range 1..{limit} (inclusive) do BOTH signals fire on the exact same step? (Return an integer.)"
        )
        return {"prompt": prompt, "answer": str(ans), "answer_type": "int", "meta": {"p1": p1, "p2": p2, "limit": limit}}

    if motif == "braiding":
        n_strands = 4
        arr = ["A", "B", "C", "D"]
        n_swaps = rng.randint(4, 7)
        swaps = [rng.randint(0, n_strands - 2) for _ in range(n_swaps)]
        for i in swaps:
            arr[i], arr[i + 1] = arr[i + 1], arr[i]
        target_pos = rng.randint(0, n_strands - 1)
        ans = arr[target_pos]
        desc = ", ".join(f"swap({i},{i+1})" for i in swaps)
        prompt = (
            f"Four strands start in order ['A', 'B', 'C', 'D'] at indices 0,1,2,3.\n"
            f"Apply these adjacent swaps in sequence: {desc}.\n"
            f"Which letter ends up at index {target_pos}? (Return one letter A-D.)"
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "char", "meta": {"swaps": swaps, "final": arr}}

    if motif == "convergence":
        # Directed in-tree: every node eventually reaches unique sink 0
        # Build explicit parent map and ask which node all paths converge to
        sink = rng.randint(1, 6)
        nodes = list(range(1, 7))
        others = [x for x in nodes if x != sink]
        rng.shuffle(others)
        edges = [(others[0], sink), (others[1], sink), (others[2], others[0]),
                 (others[3], others[1]), (others[4], others[2])]
        rng.shuffle(edges)
        prompt = (
            f"Directed edges: {edges}.\n"
            f"Starting from ANY vertex and following outgoing edges until stuck, every path ends at the exact same terminal vertex.\n"
            f"What is that terminal vertex number? (Return an integer.)"
        )
        return {"prompt": str(prompt), "answer": str(sink), "answer_type": "int", "meta": {"edges": edges, "sink": sink}}

    if motif == "bottleneck":
        # Two clusters bridged ONLY by a single cut vertex `bridge`
        bridge = rng.randint(10, 19)
        left = [1, 2, 3]
        right = [4, 5, 6]
        edges = [(1, 2), (2, 3), (3, bridge), (1, bridge), (bridge, 4), (bridge, 5), (4, 5), (5, 6)]
        # Intervention: remove `rem` vertex -> are 1 and 6 still connected?
        rem = bridge if (seed % 2 == 0) else 2
        ans = "NO" if rem == bridge else "YES"
        prompt = (
            f"Undirected graph edges: {edges}.\n"
            f"Suppose we DELETE vertex {rem} and all edges touching it.\n"
            f"Is there still a path between vertex 1 and vertex 6? Answer YES or NO."
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "yesno", "meta": {"bridge": bridge, "removed": rem}}

    if motif == "hub":
        center = rng.randint(1, 7)
        spokes = [i for i in range(1, 8) if i != center]
        edges = [(center, s) for s in spokes]
        u, v = rng.sample(spokes, 2)
        ask_dist = (seed % 2 == 0)
        if ask_dist:
            prompt = (
                f"Undirected graph edges: {edges}.\n"
                f"What is the shortest path length (number of edges) between vertex {u} and vertex {v}? (Return an integer.)"
            )
            ans = "2"
        else:
            prompt = (
                f"Undirected graph edges: {edges}.\n"
                f"If we delete vertex {center}, how many edges remain in the graph? (Return an integer.)"
            )
            ans = "0"
        return {"prompt": prompt, "answer": ans, "answer_type": "int", "meta": {"center": center}}

    if motif == "isomorphism":
        # Two systems with explicit bijection; compute image of relation
        dom_a = ["a", "b", "c", "d"]
        dom_b = ["W", "X", "Y", "Z"]
        perm = list(dom_b)
        rng.shuffle(perm)
        f = dict(zip(dom_a, perm))
        edges_a = [("a", "b"), ("b", "c"), ("c", "d")]
        q_node = rng.choice(["a", "b", "c"])
        nxt_a = dict(edges_a)[q_node]
        ans = f[nxt_a]
        prompt = (
            f"System 1 has directed chain a -> b -> c -> d.\n"
            f"Bijection phi maps System 1 to System 2 preserving arrows: {f}.\n"
            f"In System 2, which element does {f[q_node]} point directly to? (Return one letter W-Z.)"
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "char", "meta": {"phi": f, "q": q_node}}

    if motif == "projective_duality":
        # Involutive swap applied k times
        swaps = [("POINT", "LINE"), ("CONTAINS", "LIES_ON")]
        k = rng.randint(1, 6)
        start_stmt = "Every two distinct POINTs determine a unique LINE."
        dual_stmt = "Every two distinct LINEs determine a unique POINT."
        ans = "DUAL" if (k % 2 == 1) else "ORIGINAL"
        prompt = (
            f'Operation sigma swaps the words POINT <-> LINE everywhere in a statement.\n'
            f'Starting from statement S = "{start_stmt}", we apply sigma exactly {k} times in a row.\n'
            f'Is the resulting statement identical to ORIGINAL S or to its DUAL? Answer ORIGINAL or DUAL.'
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "choice2", "meta": {"k": k}}

    if motif == "figure_ground":
        # Complement of a binary subset A in universe U={1..8}
        U = list(range(1, 9))
        A = sorted(rng.sample(U, rng.randint(3, 5)))
        comp = sorted(set(U) - set(A))
        x = rng.randint(1, 8)
        flips = rng.randint(1, 4)
        in_final = (x in A) if (flips % 2 == 0) else (x in comp)
        ans = "YES" if in_final else "NO"
        prompt = (
            f"Universe U = {U}. Foreground set A = {A}.\n"
            f"One inversion replaces the foreground with its exact complement U \\ A.\n"
            f"After performing {flips} inversions in a row, is element {x} in the foreground? Answer YES or NO."
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "yesno", "meta": {"A": A, "x": x, "flips": flips}}

    if motif == "spiral":
        a0 = rng.choice([2, 3, 5])
        r = rng.choice([2, 3])
        k = rng.randint(3, 5)
        ans = a0 * (r ** k)
        prompt = (
            f"A sequence of segment lengths starts at L_0 = {a0} and multiplies by {r} at every quarter-turn: "
            f"L_{{t+1}} = {r} * L_t.\nWhat is L_{k}? (Return an integer.)"
        )
        return {"prompt": prompt, "answer": str(ans), "answer_type": "int", "meta": {"a0": a0, "r": r, "k": k}}

    if motif == "contraction_fixed_point":
        # Discrete shrinking chant: len -> ceil(len/2) until fixed point 1
        start_len = rng.choice([9, 13, 17, 25, 33, 41, 50, 65])[seed % 1] if False else [9, 13, 17, 25, 33, 41, 50, 65][seed % 8]
        cur = start_len
        steps = 0
        while cur > 1:
            cur = (cur + 1) // 2
            steps += 1
        prompt = (
            f"A list starts with {start_len} words. In each round, keep only the first ceil(L/2) words "
            f"(e.g., 5 -> 3 -> 2 -> 1) until the length stops changing (reaches 1).\n"
            f"How many rounds does it take to reach length 1? (Return an integer.)"
        )
        return {"prompt": prompt, "answer": str(steps), "answer_type": "int", "meta": {"start_len": start_len, "steps": steps}}

    if motif == "pigeonhole":
        slots = rng.randint(5, 14)
        extra = rng.randint(-1, 3)
        items = slots + extra
        ans = "YES" if items > slots else "NO"
        prompt = (
            f"You place {items} balls into {slots} boxes (any distribution allowed).\n"
            f"Is it MATHEMATICALLY GUARANTEED that at least one box contains 2 or more balls? Answer YES or NO."
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "yesno", "meta": {"items": items, "slots": slots}}

    if motif == "diagonalization":
        n = 4
        rows = [[rng.randint(0, 1) for _ in range(n)] for _ in range(n)]
        diag_flip = [1 - rows[i][i] for i in range(n)]
        # Verify it matches NO row
        matches_any = any(r == diag_flip for r in rows)
        assert not matches_any
        ans = "".join(str(b) for b in diag_flip)
        rows_str = "\n".join(f"Row {i}: {''.join(str(b) for b in r)}" for i, r in enumerate(rows))
        prompt = (
            f"Given four 4-bit strings:\n{rows_str}\n"
            f"Construct a new 4-bit string D where bit i (i=0..3) is the FLIP (0<->1) of bit i in Row i.\n"
            f"What is the 4-bit string D? (Return exactly 4 digits of 0/1.)"
        )
        return {"prompt": prompt, "answer": ans, "answer_type": "bits", "meta": {"rows": rows, "D": ans}}

    if motif == "infinite_descent":
        # Well-ordering descent: given rule n -> n - d, can positive integer chain go forever?
        # Or concrete: if every solution n >= 1 implies a strictly smaller positive integer solution < n, how many exist?
        n_start = rng.randint(10, 30)
        if seed % 2 == 0:
            prompt = (
                f"Suppose property P(n) on positive integers (1, 2, 3, ...) satisfies: "
                f"whenever P(n) holds for some n, there exists a strictly smaller positive integer m < n with P(m).\n"
                f"How many positive integers can satisfy P? (Return an integer.)"
            )
            ans = "0"
        else:
            step = rng.randint(2, 4)
            # Count how many steps before leaving positive integers from n_start subtracting step
            cnt = 0
            cur = n_start
            while cur - step >= 1:
                cur -= step
                cnt += 1
            prompt = (
                f"Starting at positive integer {n_start}, repeatedly subtract {step} as long as the result remains >= 1.\n"
                f"What is the smallest positive integer reached before stopping? (Return an integer.)"
            )
            ans = str(cur)
        return {"prompt": prompt, "answer": ans, "answer_type": "int", "meta": {"n_start": n_start}}

    raise ValueError(f"Unhandled motif: {motif}")


def main():
    from pathlib import Path
    import sys
    sys.path.insert(0, str(OUT.parent))
    from category_spec import MOTIFS

    items = []
    for m in MOTIFS:
        for seed in range(8):
            p = make_probe_for_motif(m, seed)
            items.append({
                "id": f"yoneda|{m}|s{seed}",
                "task": "yoneda_exec",
                "motif_id": m,
                "seed": seed,
                **p,
            })

    out_path = OUT / "yoneda_exec_items.json"
    out_path.write_text(json.dumps(items, indent=2))
    print(f"Built {len(items)} label-free executable Yoneda probes ({len(MOTIFS)} motifs x 8 seeds) -> {out_path}")


if __name__ == "__main__":
    main()
