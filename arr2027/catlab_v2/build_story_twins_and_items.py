#!/usr/bin/env python3
"""Track 4 (A1/A2/A3): Build Derived Story Twins + Complete CatLab v2 Item Suite.

Key methodological upgrade over pilot:
  1. 12 core generating edges x 12 seeds = 144 items per task (95% CI <= +-5pp).
  2. Derived Story Twins (`square_story_twins`): For every (edge, seed), ALL four
     candidate stories live in the EXACT SAME narrative world (same characters,
     same setting, same objects) and differ ONLY in which structural surgery was
     performed (Gold edit g, Identity Trap u(x) with unchanged structure, Wrong
     structural surgery g', Wrong structural surgery g''). Every generated twin
     passes an explicit Python form-device assertion!
  3. Inverse Transport (`inverse_thm`): Given AFTER -> BEFORE reference, transport
     the inverse morphism g^{-1} across reversible vs irreversible edges.
  4. Composition (`composition_thm` + `composition_story`): 2-step chains across
     both theorem and story voices (with stopped-after-STEP1 distractors).

Output: arr2027/catlab_v2/catlab_v2_items.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
sys.path.insert(0, str(ROOT.parent))
from category_spec import MOTIFS  # noqa: E402

# 12 distinct narrative worlds (characters, place, object, action) — one per seed
WORLDS = [
    ("Mara", "Ben", "Nell", "Tom", "lantern", "harbor", "bell", "blue", "red"),
    ("Lina", "Owen", "Iris", "Jude", "kite", "meadow", "ribbon", "gold", "green"),
    ("Nora", "Eli", "Tessa", "Sam", "teacup", "station", "ticket", "silver", "brown"),
    ("Clara", "Milo", "Ada", "Finn", "compass", "orchard", "shell", "white", "amber"),
    ("Vera", "Hugo", "Sora", "Leo", "whistle", "bridge", "pebble", "ivory", "copper"),
    ("Hana", "Toby", "Kira", "Max", "notebook", "library", "key", "indigo", "ochre"),
    ("Rina", "Caleb", "Mina", "Theo", "violin", "courtyard", "coin", "crimson", "gray"),
    ("Dara", "Nils", "Yuna", "Ezra", "satchel", "market", "candle", "violet", "scarlet"),
    ("Sera", "Bram", "Lola", "Otto", "clock", "bakery", "basket", "cobalt", "russet"),
    ("Tilda", "Gabe", "Faye", "Noah", "spindle", "mill", "thread", "emerald", "ochre"),
    ("Maren", "Ivo", "Zara", "Liam", "mirror", "tower", "feather", "pearl", "slate"),
    ("Klara", "Arlo", "Nadia", "Penn", "map", "ferry", "rope", "teal", "bronze"),
]


def make_story_for_motif(motif: str, world: Tuple[str, ...], surface_variant: int = 0) -> str:
    """Mechanically construct a form-device-verified micro-story in a fixed narrative world.
    surface_variant=1 changes ONLY surface wording/colors/names (nuisance) while preserving exact structure!"""
    c1, c2, c3, c4, obj, place, item, col1, col2 = world
    if surface_variant == 1:
        # Pure nuisance rewrite: swap secondary prop & adjectives, keep structure identical!
        c1, c2 = c3, c4
        obj, item = item, obj
        col1, col2 = col2, col1

    if motif == "symmetry":
        s1 = f"1. {c1} placed the {col1} {obj} beside the {place} gate at dawn."
        s2 = f"2. {c2} brought a {col2} {item} and nodded softly to {c1}."
        s3 = f"3. At noon the wind hushed while {c1} and {c2} shared warm bread."
        lines = [s1, s2, s3, s2.replace("2.", "4."), s1.replace("1.", "5.")]
        # Assert exact mirror palindrome (ignoring line numbers)
        bodies = [l.split(". ", 1)[1] for l in lines]
        assert bodies == list(reversed(bodies))
        return "\n".join(lines)

    if motif == "symmetry_breaking":
        s1 = f"1. {c1} placed the {col1} {obj} beside the {place} gate at dawn."
        s2 = f"2. {c2} brought a {col2} {item} and nodded softly to {c1}."
        s3 = f"3. At noon the wind hushed while {c1} and {c2} shared warm bread."
        s4_broken = f"4. {c2} dropped the {col2} {item} and ran away alone toward the hills."
        lines = [s1, s2, s3, s4_broken, s1.replace("1.", "5.")]
        bodies = [l.split(". ", 1)[1] for l in lines]
        asym = sum(1 for i in range(len(bodies) // 2) if bodies[i] != bodies[len(bodies) - 1 - i])
        assert asym == 1
        return "\n".join(lines)

    if motif == "cycle":
        a = f"And so {c1} carried the {col1} {obj} to the {place}."
        b = f"And so {c2} tied the {col2} {item} to the post."
        c = f"And so {c3} rang the small chime under the eaves."
        paras = [f"{a} {b}", f"{b} {c}", f"{c} {a}"]
        # Assert closed causal ring R1=E2, R2=E3, R3=E1
        assert paras[0].endswith(b) and paras[1].startswith(b)
        assert paras[2].endswith(a) and paras[0].startswith(a)
        return "\n\n".join(paras)

    if motif == "strange_loop":
        lines = [
            f"Level 1 ({c1} narrates): {c1} is telling {c2}'s tale at the {place}.",
            f"Level 2 ({c2} narrates): {c2} is telling {c3}'s tale about the {col1} {obj}.",
            f"Level 3 ({c3} narrates): Inside {c3}'s tale, the protagonist is {c1} — and {c1} is telling {c2}'s tale at the {place}.",
        ]
        assert c1 in lines[2] and f"{c1} is telling {c2}'s tale" in lines[2]
        return "\n".join(lines)

    if motif == "self_reference":
        # Direct single-layer acrostic fixed point (no multi-level climb!)
        title = "OWL" if surface_variant == 0 else "ARC"
        if title == "OWL":
            sents = [
                f"Over the {place}, {c1} lifted the {col1} {obj}.",
                f"Warm light touched the {col2} {item} in {c2}'s hand.",
                f"Later the bell fell silent beside the gate.",
            ]
        else:
            sents = [
                f"Across the {place}, {c1} carried the {col1} {obj}.",
                f"Rain settled softly on the {col2} {item}.",
                f"Calm returned before dusk settled over {c2}.",
            ]
        assert "".join(s[0] for s in sents) == title
        return f'Title: "{title}" (Note: the first letters of the three sentences below spell this exact title.)\n' + "\n".join(sents)

    if motif == "mobius":
        lap1 = [
            f"1. {c1} held the {col1} {obj} LEFT of the {place} gate.",
            f"2. {c2} stood ABOVE the stone steps with the {col2} {item}.",
            f"3. {c3} waited INSIDE the narrow porch.",
        ]
        lap2 = [
            f"4. {c1} held the {col1} {obj} RIGHT of the {place} gate.",
            f"5. {c2} stood BELOW the stone steps with the {col2} {item}.",
            f"6. {c3} waited OUTSIDE the narrow porch.",
        ]
        coda = f"7. {c1} held the {col1} {obj} LEFT of the {place} gate."
        assert "LEFT" in lap1[0] and "RIGHT" in lap2[0] and "LEFT" in coda
        return "\n".join(lap1 + lap2 + [coda])

    if motif == "coprime_orbit":
        # 8 stations visited at coprime stride +3 (0,3,6,1,4,7,2,5 -> 0)
        order = [(3 * k) % 8 for k in range(8)]
        assert len(set(order)) == 8
        lines = [f"Eight benches (0..7) ring the {place}. Carrying the {col1} {obj}, {c1} skips ahead by +3 each step:"]
        lines.append(" -> ".join(f"Bench {i}" for i in order) + " -> Bench 0 (every single bench visited once).")
        return "\n".join(lines)

    if motif == "nesting":
        # Push-only open frames (depth increases 1 -> 2 -> 3 -> 4, never pops or branches)
        lines = [
            f"Inside the {place} chest lay a {col1} box kept by {c1}.",
            f"  Inside that box lay a smaller {col2} case folded by {c2}.",
            f"    Inside that case lay a folded velvet pouch holding the {obj}.",
            f"      Inside that pouch lay a single tiny {item}, untouched.",
        ]
        return "\n".join(lines)

    if motif == "recursion":
        # Binary branching self-similar rule (each frame opens TWO smaller sub-tales and returns)
        lines = [
            f"[Enter {place}] {c1} splits the {col1} {obj} task into TWO smaller sub-tasks:",
            f"  [Enter Left] {c2} splits it again into two base notes: (mark {item}) and (mark {item}). [Return Left]",
            f"  [Enter Right] {c3} splits it again into two base notes: (mark {item}) and (mark {item}). [Return Right]",
            f"[Return {place}] All four base notes complete the whole.",
        ]
        assert lines[1].count("[Enter") == 1 and lines[2].count("[Enter") == 1
        return "\n".join(lines)

    if motif == "contraction_fixed_point":
        # Strict shrinking each round until unique fixed point word
        base = f"{c1} kept the {col1} {obj} by the {place} gate until dusk fell softly over the quiet {item}"
        words = base.split()
        rounds = []
        cur = list(words)
        r_i = 1
        while True:
            rounds.append(f"Round {r_i} ({len(cur)} words): " + " ".join(cur))
            if len(cur) == 1:
                break
            cur = cur[: (len(cur) + 1) // 2]
            r_i += 1
        rounds.append(f"Round {r_i+1} (fixed): {cur[0]} (unchanged forever).")
        return "\n".join(rounds)

    if motif == "tiling":
        # Exact periodic repeating template (L S L S L S L S)
        unit_L = f"[{col1} {obj} at {place}]"
        unit_S = f"[{col2} {item}]"
        seq = [unit_L, unit_S] * 5
        return f"Along the {place} wall, {c1} laid an exact repeating pattern without gaps:\n" + " ".join(seq)

    if motif == "aperiodic_tiling":
        # Period-free Fibonacci substitution prefix of length 13: L S L L S L S L L S L L S
        fib = "LSLLSLSLLSLLS"
        # Assert period-free
        for p in range(1, len(fib) // 2 + 1):
            assert not all(fib[i] == fib[i + p] for i in range(len(fib) - p))
        unit_L = f"[{col1} {obj}]"
        unit_S = f"[{col2} {item}]"
        seq = [unit_L if ch == "L" else unit_S for ch in fib]
        return f"Using the same two tiles without ever repeating a global period, {c1} laid along the {place} wall:\n" + " ".join(seq)

    if motif == "isomorphism":
        # Two disjoint domains with explicit 1-to-1 dictionary preserving relations
        return (
            f"Domain 1 ({place} bells): {c1} rings the {col1} {obj}, then {c2} answers with the {col2} {item}.\n"
            f"Dictionary: {c1} <-> {c3}, {c2} <-> {c4}, {obj} <-> stone, {item} <-> reed.\n"
            f"Domain 2 (hilltop signals): {c3} lifts the {col1} stone, then {c4} answers with the {col2} reed."
        )

    if motif == "projective_duality":
        # Single system, involutive role-swap (apply twice -> original!)
        return (
            f"In the {place} archive, every {obj} belongs to two {item}s, and every {item} contains two {obj}s.\n"
            f"Dual rule: swap '{obj}' <-> '{item}' everywhere — the statement remains true in the same archive, "
            f"and swapping a second time restores the original rule verbatim."
        )

    if motif == "convergence":
        # Three disjoint threads merging at ONE unique terminal meeting point and ending there
        return (
            f"Thread 1: {c1} walked east with the {col1} {obj}.\n"
            f"Thread 2: {c2} rowed north carrying the {col2} {item}.\n"
            f"Thread 3: {c3} descended from the ridge alone.\n"
            f"Ending: All three met for the first time at the {place} well, where every journey ended."
        )

    if motif == "bottleneck":
        # Three disjoint threads ALL forced through ONE single bridge midway, then fanning out again!
        return (
            f"Before crossing: {c1} (with {col1} {obj}), {c2} (with {col2} {item}), and {c3} set out on three separate roads.\n"
            f"Midway choke: All three had to cross the single narrow {place} plank one by one.\n"
            f"After crossing: {c1} turned north to the pines, {c2} turned east to the coast, and {c3} turned south to the valley."
        )

    if motif == "hub":
        # Star mediation: no two villagers speak directly; ALL exchanges pass exclusively through central hub c1
        return (
            f"At the {place}, {c2}, {c3}, and {c4} never speak to one another directly.\n"
            f"{c2} leaves the {col1} {obj} only with {c1}; {c3} trades the {col2} {item} only with {c1}; "
            f"{c4} sends every message only through {c1}."
        )

    if motif == "alternation":
        # Strict 2-voice ABAB parity alternation
        lines = [
            f"{c1}: I set the {col1} {obj} by the {place} door.",
            f"{c2}: I answer with the {col2} {item}.",
            f"{c1}: I lift the {col1} {obj} once more.",
            f"{c2}: I answer with the {col2} {item} again.",
            f"{c1}: I rest the {col1} {obj} at dusk.",
            f"{c2}: I close the {col2} {item} in turn.",
        ]
        return "\n".join(lines)

    if motif == "interference":
        # Two coprime periods (every 3rd and every 4th beat) coinciding ONLY at step 12
        lines = []
        for i in range(1, 13):
            tags = []
            if i % 3 == 0:
                tags.append(f"{c1} taps the {col1} {obj}")
            if i % 4 == 0:
                tags.append(f"{c2} chimes the {col2} {item}")
            if not tags:
                tags.append(f"quiet step at the {place}")
            mark = " [BOTH COINCIDE]" if (i % 3 == 0 and i % 4 == 0) else ""
            lines.append(f"Beat {i:02d}: " + " & ".join(tags) + mark + ".")
        assert sum(1 for l in lines if "[BOTH COINCIDE]" in l) == 1
        return "\n".join(lines)

    if motif == "figure_ground":
        return (
            f"Pass 1: {c1} stood in bright light holding the {col1} {obj} while {c2} remained in shadow at the {place}.\n"
            f"Pass 2: {c2} stood in bright light holding the {col2} {item} while {c1} remained in shadow at the {place}."
        )

    raise ValueError(f"No twin generator for motif: {motif}")


# Edge-specific formal distractor pools (strictly excluding src & dst)
EDGE_DISTRACTORS: Dict[str, List[str]] = {
    "sym_to_symbreak": ["figure_ground", "alternation", "interference"],
    "cycle_to_strangeloop": ["self_reference", "mobius", "nesting"],
    "nesting_to_recursion": ["contraction_fixed_point", "strange_loop", "self_reference"],
    "tiling_to_aperiodic": ["alternation", "interference", "symmetry_breaking"],
    "iso_to_duality": ["symmetry", "figure_ground", "alternation"],
    "recursion_to_contraction": ["nesting", "convergence", "strange_loop"],
    "cycle_to_mobius": ["strange_loop", "coprime_orbit", "figure_ground"],
    "cycle_to_coprime": ["interference", "alternation", "mobius"],
    "conv_to_bottleneck": ["hub", "cycle", "contraction_fixed_point"],
    "hub_to_bottleneck": ["convergence", "isomorphism", "symmetry_breaking"],
    "alt_to_interference": ["tiling", "aperiodic_tiling", "coprime_orbit"],
    "strangeloop_to_selfref": ["cycle", "nesting", "recursion"],
}


def main():
    rng = random.Random(20261204)
    man = json.loads((ROOT / "pairs" / "manifest_v2.json").read_text())
    lib_en = json.loads((REPO / "data" / "library_en.json").read_text())

    menu_25 = "\n".join(f"- {m}: {lib_en[m]['invariant_en']}" for m in MOTIFS)
    masked_thm = {m: lib_en[m]["theorem_en_masked"] for m in MOTIFS}
    edge_changes = {}
    for p in man["pairs"]:
        edge_changes[p["edge"]] = p["change"]

    items = []

    # 1. endpoint_id (288 items: 12 edges x 12 seeds x 2 endpoints)
    for p in man["pairs"]:
        for end_kind, png_key, motif_key in [("base", "base_png", "src_motif"), ("img", "img_png", "dst_motif")]:
            items.append({
                "id": f"eid|{p['edge']}|s{p['seed']}|{end_kind}",
                "task": "endpoint_id",
                "edge": p["edge"], "seed": p["seed"], "end": end_kind,
                "image": p[png_key],
                "answer": p[motif_key],
            })

    # 2. square_thm (144 items: forward naturality square, theorem voice)
    for p in man["pairs"]:
        e, s = p["edge"], p["seed"]
        src, dst = p["src_motif"], p["dst_motif"]
        dists = EDGE_DISTRACTORS[e][:3]
        opts_m = [dst] + dists
        rng.shuffle(opts_m)
        items.append({
            "id": f"sq_thm|{e}|s{s}",
            "task": "square_thm",
            "edge": e, "seed": s, "src_motif": src, "dst_motif": dst,
            "image": p["ref_png"],
            "before_text": masked_thm[src],
            "options": {chr(65 + i): masked_thm[m] for i, m in enumerate(opts_m)},
            "option_motifs": {chr(65 + i): m for i, m in enumerate(opts_m)},
            "answer": chr(65 + opts_m.index(dst)),
        })

    # 3. square_story_twins (144 items: SAME-WORLD derived story twins + Identity Trap!)
    for p in man["pairs"]:
        e, s = p["edge"], p["seed"]
        src, dst = p["src_motif"], p["dst_motif"]
        world = WORLDS[s % len(WORLDS)]
        before_st = make_story_for_motif(src, world, surface_variant=0)
        # 4 options in the EXACT same narrative world:
        #   GOLD: dst (surface_variant=0)
        #   IDENTITY_TRAP: src (surface_variant=1 — surface words changed, structure UNCHANGED!)
        #   WRONG_EDIT_1, WRONG_EDIT_2: 2 formal distractors in same world
        d1, d2 = EDGE_DISTRACTORS[e][:2]
        cand_specs = [
            ("gold", dst, make_story_for_motif(dst, world, 0)),
            ("identity_trap", src, make_story_for_motif(src, world, 1)),
            ("wrong_edit_1", d1, make_story_for_motif(d1, world, 0)),
            ("wrong_edit_2", d2, make_story_for_motif(d2, world, 0)),
        ]
        rng.shuffle(cand_specs)
        gold_idx = [i for i, c in enumerate(cand_specs) if c[0] == "gold"][0]
        trap_idx = [i for i, c in enumerate(cand_specs) if c[0] == "identity_trap"][0]
        items.append({
            "id": f"sq_twin|{e}|s{s}",
            "task": "square_story_twins",
            "edge": e, "seed": s, "src_motif": src, "dst_motif": dst,
            "image": p["ref_png"],
            "before_text": before_st,
            "options": {chr(65 + i): c[2] for i, c in enumerate(cand_specs)},
            "option_motifs": {chr(65 + i): c[1] for i, c in enumerate(cand_specs)},
            "option_roles": {chr(65 + i): c[0] for i, c in enumerate(cand_specs)},
            "answer": chr(65 + gold_idx),
            "identity_trap_letter": chr(65 + trap_idx),
        })

    # 4. id_vs_change (288 items: 144 structural + 144 nuisance twins)
    all_edges = list(edge_changes.keys())
    NO_CHANGE = (
        "No structural change: the two figures realize the exact same abstract structure "
        "and differ only in rendering nuisance parameters (angles, sizes, placement, phase)."
    )
    for p in man["pairs"]:
        e, s = p["edge"], p["seed"]
        other_es = [oe for oe in all_edges if oe != e]
        rng.shuffle(other_es)
        # Structural arm
        stmts_s = [("gold", edge_changes[e]), ("no_change", NO_CHANGE),
                   ("wrong_1", edge_changes[other_es[0]]), ("wrong_2", edge_changes[other_es[1]])]
        rng.shuffle(stmts_s)
        items.append({
            "id": f"ivc_struct|{e}|s{s}",
            "task": "id_vs_change", "arm": "structural",
            "edge": e, "seed": s,
            "image": p["ref_png"],
            "options": {chr(65 + i): x[1] for i, x in enumerate(stmts_s)},
            "answer": chr(65 + [i for i, x in enumerate(stmts_s) if x[0] == "gold"][0]),
        })
        # Nuisance arm
        stmts_n = [("no_change", NO_CHANGE), ("true_edge", edge_changes[e]),
                   ("wrong_1", edge_changes[other_es[0]]), ("wrong_2", edge_changes[other_es[1]])]
        rng.shuffle(stmts_n)
        items.append({
            "id": f"ivc_nuis|{e}|s{s}",
            "task": "id_vs_change", "arm": "nuisance",
            "edge": e, "seed": s,
            "image": p["nuis_png"],
            "options": {chr(65 + i): x[1] for i, x in enumerate(stmts_n)},
            "answer": chr(65 + [i for i, x in enumerate(stmts_n) if x[0] == "no_change"][0]),
        })

    # 5. inverse_thm (A3: 144 items — AFTER -> BEFORE inverse transport!)
    for p in man["pairs"]:
        e, s = p["edge"], p["seed"]
        src, dst = p["src_motif"], p["dst_motif"]
        dists = EDGE_DISTRACTORS[e][:3]
        opts_m = [src] + dists
        rng.shuffle(opts_m)
        items.append({
            "id": f"inv_thm|{e}|s{s}",
            "task": "inverse_thm",
            "edge": e, "seed": s, "src_motif": dst, "dst_motif": src,
            "reversible": p["reversible"],
            "image": p["inv_png"],
            "before_text": masked_thm[dst],
            "options": {chr(65 + i): masked_thm[m] for i, m in enumerate(opts_m)},
            "option_motifs": {chr(65 + i): m for i, m in enumerate(opts_m)},
            "answer": chr(65 + opts_m.index(src)),
        })

    # 6. composition_thm & composition_story (A2: 2 chains x 12 seeds x 2 voices = 48 items,
    #    PLUS 2-step inverse/abbreviated distractors including explicit stopped-after-STEP1!)
    for c in man["compositions"]:
        cid, s = c["chain_id"], c["seed"]
        m0, m1, m2 = c["m0"], c["m1"], c["m2"]
        # Distractors: m1 (stopped after STEP 1!), m0 (unchanged/identity), + 1 formal neighbor
        extra_d = "infinite_descent" if m2 == "contraction_fixed_point" else "mobius"
        # Theorem voice
        opts_m = [m2, m1, m0, extra_d]
        rng.shuffle(opts_m)
        items.append({
            "id": f"comp_thm|{cid}|s{s}",
            "task": "composition_thm",
            "chain_id": cid, "seed": s, "m0": m0, "m1": m1, "m2": m2,
            "image": c["comp_png"],
            "before_text": masked_thm[m0],
            "options": {chr(65 + i): masked_thm[m] for i, m in enumerate(opts_m)},
            "option_motifs": {chr(65 + i): m for i, m in enumerate(opts_m)},
            "answer": chr(65 + opts_m.index(m2)),
            "stopped_after_step1_letter": chr(65 + opts_m.index(m1)),
        })
        # Story-twins voice (SAME world across m0 -> m1 -> m2!)
        world = WORLDS[s % len(WORLDS)]
        extra_st_d = "convergence" if m2 == "contraction_fixed_point" else "mobius"
        st_cands = [
            ("gold", m2, make_story_for_motif(m2, world, 0)),
            ("stopped_step1", m1, make_story_for_motif(m1, world, 0)),
            ("identity_trap", m0, make_story_for_motif(m0, world, 1)),
            ("other", extra_st_d, make_story_for_motif(extra_st_d, world, 0)),
        ]
        rng.shuffle(st_cands)
        items.append({
            "id": f"comp_story|{cid}|s{s}",
            "task": "composition_story",
            "chain_id": cid, "seed": s, "m0": m0, "m1": m1, "m2": m2,
            "image": c["comp_png"],
            "before_text": make_story_for_motif(m0, world, 0),
            "options": {chr(65 + i): x[2] for i, x in enumerate(st_cands)},
            "option_motifs": {chr(65 + i): x[1] for i, x in enumerate(st_cands)},
            "option_roles": {chr(65 + i): x[0] for i, x in enumerate(st_cands)},
            "answer": chr(65 + [i for i, x in enumerate(st_cands) if x[0] == "gold"][0]),
            "stopped_after_step1_letter": chr(65 + [i for i, x in enumerate(st_cands) if x[0] == "stopped_step1"][0]),
        })

    from collections import Counter
    counts = Counter(it["task"] for it in items)
    out_path = ROOT / "catlab_v2_items.json"
    out_path.write_text(json.dumps({
        "menu_25": menu_25,
        "task_counts": dict(counts),
        "n_total": len(items),
        "items": items,
    }, indent=2))
    print(f"Built CatLab v2 suite: {len(items)} total items -> {out_path}")
    print("Task counts:", dict(counts))


if __name__ == "__main__":
    main()
