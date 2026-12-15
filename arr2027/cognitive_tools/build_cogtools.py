#!/usr/bin/env python3
"""Build the complete, 100% judge-free 'Abstraction as a Cognitive Tool'
experimental suite for GEB-Bench.

Operationalizes five cognitive-tool mechanisms from gebbench.stonezhang.com:
  1. vocab_deconfound (n = 210 linked Scene->Story items x 4 new arms, paired 1-to-1
     with existing controls): separates bare lexical names, pure voice-agnostic
     structural invariants (zero story-template rules), explicit invariant projection,
     and misaligned distractor invariants (causal specificity).
  2. encoder_amortization (25 motifs x [1 encoder induction + K=5 held-out cross-voice
     queries] = 125 downstream items, zero motif labels): tests whether paying an
     upfront cost once to induce an abstract invariant tool z_hat from two unlabeled
     experiences (A, B) amortizes across downstream cross-voice tasks AND transfers
     across agents via natural language.
  3. asymptotic_scaling (5 scales N in {8, 32, 128, 512, 2048} x 4 motif families x
     5 seeds = 100 exact-match items x 3 arms): measures O(N) brute-force trace blowup
     and accuracy collapse versus O(1)/O(log N) abstract invariant tools.
  4. compositional_stepping_stone (6 two-step morphism chains x 12 seeds = 72 same-world
     cross-voice narrative composition items x 3 arms): tests whether projecting through
     abstract motif space M overcomes the Step-1 truncation cliff where unguided and
     generic-CoT reasoning fail.
  5. categorical_isomorphism (96 cross-voice and 96 cross-object analogies).
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

DIR = Path(__file__).resolve().parent
ARR = DIR.parent
REPO = ARR.parent
ASSET_DIR = DIR / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ARR))
from category_spec import MORPHISMS, MOTIFS, PROBES, YONEDA_SIGNATURES  # noqa: E402
sys.path.insert(0, str(REPO / "catlab"))
import gen_pairs as gp  # noqa: E402
sys.path.insert(0, str(ARR / "catlab_v2"))
import gen_pairs_v2 as gpv2  # noqa: E402
from build_story_twins_and_items import EDGE_DISTRACTORS, WORLDS, make_story_for_motif  # noqa: E402


def compute_undirected_distances() -> Dict[str, Dict[str, int]]:
    adj = defaultdict(set)
    for m in MORPHISMS:
        adj[m["src"]].add(m["dst"])
        adj[m["dst"]].add(m["src"])
    dists: Dict[str, Dict[str, int]] = {}
    for start in MOTIFS:
        d = {start: 0}
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in d:
                    d[v] = d[u] + 1
                    q.append(v)
        dists[start] = d
    return dists


# ==============================================================================
# 1. Pure Abstract Invariant Vocabulary vs Form-Rule Cheat Sheet (n = 210)
# ==============================================================================
def build_vocab_deconfound(dists: Dict[str, Dict[str, int]]) -> List[Dict[str, Any]]:
    ctrl = json.loads((ARR / "controls" / "control_items.json").read_text())
    lib_en = json.loads((REPO / "data" / "library_en.json").read_text())
    items = []

    for q in ctrl["paired_questions"]:
        cands = q["candidate_motifs"]
        rng = random.Random(f"misalign|{q['qid']}")

        # Arm A: Bare lexical names only
        names_menu = "\n".join(f"- {m}" for m in cands)

        # Arm B & C: Pure voice-agnostic structural invariants ONLY (zero story device rules!)
        inv_menu = "\n".join(
            f"- {m}: {lib_en[m]['invariant_en']}" for m in cands
        )

        # Arm D: Misaligned valid invariants (4 distant motifs >=3 hops from source & disjoint from cands)
        src_m = q["source_motif"]
        far_pool = [
            m for m in MOTIFS
            if m not in cands and dists[src_m].get(m, 99) >= 3
        ]
        if len(far_pool) < 4:
            far_pool = [m for m in MOTIFS if m not in cands]
        rng.shuffle(far_pool)
        wrong_cands = far_pool[:4]
        misaligned_menu = "\n".join(
            f"- {m}: {lib_en[m]['invariant_en']}" for m in wrong_cands
        )

        items.append({
            "qid": q["qid"],
            "image": q["image"],
            "source_motif": src_m,
            "answer_letter": q["answer_letter"],
            "options": q["options"],
            "option_motifs": q["option_motifs"],
            "candidate_motifs": cands,
            "names_menu": names_menu,
            "invariant_menu": inv_menu,
            "misaligned_motifs": wrong_cands,
            "misaligned_menu": misaligned_menu,
        })
    return items


# ==============================================================================
# 2. Encoder Amortization & Linguistic Tool Transmission (25 motifs x K=5 = 125)
# ==============================================================================
EXTRA_WILD_ARTIFACTS: Dict[str, Tuple[str, str]] = {
    "figure_ground": (
        "Rubin's Vase and Escher's Sky and Water",
        "A single shared contour divides the visual field so that treating the central white region as foreground reveals a goblet while treating the surrounding dark regions as foreground reveals two facing profiles; neither region has priority and each defines the exact boundary of the other.",
    ),
    "isomorphism": (
        "Fifteen Game and Magic Square of Order Three",
        "Two players take turns picking numbers 1 through 9 without replacement trying to sum three numbers to 15; mapping each number to its cell in a 3-by-3 Lo Shu magic square turns every winning triple into a straight row, column, or diagonal of tic-tac-toe.",
    ),
    "braiding": (
        "Three-Strand Maypole and Challah Plaiting",
        "Three distinct ribbons cross alternately left-over-center and right-over-center in a non-commuting sequence of adjacent swaps so that no two strands merge or break, yet their global entanglement order depends strictly on the sequence of crossings.",
    ),
    "spiral": (
        "Chambered Nautilus Shell (Logarithmic Growth)",
        "As the shell winds continuously around its apex, each full 360-degree turn preserves the exact same angular shape while expanding chamber width by a constant multiplicative factor.",
    ),
    "coprime_orbit": (
        "Meshing Cogwheels with 12 and 5 Teeth",
        "A 5-tooth pinion drives a 12-tooth gear; because 5 and 12 share no common divisor greater than 1, a marked pinion tooth visits every single one of the 12 gear slots before returning to its initial pairing after 12 revolutions.",
    ),
}


def render_scene_montage(img_paths: Dict[str, str], out_rel: str) -> None:
    """Render a crisp 2x2 labeled montage [A] [B] [C] [D] from 4 released scene PNGs."""
    cell_w, cell_h, pad, top_bar = 440, 340, 18, 36
    W = cell_w * 2 + pad * 3
    H = (cell_h + top_bar) * 2 + pad * 3
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except Exception:
        font = ImageFont.load_default()

    coords = {
        "A": (pad, pad),
        "B": (pad * 2 + cell_w, pad),
        "C": (pad, pad * 2 + cell_h + top_bar),
        "D": (pad * 2 + cell_w, pad * 2 + cell_h + top_bar),
    }
    for letter in ("A", "B", "C", "D"):
        x0, y0 = coords[letter]
        draw.rectangle([x0, y0, x0 + cell_w, y0 + top_bar + cell_h], outline=(190, 195, 204), width=2)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + top_bar], fill=(245, 246, 248), outline=(190, 195, 204), width=1)
        draw.text((x0 + 14, y0 + 6), f"Candidate [{letter}]", fill=(24, 24, 27), font=font)
        im = Image.open(REPO / img_paths[letter]).convert("RGB")
        if Path(out_rel).name.startswith("iso_"):
            im = ImageOps.contain(im, (cell_w-4, cell_h-4), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0+(cell_w-im.width)//2, y0+top_bar+(cell_h-im.height)//2))
            continue
        # Preserve the original crop for existing amortization stimuli.
        im_ratio = im.width / im.height
        target_ratio = cell_w / cell_h
        if im_ratio > target_ratio:
            new_w = int(im.height * target_ratio)
            off = (im.width - new_w) // 2
            im = im.crop((off, 0, off + new_w, im.height))
        else:
            new_h = int(im.width / target_ratio)
            off = (im.height - new_h) // 2
            im = im.crop((0, off, im.width, off + new_h))
        im = im.resize((cell_w - 4, cell_h - 4), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + 2, y0 + top_bar + 2))

    canvas.save(REPO / out_rel, "JPEG", quality=90)


def build_encoder_amortization(dists: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    v2 = json.loads((REPO / "eval" / "items_v2.json").read_text())["items"]
    wild = json.loads((ARR / "wild" / "wild_items.json").read_text())["items"]

    scenes_by_m = defaultdict(list)
    stories_by_m = defaultdict(list)
    skels_by_m = defaultdict(list)
    thm_by_m = {}
    for it in v2:
        if it["task"] == "scene2motif":
            scenes_by_m[it["answer"]].append(it["image"])
        elif it["task"] == "story2motif":
            stories_by_m[it["answer"]].append(it["text"])
        elif it["task"] == "skeleton2motif":
            skels_by_m[it["answer"]].append(it["image"])
        elif it["task"] == "theorem2motif":
            thm_by_m[it["answer"]] = it["text"]

    wild_by_m = {}
    for w in wild:
        if w["task"] == "wild_id" and w["motif"] not in wild_by_m:
            wild_by_m[w["motif"]] = f"{w['title']}: {w['text']}"
    for m, (title, txt) in EXTRA_WILD_ARTIFACTS.items():
        if m not in wild_by_m:
            wild_by_m[m] = f"{title}: {txt}"
    assert set(wild_by_m.keys()) == set(MOTIFS)

    encoders = []
    queries = []

    for m in MOTIFS:
        rng = random.Random(f"amort|{m}")
        # Nearest 1-hop / 2-hop structural neighbors as hard distractors
        neighbors = sorted(
            [other for other in MOTIFS if other != m],
            key=lambda x: (dists[m].get(x, 99), x),
        )
        exp_a_img = skels_by_m[m][0]
        exp_b_story = stories_by_m[m][0]

        encoders.append({
            "motif": m,
            "exp_a_skeleton_image": exp_a_img,
            "exp_b_story_text": exp_b_story,
        })

        # Helper to assemble a 4-way query
        def pick_3_distractors(offset: int) -> List[str]:
            pool = neighbors[:6]
            chosen = [pool[(offset + i) % len(pool)] for i in range(3)]
            return chosen

        # Query 1: Held-out Story 1 (stories_by_m[...][1])
        d1 = pick_3_distractors(0)
        opts_m1 = [m] + d1
        rng.shuffle(opts_m1)
        queries.append({
            "id": f"amort_q|{m}|k1_story1",
            "motif": m, "k_index": 1, "modality": "story",
            "options": {chr(65 + i): stories_by_m[om][1] for i, om in enumerate(opts_m1)},
            "option_motifs": {chr(65 + i): om for i, om in enumerate(opts_m1)},
            "answer": chr(65 + opts_m1.index(m)),
        })

        # Query 2: Held-out Story 2 (stories_by_m[...][2])
        d2 = pick_3_distractors(2)
        opts_m2 = [m] + d2
        rng.shuffle(opts_m2)
        queries.append({
            "id": f"amort_q|{m}|k2_story2",
            "motif": m, "k_index": 2, "modality": "story",
            "options": {chr(65 + i): stories_by_m[om][2] for i, om in enumerate(opts_m2)},
            "option_motifs": {chr(65 + i): om for i, om in enumerate(opts_m2)},
            "answer": chr(65 + opts_m2.index(m)),
        })

        # Query 3: Held-out Name-Masked Mathematical Theorem
        d3 = pick_3_distractors(1)
        opts_m3 = [m] + d3
        rng.shuffle(opts_m3)
        queries.append({
            "id": f"amort_q|{m}|k3_theorem",
            "motif": m, "k_index": 3, "modality": "theorem",
            "options": {chr(65 + i): thm_by_m[om] for i, om in enumerate(opts_m3)},
            "option_motifs": {chr(65 + i): om for i, om in enumerate(opts_m3)},
            "answer": chr(65 + opts_m3.index(m)),
        })

        # Query 4: Held-out Visual Scene 2x2 Montage
        d4 = pick_3_distractors(3)
        opts_m4 = [m] + d4
        rng.shuffle(opts_m4)
        montage_rel = f"arr2027/cognitive_tools/assets/montage_{m}.jpg"
        scene_map = {chr(65 + i): scenes_by_m[om][0] for i, om in enumerate(opts_m4)}
        render_scene_montage(scene_map, montage_rel)
        queries.append({
            "id": f"amort_q|{m}|k4_scene_montage",
            "motif": m, "k_index": 4, "modality": "scene_montage",
            "query_image": montage_rel,
            "option_motifs": {chr(65 + i): om for i, om in enumerate(opts_m4)},
            "answer": chr(65 + opts_m4.index(m)),
        })

        # Query 5: Real-World Natural / Cultural Artifact
        d5 = pick_3_distractors(4)
        opts_m5 = [m] + d5
        rng.shuffle(opts_m5)
        queries.append({
            "id": f"amort_q|{m}|k5_wild",
            "motif": m, "k_index": 5, "modality": "wild_artifact",
            "options": {chr(65 + i): wild_by_m[om] for i, om in enumerate(opts_m5)},
            "option_motifs": {chr(65 + i): om for i, om in enumerate(opts_m5)},
            "answer": chr(65 + opts_m5.index(m)),
        })

    return {"encoders": encoders, "queries": queries}


# ==============================================================================
# 3. Asymptotic Scale Invariance: N in {8, 32, 128, 512, 2048} (100 items)
# ==============================================================================
def build_asymptotic_scaling() -> List[Dict[str, Any]]:
    scales = [8, 32, 128, 512, 2048]
    items = []

    # Family 1: Two-Phase Alternating Modular Orbit (coprime_orbit)
    hop_pairs = [(3, 5), (5, 7), (3, 7), (7, 9), (5, 11)]
    for N in scales:
        for seed in range(5):
            a, b = hop_pairs[seed]
            # Exact Python simulation
            pos = 0
            ans_t = None
            for t in range(1, 2 * N + 5):
                step = a if (t % 2 == 1) else b
                pos = (pos + step) % N
                if pos == 0:
                    ans_t = t
                    break
            assert ans_t is not None
            # Verify algebraic formula matches simulation
            # Even step 2m: m*(a+b) == 0 mod N => m = N // gcd(N, a+b), t_even = 2*m
            t_even = 2 * (N // math.gcd(N, a + b))
            # Check if any odd step 2m+1 satisfies m*(a+b) + a == 0 mod N
            g = math.gcd(N, a + b)
            if (-a) % g == 0:
                # Solve m * ((a+b)//g) == (-a)//g mod (N//g)
                mod_n = N // g
                step_u = (a + b) // g
                rhs = ((-a) // g) % mod_n
                m_odd = (rhs * pow(step_u, -1, mod_n)) % mod_n
                t_odd = 2 * m_odd + 1
                closed_t = min(t_even, t_odd)
            else:
                closed_t = t_even
            assert ans_t == closed_t, (N, seed, ans_t, closed_t)

            items.append({
                "id": f"scale_orbit|N{N}|s{seed}",
                "family": "coprime_orbit",
                "N": N, "seed": seed,
                "answer_type": "int",
                "answer": str(ans_t),
                "problem": (
                    f"A circular ring has {N} stations numbered 0, 1, ..., {N - 1}. "
                    f"A shuttle starts at station 0 at step 0. On every ODD step (1, 3, 5, ...), "
                    f"it advances by +{a} stations (modulo {N}). On every EVEN step (2, 4, 6, ...), "
                    f"it advances by +{b} stations (modulo {N}).\n"
                    f"What is the smallest positive step number t >= 1 at which the shuttle lands back on station 0?"
                ),
            })

    # Family 2: Möbius-Braid Signed Permutation Gateways (mobius + braiding)
    gate_specs = [
        ("Left", "Center", "Center", "Center", "Right", "Right"),
        ("Left", "Center", "Left", "Center", "Right", "Center"),
        ("Left", "Right", "Right", "Left", "Center", "Center"),
        ("Center", "Right", "Right", "Left", "Center", "Left"),
        ("Left", "Center", "Center", "Left", "Right", "Left"),
    ]
    slot_idx = {"Left": 0, "Center": 1, "Right": 2}
    for N in scales:
        for seed in range(5):
            s1a, s1b, f1, s2a, s2b, f2 = gate_specs[seed]
            i1a, i1b, if1 = slot_idx[s1a], slot_idx[s1b], slot_idx[f1]
            i2a, i2b, if2 = slot_idx[s2a], slot_idx[s2b], slot_idx[f2]

            # Exact step-by-step simulation of all N gates
            state = [["A", 1], ["B", 1], ["C", 1]]  # 1=UP, -1=DOWN
            for g in range(1, N + 1):
                r = g % 3
                if r == 1:
                    state[i1a], state[i1b] = state[i1b], state[i1a]
                    state[if1][1] *= -1
                elif r == 2:
                    state[i2a], state[i2b] = state[i2b], state[i2a]
                    state[if2][1] *= -1
                else:
                    state[0], state[2] = state[2], state[0]
                    state[1][1] *= -1
            ans_str = ",".join(f"{nm}:{'UP' if ori == 1 else 'DOWN'}" for nm, ori in state)

            items.append({
                "id": f"scale_mobius_braid|N{N}|s{seed}",
                "family": "mobius_braid",
                "N": N, "seed": seed,
                "answer_type": "str",
                "answer": ans_str,
                "problem": (
                    f"Three oriented ribbons occupy slots (Left, Center, Right), starting at gate 0 as "
                    f"A:UP,B:UP,C:UP. They pass sequentially through {N} gates (g = 1, 2, ..., {N}) repeating a 3-gate cycle:\n"
                    f"- If g mod 3 == 1: swap the ribbons in {s1a} and {s1b}, then flip the orientation (UP <-> DOWN) of the ribbon now in {f1}.\n"
                    f"- If g mod 3 == 2: swap the ribbons in {s2a} and {s2b}, then flip the orientation (UP <-> DOWN) of the ribbon now in {f2}.\n"
                    f"- If g mod 3 == 0: swap the ribbons in Left and Right, then flip the orientation (UP <-> DOWN) of the ribbon now in Center.\n"
                    f"What is the exact state of (Left, Center, Right) after gate {N}? "
                    f"Format your answer string strictly as X:DIR,Y:DIR,Z:DIR (for example, A:UP,B:DOWN,C:UP)."
                ),
            })

    # Family 3: Recursive Antisymmetric Fold with Localized Symmetry Break (symmetry_breaking + recursion)
    # N in {8, 32, 128, 512, 2048} => d = log2(N) in {3, 5, 7, 9, 11}, sequence length N - 1
    fold_specs = [
        (1, 2, 2),   # (init_val, hinge_val, defect_stage)
        (2, -1, 2),
        (-1, 3, 3),
        (3, 1, 2),
        (2, 2, 3),
    ]
    for N in scales:
        d = int(round(math.log2(N)))
        assert (1 << d) == N
        for seed in range(5):
            v1, hinge, k_def = fold_specs[seed]
            seq = [v1]
            for k in range(2, d + 1):
                right = [-x for x in reversed(seq)]
                if k == k_def:
                    # Single symmetry-breaking defect: last element of right half is NOT negated!
                    right[-1] = -right[-1]
                seq = seq + [hinge] + right
            assert len(seq) == N - 1
            ans_sum = sum(seq)

            items.append({
                "id": f"scale_fold_defect|N{N}|s{seed}",
                "family": "recursive_symmetry_break",
                "N": N, "seed": seed,
                "answer_type": "int",
                "answer": str(ans_sum),
                "problem": (
                    f"A sequence of integers is built across d = {d} recursive mirror-folding stages "
                    f"(final length {N - 1} = 2^{d} - 1):\n"
                    f"- Stage 1: S_1 = [{v1}].\n"
                    f"- For each stage k = 2, ..., {d}: form R_k by reversing S_{{k-1}} and negating every entry (x -> -x), "
                    f"EXCEPT at defective stage k = {k_def} only, where the LAST entry of R_{k_def} fails to negate (keeps its pre-negation sign). "
                    f"Then set S_k = S_{{k-1}} + [{hinge}] + R_k.\n"
                    f"What is the exact sum of all {N - 1} integers in S_{d}?"
                ),
            })

    # Family 4: Three-Wave Parity Interference across N Positions (interference)
    wave_triples = [(2, 3, 5), (3, 4, 5), (2, 5, 7), (3, 5, 7), (4, 5, 6)]
    for N in scales:
        for seed in range(5):
            p1, p2, p3 = wave_triples[seed]
            # Exact boolean simulation
            lamps = [0] * (N + 1)
            for idx in range(1, N + 1):
                if idx % p1 == 0:
                    lamps[idx] ^= 1
                if idx % p2 == 0:
                    lamps[idx] ^= 1
                if idx % p3 == 0:
                    lamps[idx] ^= 1
            ans_on = sum(lamps[1:])
            # Verify inclusion-exclusion parity closed form
            l12 = math.lcm(p1, p2)
            l13 = math.lcm(p1, p3)
            l23 = math.lcm(p2, p3)
            l123 = math.lcm(l12, p3)
            closed_on = (
                (N // p1) + (N // p2) + (N // p3)
                - 2 * ((N // l12) + (N // l13) + (N // l23))
                + 4 * (N // l123)
            )
            assert ans_on == closed_on, (N, seed, ans_on, closed_on)

            items.append({
                "id": f"scale_interference|N{N}|s{seed}",
                "family": "parity_interference",
                "N": N, "seed": seed,
                "answer_type": "int",
                "answer": str(ans_on),
                "problem": (
                    f"A row of {N} lamps numbered 1, 2, ..., {N} all start OFF. Three periodic waves sweep across the row:\n"
                    f"- Wave 1 toggles every lamp whose index is a multiple of {p1}.\n"
                    f"- Wave 2 toggles every lamp whose index is a multiple of {p2}.\n"
                    f"- Wave 3 toggles every lamp whose index is a multiple of {p3}.\n"
                    f"(A lamp toggled an odd number of times ends ON; an even number of times ends OFF.)\n"
                    f"How many lamps in 1..{N} end ON?"
                ),
            })

    return items


# ==============================================================================
# 4. Two-Step Cross-Voice Composition & Abstract Stepping-Stones (n = 72)
# ==============================================================================
EXPANDED_CHAINS = [
    # (chain_id, (edge1, dir1), (edge2, dir2), m0, m1, m2, extra_distractor)
    ("nest_rec_con", ("nesting_to_recursion", "fwd"), ("recursion_to_contraction", "fwd"),
     "nesting", "recursion", "contraction_fixed_point", "convergence"),
    ("cyc_sl_sr", ("cycle_to_strangeloop", "fwd"), ("strangeloop_to_selfref", "fwd"),
     "cycle", "strange_loop", "self_reference", "mobius"),
    ("hub_bn_conv", ("hub_to_bottleneck", "fwd"), ("conv_to_bottleneck", "inv"),
     "hub", "bottleneck", "convergence", "alternation"),
    ("conv_bn_hub", ("conv_to_bottleneck", "fwd"), ("hub_to_bottleneck", "inv"),
     "convergence", "bottleneck", "hub", "tiling"),
    ("mob_cyc_cop", ("cycle_to_mobius", "inv"), ("cycle_to_coprime", "fwd"),
     "mobius", "cycle", "coprime_orbit", "strange_loop"),
    ("cop_cyc_sl", ("cycle_to_coprime", "inv"), ("cycle_to_strangeloop", "fwd"),
     "coprime_orbit", "cycle", "strange_loop", "mobius"),
]


def get_edge_step_svg(ekey: str, direction: str, seed: int) -> str:
    spec = gpv2.EDGES_V2[ekey]
    svg_a, _ = spec["fn"](seed, False, 0)
    svg_b, _ = spec["fn"](seed, True, 0)
    if direction == "fwd":
        return gp.side_by_side(svg_a, svg_b)
    return gp.side_by_side(svg_b, svg_a)


def build_compositional_stepping_stones() -> Dict[str, Any]:
    cat_existing = json.loads((ARR / "catlab_v2" / "catlab_v2_items.json").read_text())
    lib_en = json.loads((REPO / "data" / "library_en.json").read_text())
    existing_comp = {
        it["id"]: it for it in cat_existing["items"] if it["task"] == "composition_story"
    }

    items = []
    for cid, (e1, d1), (e2, d2), m0, m1, m2, extra_d in EXPANDED_CHAINS:
        for s in range(12):
            existing_id = f"comp_story|{cid}|s{s}"
            if existing_id in existing_comp:
                it = dict(existing_comp[existing_id])
                it["reused_from_catlab"] = True
            else:
                rng = random.Random(f"comp_exp|{cid}|{s}")
                s2 = (s + 1) % 12
                svg1 = get_edge_step_svg(e1, d1, s)
                svg2 = get_edge_step_svg(e2, d2, s2)
                stem = ASSET_DIR / f"comp_{cid}_s{s}"
                gp.render(gp.stack_two(svg1, svg2), stem, 1050)
                img_rel = str(stem.with_suffix(".png").relative_to(REPO))

                world = WORLDS[s % len(WORLDS)]
                st_cands = [
                    ("gold", m2, make_story_for_motif(m2, world, 0)),
                    ("stopped_step1", m1, make_story_for_motif(m1, world, 0)),
                    ("identity_trap", m0, make_story_for_motif(m0, world, 1)),
                    ("other", extra_d, make_story_for_motif(extra_d, world, 0)),
                ]
                rng.shuffle(st_cands)
                it = {
                    "id": existing_id,
                    "task": "composition_story",
                    "chain_id": cid,
                    "seed": s,
                    "m0": m0, "m1": m1, "m2": m2,
                    "image": img_rel,
                    "before_text": make_story_for_motif(m0, world, 0),
                    "options": {chr(65 + i): x[2] for i, x in enumerate(st_cands)},
                    "option_motifs": {chr(65 + i): x[1] for i, x in enumerate(st_cands)},
                    "option_roles": {chr(65 + i): x[0] for i, x in enumerate(st_cands)},
                    "answer": chr(65 + [i for i, x in enumerate(st_cands) if x[0] == "gold"][0]),
                    "stopped_after_step1_letter": chr(65 + [i for i, x in enumerate(st_cands) if x[0] == "stopped_step1"][0]),
                    "reused_from_catlab": False,
                }

            # Attach pure abstract motif vocabulary for the stepping-stone arm (shuffled 6-motif local subspace)
            rng_m = random.Random(f"step_vocab|{cid}|{s}")
            sub_motifs = list(dict.fromkeys([m0, m1, m2, extra_d]))
            extra_pool = [mm for mm in MOTIFS if mm not in sub_motifs]
            rng_m.shuffle(extra_pool)
            sub_motifs.extend(extra_pool[:2])  # 6 candidate motifs so Step 0/1/2 aren't trivially 4-to-4
            rng_m.shuffle(sub_motifs)
            it["stepping_stone_motifs"] = sub_motifs
            it["stepping_stone_vocab"] = "\n".join(
                f"- {mm}: {lib_en[mm]['invariant_en']}" for mm in sub_motifs
            )
            items.append(it)

    return {"n_chains": len(EXPANDED_CHAINS), "n_items": len(items), "items": items}


# Ordered exemplar, base and foil motifs. The family names specify shared
# signed coordinates, not necessarily equality of the entire probe vector.
OPERATOR_PAIRS = [
    ("p08_add_iso_to_sym", "isomorphism", "projective_duality", "symmetry", "figure_ground", "symmetry_breaking", "add_complement_involution_+P08"),
    ("p08_add_sym_to_iso", "symmetry", "figure_ground", "isomorphism", "projective_duality", "alternation", "add_complement_involution_+P08"),
    ("p08_rem_dual_to_fg", "projective_duality", "isomorphism", "figure_ground", "symmetry", "alternation", "remove_complement_involution_-P08"),
    ("p08_rem_fg_to_dual", "figure_ground", "symmetry", "projective_duality", "isomorphism", "interference", "remove_complement_involution_-P08"),
    ("p11_add_fg_to_til", "figure_ground", "projective_duality", "tiling", "interference", "aperiodic_tiling", "couple_parallel_stream_+P11"),
    ("p11_add_til_to_fg", "tiling", "interference", "figure_ground", "projective_duality", "symmetry", "couple_parallel_stream_+P11"),
    ("p11_add_sym_to_til", "symmetry", "isomorphism", "tiling", "interference", "alternation", "couple_parallel_stream_+P11"),
    ("p11_rem_int_to_iso", "interference", "tiling", "isomorphism", "symmetry", "projective_duality", "decouple_parallel_stream_-P11"),
    ("p10_brk_sym_to_til", "symmetry", "symmetry_breaking", "tiling", "aperiodic_tiling", "alternation", "break_global_invariance_+P10"),
    ("p10_brk_til_to_sym", "tiling", "aperiodic_tiling", "symmetry", "symmetry_breaking", "figure_ground", "break_global_invariance_+P10"),
    ("p06_col_sl_to_rec", "strange_loop", "self_reference", "recursion", "contraction_fixed_point", "nesting", "collapse_hierarchy_to_fixpoint_+P06_-P02"),
    ("p06_col_rec_to_sl", "recursion", "contraction_fixed_point", "strange_loop", "self_reference", "cycle", "collapse_hierarchy_to_fixpoint_+P06_-P02"),
]


def probe_delta(src, dst):
    return [y - x for x, y in zip(YONEDA_SIGNATURES[src], YONEDA_SIGNATURES[dst], strict=True)]


def render_scene_pair(before, after, out_rel):
    canvas = Image.new("RGB", (1120, 480), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except OSError:
        font = ImageFont.load_default(size=24)
    ink = "#20374f"
    for x, label, path in [(268, "BEFORE: Scene a", before), (852, "AFTER: Scene a'", after)]:
        draw.rounded_rectangle((x-250, 12, x+250, 468), 10, outline="#b7c4cf", width=2)
        draw.text((x, 43), label, font=font, fill=ink, anchor="mm")
        with Image.open(REPO / path) as source:
            im = ImageOps.contain(source.convert("RGB"), (488, 392), Image.Resampling.LANCZOS)
            canvas.paste(im, (x-im.width//2, 264-im.height//2))
    draw.line((530, 264, 580, 264), fill=ink, width=6)
    draw.polygon([(573, 250), (592, 264), (573, 278)], fill=ink)
    canvas.save(REPO / out_rel, quality=94, subsampling=0)


def build_categorical_isomorphism(dists):
    lib = json.loads((REPO / "data/library_en.json").read_text())
    thm = {m: lib[m]["theorem_en_masked"] for m in MOTIFS}
    scenes, skels = defaultdict(list), defaultdict(list)
    for q in json.loads((REPO / "eval/items_v2.json").read_text())["items"]:
        if q["task"] in ("scene2motif", "skeleton2motif"):
            pool = scenes if q["task"] == "scene2motif" else skels
            pool[q["answer"]].append(q["image"])

    def scene(m, i):
        return scenes[m][i % len(scenes[m])]

    def world(i):
        return WORLDS[i % len(WORLDS)]

    items = []
    core = [e for e in MORPHISMS if e["core"]]
    assert len(core) == len(OPERATOR_PAIRS) == len(PROBES) == 12
    squares = [(e["id"], e["src"], e["dst"], e["src"], e["dst"], None, e["op"]) for e in core]
    for key, a, ap, b, bp, wrong, op in squares + OPERATOR_PAIRS:
        cross = wrong is not None
        da, db = probe_delta(a, ap), probe_delta(b, bp)
        assert da != [0]*12 and db != [0]*12
        if cross:
            motifs = {a, ap, b, bp, wrong}
            assert len(motifs) == 5
            assert all(scenes[m] and skels[m] and thm[m] and make_story_for_motif(m, world(0), 0) for m in motifs)
            common = {f"{'+' if x > 0 else '-'}P{i:02}" for i, (x, y) in enumerate(zip(da, db), 1) if x == y and x}
            assert common == set(re.findall(r"[+-]P\d+", op)), (key, common)
            voices = ("story_to_story_xobj", "scene_to_story_xobj", "story_to_theorem_xobj")
        else:
            d1, d2, d3 = EDGE_DISTRACTORS[key][:3]
            assert len({a, ap, d1, d2, d3}) == 5
            voices = ("scene_to_story", "story_to_scene", "story_to_theorem")

        for voice, count in zip(voices, (3, 3, 2)):
            for s in range(count):
                ident = f"{voice}|{key}|s{s}"
                target = voice.split("_")[2]
                images = []
                it = dict(id=ident, seed=s, voice_pair=voice, operator_family=op,
                          level="cross_object_operator_isomorphism" if cross else "cross_voice_functorial_square",
                          m_a=a, m_a_prime=ap, m_b=b, m_b_prime=bp, delta_a=da, delta_b=db, images=images)
                it["pair_id" if cross else "edge_id"] = key
                if cross:
                    it.update(wrong_b_neighbor=wrong, wrong_b_distance=dists[b][wrong])
                if voice.startswith("scene"):
                    stem = "iso_xobj_scene" if cross else "iso_scenepair"
                    path = str((ASSET_DIR / f"{stem}_{key}_s{s}.jpg").relative_to(REPO))
                    render_scene_pair(scene(a, s), scene(ap, s), path)
                    it.update(a_img=scene(a, s), a_prime_img=scene(ap, s))
                    images.append(path)
                else:
                    wa = world(s + (2 if cross else 9) if target == "theorem" else s + (0 if cross else 6))
                    it.update(a_text=make_story_for_motif(a, wa, 0), a_prime_text=make_story_for_motif(ap, wa, 0))
                if target == "story":
                    wb = world(s + (7 if voice.startswith("scene") else 5) if cross else s + 3)
                    if voice.startswith("story"):
                        assert wa != wb
                    base = it["b_text"] = make_story_for_motif(b, wb, 0)
                elif target == "scene":
                    base = it["b_img"] = scene(b, s)
                    images.append(base)
                else:
                    base = it["b_text"] = thm[b]

                roles = {"gold": bp}
                if cross:
                    roles.update(target_copy_trap=ap, wrong_operator=wrong)
                    if target == "theorem":
                        roles["source_copy_trap"] = a
                    else:
                        roles["identity_trap"] = b
                else:
                    roles.update(wrong_edit_1=d1, wrong_edit_2=d2)
                    if target == "theorem":
                        roles["wrong_edit_3"] = d3
                    else:
                        roles["identity_trap"] = b
                choices = list(roles)
                random.Random("choices|" + ident).shuffle(choices)
                tags = dict(zip("ABCD", choices, strict=True))
                options, motifs = {}, {}
                for letter, role in tags.items():
                    m = motifs[letter] = roles[role]
                    if target == "story":
                        options[letter] = make_story_for_motif(m, wb, int(role == "identity_trap"))
                    elif target == "scene":
                        options[letter] = scene(m, s + int(role in ("gold", "identity_trap")))
                    else:
                        options[letter] = thm[m]
                assert len(set(motifs.values())) == len(set(options.values())) == 4
                assert all(options.values()) and base not in options.values(), ident
                answer, = [k for k, m in motifs.items() if probe_delta(b, m) == db]
                assert tags[answer] == "gold" and motifs[answer] == bp
                if target == "scene":
                    path = str((ASSET_DIR / f"iso_scenemont_{key}_s{s}.jpg").relative_to(REPO))
                    render_scene_montage(options, path)
                    images.append(path)
                rng = random.Random("vocab|" + ident)
                vocab = sorted({a, ap, b, bp, *motifs.values()})
                vocab.extend(rng.sample([m for m in MOTIFS if m not in vocab], 6-len(vocab)))
                rng.shuffle(vocab)
                it.update(answer=answer, options=options, option_motifs=motifs, option_roles=tags,
                          iso_tool_motifs=vocab,
                          iso_tool_vocab="\n".join(f"- {m}: {lib[m]['invariant_en']}" for m in vocab))
                items.append(it)
    assert len(items) == len({it["id"] for it in items}) == 192
    assert sum("pair_id" in it for it in items) == 96
    return {"n_items": len(items), "items": items}


def main():
    dists = compute_undirected_distances()
    s1 = build_vocab_deconfound(dists)
    s2 = build_encoder_amortization(dists)
    s3 = build_asymptotic_scaling()
    s4 = build_compositional_stepping_stones()

    s5 = build_categorical_isomorphism(dists)
    payload = {
        "vocab_deconfound": s1,
        "encoder_amortization": s2,
        "asymptotic_scaling": s3,
        "compositional_stepping_stones": s4,
        "categorical_isomorphism": s5,
    }
    out_path = DIR / "cogtools_items.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Built cognitive-tool suite -> {out_path}")
    print(f"  1. vocab_deconfound: {len(s1)} paired items (4 new arms)")
    print(f"  2. encoder_amortization: {len(s2['encoders'])} encoders x 5 downstream = {len(s2['queries'])} queries")
    print(f"  3. asymptotic_scaling: {len(s3)} verified exact-match items across N in {{8,32,128,512,2048}}")
    print(f"  4. compositional_stepping_stones: {s4['n_items']} two-step narrative items across {s4['n_chains']} chains")


    print(f"  5. categorical_isomorphism: {s5['n_items']} verified analogies")


if __name__ == "__main__":
    main()
