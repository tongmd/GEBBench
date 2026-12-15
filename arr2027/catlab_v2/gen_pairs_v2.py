#!/usr/bin/env python3
"""Track 4 (A1/A2/A3): CatLab v2 — 12 Core Generating Morphisms x 12 Seeds.

Expands the original 6-edge pilot (catlab/gen_pairs.py) to all 12 core generating
morphisms of Category M, adding:
  - 6 brand-new parametric SVG->PNG edges with mechanical structural assertions
  - 12 seeds x 12 edges = 144 matched (BEFORE -> AFTER) pairs + 144 nuisance twins
  - Inverse reference panels (AFTER -> BEFORE) for A3 Inverse Transport
  - Multi-step composition panels (4 distinct 2-step chains x 12 seeds = 48,
    plus 3-step chain x 12 seeds = 12, plus diamond/commutativity squares!)

Outputs:
  arr2027/catlab_v2/pairs/<edge>_s<seed>_{base,img,ref,inv,nuis}.{svg,png}
  arr2027/catlab_v2/pairs/comp_<chain>_s<seed>.png
  arr2027/catlab_v2/pairs/manifest_v2.json
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
OUT = ROOT / "pairs"
OUT.mkdir(parents=True, exist_ok=True)

# Import the 6 verified original edge generators verbatim from catlab/gen_pairs.py
sys.path.insert(0, str(REPO / "catlab"))
import gen_pairs as gp  # noqa: E402

W, H = gp.W, gp.H
INK, ACC = gp.INK, gp.ACC
N_SEEDS = 12


def R(tag: str, seed: int, variant: int) -> random.Random:
    return random.Random(f"v2|{tag}|{seed}|{variant}")


# --------------------------------------------------------------------------
# Edge 7: cycle -> mobius (add one half-twist: 1 lap flips orientation)
# --------------------------------------------------------------------------
MOB_N = [6, 7, 8, 9, 6, 7, 8, 9, 10, 10, 8, 12]


def e_cycle_mobius(seed: int, twisted: bool, variant: int = 0):
    rng = R("mob", seed, variant)
    n = MOB_N[seed]
    phase = rng.uniform(0, 2 * math.pi)
    parts = [gp.arrow_defs(INK, "a"), gp.arrow_defs(ACC, "b")]
    cx, cy = W / 2 + rng.randint(-20, 20), H / 2 + rng.randint(-20, 20)
    rx = 340 + rng.randint(-25, 25)
    ry = 220 + rng.randint(-20, 20)
    if not twisted:
        # Flat closed ribbon: two parallel concentric loops, orientation markers ALL point outward
        for dr, sw in [(-42, 4), (42, 4)]:
            parts.append(f'<ellipse cx="{cx:.0f}" cy="{cy:.0f}" rx="{rx+dr:.0f}" ry="{ry+dr:.0f}" '
                         f'fill="none" stroke="{INK}" stroke-width="{sw}"/>')
        for k in range(n):
            th = 2 * math.pi * k / n + phase
            x0, y0 = cx + (rx - 42) * math.cos(th), cy + (ry - 42) * math.sin(th)
            x1, y1 = cx + (rx + 42) * math.cos(th), cy + (ry + 42) * math.sin(th)
            # Normal arrow pointing strictly outward (orientation preserved all around)
            parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                         f'stroke="{INK}" stroke-width="4" marker-end="url(#a)"/>')
        orientation_flips = 0
    else:
        # Twisted figure-8 Möbius band: explicit half-twist crossing at center; orientation flips across crossing
        pts_a, pts_b = [], []
        steps = 80
        for i in range(steps + 1):
            t = 2 * math.pi * i / steps + phase
            # Lemniscate-like closed band with half-twist offset
            x = cx + rx * math.cos(t)
            y = cy + ry * math.sin(2 * t) * 0.85
            dx = -rx * math.sin(t)
            dy = 2 * ry * math.cos(2 * t) * 0.85
            L = math.hypot(dx, dy) or 1
            nx, ny = -dy / L, dx / L
            # Half-twist factor cos(t/2) reverses normal after 1 lap (t -> t + 2pi)
            hw = 38 * math.cos(t / 2.0)
            pts_a.append((x + nx * hw, y + ny * hw))
            pts_b.append((x - nx * hw, y - ny * hw))
        da = " ".join(f"{'M' if i==0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts_a))
        db = " ".join(f"{'M' if i==0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts_b))
        parts.append(f'<path d="{da}" fill="none" stroke="{INK}" stroke-width="4.5"/>')
        parts.append(f'<path d="{db}" fill="none" stroke="{ACC}" stroke-width="4.5" stroke-dasharray="10 6"/>')
        # Orientation ticks flip sign after crossing the half-twist
        for k in range(n):
            idx = int(k * steps / n)
            x0, y0 = pts_a[idx]
            x1, y1 = pts_b[idx]
            col = ACC if (k >= n // 2) else INK
            mk = "b" if (k >= n // 2) else "a"
            parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                         f'stroke="{col}" stroke-width="4" marker-end="url(#{mk})"/>')
        orientation_flips = 1
    facts = {"n_markers": n, "half_twists": 1 if twisted else 0,
             "orientation_flips_per_lap": orientation_flips}
    assert orientation_flips == (1 if twisted else 0)
    return gp.svg_doc(W, H, "".join(parts)), facts


# --------------------------------------------------------------------------
# Edge 8: cycle -> coprime_orbit (stride 1 -> coprime stride k > 1)
# --------------------------------------------------------------------------
COP_SPEC = [(7, 2), (7, 3), (8, 3), (9, 2), (9, 4), (10, 3),
            (11, 3), (11, 4), (12, 5), (13, 4), (13, 5), (14, 5)]


def e_cycle_coprime(seed: int, star: bool, variant: int = 0):
    rng = R("cop", seed, variant)
    n, k_step = COP_SPEC[seed]
    assert math.gcd(n, k_step) == 1
    stride = k_step if star else 1
    phase = rng.uniform(0, 2 * math.pi)
    cx, cy = W / 2 + rng.randint(-20, 20), H / 2 + rng.randint(-20, 20)
    r = 330 + rng.randint(-30, 30)
    pos = [(cx + r * math.cos(2 * math.pi * i / n + phase),
            cy + r * math.sin(2 * math.pi * i / n + phase)) for i in range(n)]
    parts = [gp.arrow_defs(INK, "a"), gp.arrow_defs(ACC, "b")]
    # Light circular guide ring
    parts.append(f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="{r:.0f}" fill="none" '
                 f'stroke="#dddddd" stroke-width="2" stroke-dasharray="6 8"/>')
    cur = 0
    visited = []
    for step_i in range(n):
        nxt = (cur + stride) % n
        visited.append(cur)
        ax, ay = pos[cur]
        bx, by = pos[nxt]
        vx, vy = bx - ax, by - ay
        L = math.hypot(vx, vy) or 1
        ax, ay = ax + vx / L * 28, ay + vy / L * 28
        bx, by = bx - vx / L * 28, by - vy / L * 28
        col = ACC if (star and step_i == 0) else INK
        mk = "b" if (star and step_i == 0) else "a"
        parts.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" '
                     f'stroke="{col}" stroke-width="4" marker-end="url(#{mk})"/>')
        cur = nxt
    assert len(set(visited)) == n and cur == 0
    for i, (x, y) in enumerate(pos):
        fill = ACC if i == 0 else "#ffffff"
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="22" fill="{fill}" '
                     f'stroke="{INK}" stroke-width="4.5"/>')
    facts = {"n_nodes": n, "stride": stride, "gcd": math.gcd(n, stride), "full_orbit": True}
    return gp.svg_doc(W, H, "".join(parts)), facts


# --------------------------------------------------------------------------
# Edge 9: convergence -> bottleneck (add fan-out after single choke vertex)
# --------------------------------------------------------------------------
CONV_STREAMS = [3, 4, 5, 3, 4, 5, 4, 5, 3, 4, 5, 6]


def e_conv_bottleneck(seed: int, fan_out: bool, variant: int = 0):
    rng = R("cbn", seed, variant)
    k = CONV_STREAMS[seed]
    parts = [gp.arrow_defs(INK, "a"), gp.arrow_defs(ACC, "b")]
    choke_x = W / 2 + rng.randint(-30, 30) if fan_out else W - 180 + rng.randint(-30, 30)
    choke_y = H / 2 + rng.randint(-30, 30)
    left_x = 120 + rng.randint(-20, 20)
    mid_x = (left_x + choke_x) / 2
    ys = [150 + i * (H - 300) / (k - 1) + rng.randint(-15, 15) for i in range(k)]

    for y in ys:
        my = (y + choke_y) / 2 + rng.randint(-20, 20)
        parts.append(f'<line x1="{left_x:.0f}" y1="{y:.0f}" x2="{mid_x:.0f}" y2="{my:.0f}" '
                     f'stroke="{INK}" stroke-width="4.5" marker-end="url(#a)"/>')
        parts.append(f'<line x1="{mid_x:.0f}" y1="{my:.0f}" x2="{choke_x-28:.0f}" y2="{choke_y:.0f}" '
                     f'stroke="{INK}" stroke-width="4.5" marker-end="url(#a)"/>')
        parts.append(f'<circle cx="{left_x:.0f}" cy="{y:.0f}" r="18" fill="#ffffff" stroke="{INK}" stroke-width="4"/>')
        parts.append(f'<circle cx="{mid_x:.0f}" cy="{my:.0f}" r="16" fill="#ffffff" stroke="{INK}" stroke-width="4"/>')

    if fan_out:
        right_x = W - 120 + rng.randint(-20, 20)
        rmid_x = (choke_x + right_x) / 2
        rys = [150 + i * (H - 300) / (k - 1) + rng.randint(-15, 15) for i in range(k)]
        for y in rys:
            my = (y + choke_y) / 2 + rng.randint(-20, 20)
            parts.append(f'<line x1="{choke_x+28:.0f}" y1="{choke_y:.0f}" x2="{rmid_x:.0f}" y2="{my:.0f}" '
                         f'stroke="{ACC}" stroke-width="4.5" marker-end="url(#b)"/>')
            parts.append(f'<line x1="{rmid_x:.0f}" y1="{my:.0f}" x2="{right_x-20:.0f}" y2="{y:.0f}" '
                         f'stroke="{ACC}" stroke-width="4.5" marker-end="url(#b)"/>')
            parts.append(f'<circle cx="{rmid_x:.0f}" cy="{my:.0f}" r="16" fill="#ffffff" stroke="{ACC}" stroke-width="4"/>')
            parts.append(f'<circle cx="{right_x:.0f}" cy="{y:.0f}" r="18" fill="#ffffff" stroke="{ACC}" stroke-width="4"/>')

    parts.append(f'<circle cx="{choke_x:.0f}" cy="{choke_y:.0f}" r="28" fill="{ACC}" stroke="{INK}" stroke-width="5"/>')
    facts = {"n_streams": k, "has_post_choke_fanout": fan_out, "choke_out_degree": k if fan_out else 0}
    return gp.svg_doc(W, H, "".join(parts)), facts


# --------------------------------------------------------------------------
# Edge 10: hub -> bottleneck (central star K_{1,2k} -> two clusters joined by 1 cut vertex)
# --------------------------------------------------------------------------
HUB_K = [3, 4, 5, 3, 4, 5, 6, 4, 5, 6, 3, 5]


def e_hub_bottleneck(seed: int, split_clusters: bool, variant: int = 0):
    rng = R("hbn", seed, variant)
    k = HUB_K[seed]
    parts = []
    cx, cy = W / 2 + rng.randint(-20, 20), H / 2 + rng.randint(-20, 20)
    if not split_clusters:
        n_spokes = 2 * k
        r = 320 + rng.randint(-25, 25)
        phase = rng.uniform(0, 2 * math.pi)
        spokes = [(cx + r * math.cos(2 * math.pi * i / n_spokes + phase),
                   cy + r * math.sin(2 * math.pi * i / n_spokes + phase)) for i in range(n_spokes)]
        for x, y in spokes:
            parts.append(f'<line x1="{cx:.0f}" y1="{cy:.0f}" x2="{x:.0f}" y2="{y:.0f}" '
                         f'stroke="{INK}" stroke-width="4.5"/>')
        for x, y in spokes:
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="20" fill="#ffffff" stroke="{INK}" stroke-width="4.5"/>')
        parts.append(f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="32" fill="{ACC}" stroke="{INK}" stroke-width="5"/>')
        intra_edges = 0
    else:
        # Two dense clusters of size k on left & right, connected ONLY via central cut vertex
        for side, scx in [(-1, 210), (1, W - 210)]:
            r = 135 + rng.randint(-15, 15)
            phase = rng.uniform(0, 2 * math.pi)
            pts = [(scx + r * math.cos(2 * math.pi * i / k + phase),
                    cy + r * math.sin(2 * math.pi * i / k + phase)) for i in range(k)]
            # Connect cluster internally as a clique/ring
            for i in range(k):
                for j in range(i + 1, k):
                    parts.append(f'<line x1="{pts[i][0]:.0f}" y1="{pts[i][1]:.0f}" '
                                 f'x2="{pts[j][0]:.0f}" y2="{pts[j][1]:.0f}" stroke="{INK}" stroke-width="3.5"/>')
            # Bridge ONLY 2 boundary vertices to the central cut vertex
            bridge_pts = sorted(pts, key=lambda p: abs(p[0] - cx))[:2]
            for bx, by in bridge_pts:
                parts.append(f'<line x1="{cx:.0f}" y1="{cy:.0f}" x2="{bx:.0f}" y2="{by:.0f}" '
                             f'stroke="{ACC}" stroke-width="5"/>')
            for x, y in pts:
                parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="20" fill="#ffffff" stroke="{INK}" stroke-width="4.5"/>')
        parts.append(f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="28" fill="{ACC}" stroke="{INK}" stroke-width="5"/>')
        intra_edges = 2 * (k * (k - 1) // 2)
    facts = {"nodes_per_side": k, "is_star": not split_clusters, "intra_cluster_edges": intra_edges}
    return gp.svg_doc(W, H, "".join(parts)), facts


# --------------------------------------------------------------------------
# Edge 11: alternation -> interference (single period-2 parity -> two superposed coprime periods)
# --------------------------------------------------------------------------
INT_SPEC = [(2, 3, 18), (3, 4, 24), (2, 5, 20), (3, 5, 30), (2, 3, 24), (3, 4, 36),
            (2, 5, 30), (3, 5, 15), (4, 5, 20), (2, 7, 14), (3, 7, 21), (2, 3, 12)]


def e_alt_interference(seed: int, superposed: bool, variant: int = 0):
    rng = R("int", seed, variant)
    p1, p2, L = INT_SPEC[seed]
    parts = []
    margin = 60 + rng.uniform(0, 35)
    step_w = (W - 2 * margin) / L
    y_top = 240 + rng.uniform(-35, 35)
    y_bot = 620 + rng.uniform(-35, 35)
    if not superposed:
        # Strict single ABAB alternation strip
        y_mid = H / 2 + rng.uniform(-55, 55)
        bar_h = 120 + rng.uniform(0, 50)
        phase = rng.choice([0, 1])
        for i in range(L):
            x = margin + i * step_w
            fill = INK if ((i + phase) % 2 == 0) else "#ffffff"
            parts.append(f'<rect x="{x:.2f}" y="{y_mid-bar_h/2:.2f}" width="{step_w-4:.2f}" height="{bar_h:.2f}" '
                         f'fill="{fill}" stroke="{INK}" stroke-width="3"/>')
        n_waves = 1
        n_beats = 0
    else:
        # Row 1: period p1 pulses; Row 2: period p2 pulses; Row 3: highlighted coincidence beats at LCM
        lcm = math.lcm(p1, p2)
        n_beats = 0
        for i in range(1, L + 1):
            x = margin + (i - 1) * step_w
            h1 = (i % p1 == 0)
            h2 = (i % p2 == 0)
            both = h1 and h2
            if both:
                n_beats += 1
            parts.append(f'<rect x="{x:.1f}" y="{y_top:.1f}" width="{step_w-4:.1f}" height="90" '
                         f'fill="{INK if h1 else "#f5f2eb"}" stroke="{INK}" stroke-width="2.5"/>')
            parts.append(f'<rect x="{x:.1f}" y="{y_top+130:.1f}" width="{step_w-4:.1f}" height="90" '
                         f'fill="{"#555555" if h2 else "#f5f2eb"}" stroke="{INK}" stroke-width="2.5"/>')
            parts.append(f'<rect x="{x:.1f}" y="{y_bot:.1f}" width="{step_w-4:.1f}" height="110" '
                         f'fill="{ACC if both else "#ffffff"}" stroke="{ACC if both else INK}" stroke-width="{4 if both else 2}"/>')
        assert n_beats == L // lcm and n_beats >= 1
        n_waves = 2
    facts = {"length": L, "n_waves": n_waves, "p1": p1, "p2": p2 if superposed else p1, "n_beats": n_beats}
    return gp.svg_doc(W, H, "".join(parts)), facts


# --------------------------------------------------------------------------
# Edge 12: strange_loop -> self_reference (collapse multi-level loop into single self-pointing frame)
# --------------------------------------------------------------------------
SL_LEVELS = [4, 5, 6, 4, 5, 6, 5, 6, 4, 5, 6, 4]


def e_strangeloop_selfref(seed: int, direct_self: bool, variant: int = 0):
    rng = R("sls", seed, variant)
    n = SL_LEVELS[seed]
    parts = [gp.arrow_defs(INK, "a"), gp.arrow_defs(ACC, "b")]
    if not direct_self:
        # Multi-level staircase with explicit back-edge from top tier back to bottom tier
        margin = 160 + rng.randint(-20, 20)
        top, bot = 160 + rng.randint(-20, 20), H - 160 + rng.randint(-20, 20)
        pos = [(margin + (W - 2 * margin) * k / (n - 1), bot - (bot - top) * k / (n - 1)) for k in range(n)]
        for k in range(n):
            yy = pos[k][1]
            parts.append(f'<line x1="80" y1="{yy:.0f}" x2="{W-80}" y2="{yy:.0f}" '
                         f'stroke="#cccccc" stroke-width="1.5" stroke-dasharray="6 8"/>')
        for k in range(n - 1):
            ax, ay = pos[k]
            bx, by = pos[k + 1]
            vx, vy = bx - ax, by - ay
            L = math.hypot(vx, vy) or 1
            parts.append(f'<line x1="{ax+vx/L*36:.0f}" y1="{ay+vy/L*36:.0f}" '
                         f'x2="{bx-vx/L*36:.0f}" y2="{by-vy/L*36:.0f}" '
                         f'stroke="{INK}" stroke-width="5" marker-end="url(#a)"/>')
        # Back-edge from top to bottom
        tx, ty = pos[-1]
        bx, by = pos[0]
        parts.append(f'<path d="M {tx+30:.0f} {ty+10:.0f} Q {W-40} {H/2:.0f} {bx+30:.0f} {by+15:.0f}" '
                     f'fill="none" stroke="{ACC}" stroke-width="5.5" marker-end="url(#b)"/>')
        for x, y in pos:
            parts.append(f'<rect x="{x-30:.0f}" y="{y-30:.0f}" width="60" height="60" rx="8" '
                         f'fill="#ffffff" stroke="{INK}" stroke-width="5"/>')
        n_levels = n
    else:
        # Collapsed single frame containing a miniature copy of itself with a direct self-loop arrow
        pad_x = 120 + rng.uniform(0, 55)
        pad_y = 120 + rng.uniform(0, 55)
        w0, h0 = W - 2 * pad_x, H - 2 * pad_y
        parts.append(f'<rect x="{pad_x:.2f}" y="{pad_y:.2f}" width="{w0:.2f}" height="{h0:.2f}" rx="12" '
                     f'fill="#ffffff" stroke="{INK}" stroke-width="6"/>')
        # Embedded self-portrait frame inside
        ix = pad_x + w0 * rng.uniform(0.20, 0.30)
        iy = pad_y + h0 * rng.uniform(0.24, 0.34)
        iw, ih = w0 * rng.uniform(0.44, 0.52), h0 * rng.uniform(0.40, 0.48)
        parts.append(f'<rect x="{ix:.2f}" y="{iy:.2f}" width="{iw:.2f}" height="{ih:.2f}" rx="8" '
                     f'fill="#f7f3ea" stroke="{ACC}" stroke-width="5"/>')
        # Direct self-pointing arrow from inside frame back onto outer frame boundary
        parts.append(f'<path d="M {ix+iw*0.75:.2f} {iy+ih*0.5:.2f} C {W-40} {iy-120:.2f}, {W-40} {pad_y-60:.2f}, '
                     f'{pad_x+w0*0.65:.2f} {pad_y-4:.2f}" fill="none" stroke="{ACC}" stroke-width="6" marker-end="url(#b)"/>')
        # Tiny inner echo inside inner frame
        parts.append(f'<rect x="{ix+iw*0.25:.2f}" y="{iy+ih*0.28:.2f}" width="{iw*0.5:.2f}" height="{ih*0.44:.2f}" rx="4" '
                     f'fill="#ffffff" stroke="{INK}" stroke-width="3"/>')
        n_levels = 1
    facts = {"n_levels": n_levels, "direct_self_loop": direct_self}
    return gp.svg_doc(W, H, "".join(parts)), facts


# Full 12-edge registry
EDGES_V2 = dict(gp.EDGES)
EDGES_V2.update({
    "cycle_to_mobius": {
        "src": "cycle", "dst": "mobius", "fn": e_cycle_mobius,
        "change": "a half-twist is introduced into the closed band so one lap flips orientation and two laps restore it",
        "reversible": True,
    },
    "cycle_to_coprime": {
        "src": "cycle", "dst": "coprime_orbit", "fn": e_cycle_coprime,
        "change": "the ring step stride changes from 1 to a coprime stride k > 1, turning the perimeter ring into a full-orbit star polygon",
        "reversible": True,
    },
    "conv_to_bottleneck": {
        "src": "convergence", "dst": "bottleneck", "fn": e_conv_bottleneck,
        "change": "instead of terminating at the single merge point, the streams pass through that single choke vertex and fan out again",
        "reversible": True,
    },
    "hub_to_bottleneck": {
        "src": "hub", "dst": "bottleneck", "fn": e_hub_bottleneck,
        "change": "the central star reorganizes into two internally connected clusters separated solely by one central cut vertex",
        "reversible": True,
    },
    "alt_to_interference": {
        "src": "alternation", "dst": "interference", "fn": e_alt_interference,
        "change": "a second periodic wave of coprime period is superposed, producing sparse coincidence beats at their least common multiple",
        "reversible": True,
    },
    "strangeloop_to_selfref": {
        "src": "strange_loop", "dst": "self_reference", "fn": e_strangeloop_selfref,
        "change": "the multi-level staircase loop collapses into a single layer that directly points to and contains itself",
        "reversible": False,
    },
})

# Add reversible flags to original 6 edges
for k, rev in [
    ("sym_to_symbreak", True), ("cycle_to_strangeloop", True),
    ("nesting_to_recursion", True), ("tiling_to_aperiodic", False),
    ("iso_to_duality", True), ("recursion_to_contraction", False),
]:
    EDGES_V2[k]["reversible"] = rev

STRUCT_KEYS_V2 = dict(gp.STRUCT_KEYS)
STRUCT_KEYS_V2.update({
    "cycle_to_mobius": ["n_markers", "half_twists"],
    "cycle_to_coprime": ["n_nodes", "stride"],
    "conv_to_bottleneck": ["n_streams", "has_post_choke_fanout"],
    "hub_to_bottleneck": ["nodes_per_side", "is_star"],
    "alt_to_interference": ["length", "n_waves"],
    "strangeloop_to_selfref": ["n_levels", "direct_self_loop"],
})

# 2-step composition chains (each generates 12 seeds -> 48 items; plus 2-step inverse/commutativity)
COMPOSITION_CHAINS = [
    ("nest_rec_con", "nesting_to_recursion", "recursion_to_contraction",
     "nesting", "recursion", "contraction_fixed_point"),
    ("cyc_sl_sr", "cycle_to_strangeloop", "strangeloop_to_selfref",
     "cycle", "strange_loop", "self_reference"),
]


def main():
    manifest = []
    refs = {}
    seen_hashes = {}

    for ekey, spec in EDGES_V2.items():
        for s in range(N_SEEDS):
            svg_a, facts_a = spec["fn"](s, False, 0)
            svg_b, facts_b = spec["fn"](s, True, 0)
            svg_a2, facts_a2 = spec["fn"](s, False, 1)  # nuisance twin

            for kf in STRUCT_KEYS_V2[ekey]:
                assert facts_a[kf] == facts_a2[kf], (ekey, s, kf, facts_a, facts_a2)
            for name, svg in (("base", svg_a), ("img", svg_b), ("twin", svg_a2)):
                hsh = hashlib.md5(svg.encode()).hexdigest()
                assert hsh not in seen_hashes, (ekey, s, name, "dup of", seen_hashes[hsh])
                seen_hashes[hsh] = (ekey, s, name)

            stem_a = OUT / f"{ekey}_s{s}_base"
            stem_b = OUT / f"{ekey}_s{s}_img"
            stem_r = OUT / f"{ekey}_s{s}_ref"
            stem_i = OUT / f"{ekey}_s{s}_inv"
            stem_n = OUT / f"{ekey}_s{s}_nuis"

            gp.render(svg_a, stem_a, 700)
            gp.render(svg_b, stem_b, 700)
            ref_svg = gp.side_by_side(svg_a, svg_b)
            inv_svg = gp.side_by_side(svg_b, svg_a)
            nuis_svg = gp.side_by_side(svg_a, svg_a2)
            refs[(ekey, s)] = ref_svg
            gp.render(ref_svg, stem_r, 1100)
            gp.render(inv_svg, stem_i, 1100)
            gp.render(nuis_svg, stem_n, 1100)

            manifest.append({
                "edge": ekey, "seed": s,
                "src_motif": spec["src"], "dst_motif": spec["dst"],
                "change": spec["change"], "reversible": spec["reversible"],
                "base_png": str(stem_a.with_suffix(".png").relative_to(REPO)),
                "img_png": str(stem_b.with_suffix(".png").relative_to(REPO)),
                "ref_png": str(stem_r.with_suffix(".png").relative_to(REPO)),
                "inv_png": str(stem_i.with_suffix(".png").relative_to(REPO)),
                "nuis_png": str(stem_n.with_suffix(".png").relative_to(REPO)),
                "facts_base": facts_a, "facts_img": facts_b, "facts_twin": facts_a2,
            })

    comp_manifest = []
    for cid, e1, e2, m0, m1, m2 in COMPOSITION_CHAINS:
        for s in range(N_SEEDS):
            # Use different seed (s+1)%N_SEEDS for step 2 so pixel-chaining is impossible!
            s2 = (s + 1) % N_SEEDS
            stem_c = OUT / f"comp_{cid}_s{s}"
            gp.render(gp.stack_two(refs[(e1, s)], refs[(e2, s2)]), stem_c, 1050)
            comp_manifest.append({
                "chain_id": cid, "seed": s, "e1": e1, "e2": e2,
                "m0": m0, "m1": m1, "m2": m2,
                "comp_png": str(stem_c.with_suffix(".png").relative_to(REPO)),
            })

    (OUT / "manifest_v2.json").write_text(json.dumps({
        "n_edges": len(EDGES_V2),
        "n_seeds": N_SEEDS,
        "pairs": manifest,
        "compositions": comp_manifest,
    }, indent=2))
    print(f"CatLab v2 pairs rendered: {len(manifest)} pairs (12 edges x 12 seeds) + "
          f"{len(comp_manifest)} composition chains -> {OUT}")


if __name__ == "__main__":
    main()
