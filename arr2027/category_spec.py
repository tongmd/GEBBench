#!/usr/bin/env python3
"""Track 1 (C1 & C2): Finitely Presented Category M, Yoneda Signature Audit,
and Category-Distance vs Empirical Confusion Geometry.

Grounds the 25 motifs not as an ad-hoc list, but as objects of a finitely
presented category M generated from 4 base structural axes via explicit
single-step structural operators (generating morphisms).

Outputs:
  arr2027/outputs/c1_yoneda_audit.json
  arr2027/outputs/c2_category_geometry.json
"""
from __future__ import annotations

import json
import math
from collections import Counter, deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Canonical 25 motifs (matching data/library_en.json)
MOTIFS: List[str] = [
    "self_reference", "recursion", "nesting", "cycle", "symmetry",
    "alternation", "spiral", "convergence", "bottleneck", "symmetry_breaking",
    "strange_loop", "figure_ground", "isomorphism", "mobius", "braiding",
    "interference", "tiling", "hub", "diagonalization", "infinite_descent",
    "coprime_orbit", "pigeonhole", "projective_duality",
    "contraction_fixed_point", "aperiodic_tiling",
]

# 4 Foundational Structural Axes
AXES: Dict[str, List[str]] = {
    "hierarchy_and_fixpoint": [
        "nesting", "recursion", "self_reference", "strange_loop",
        "infinite_descent", "contraction_fixed_point",
    ],
    "symmetry_and_periodicity": [
        "symmetry", "symmetry_breaking", "alternation", "tiling",
        "aperiodic_tiling", "interference", "projective_duality",
        "figure_ground", "isomorphism",
    ],
    "topology_and_flow": [
        "cycle", "coprime_orbit", "spiral", "mobius",
        "braiding", "convergence", "bottleneck", "hub",
    ],
    "cardinality_and_diagonal": [
        "pigeonhole", "diagonalization",
    ],
}

# 12 Executable / Verifiable Structural Invariant Probes (Yoneda basis)
PROBES: List[Tuple[str, str]] = [
    ("P01_directed_cycle", "Contains a closed return path / cyclic orbit"),
    ("P02_level_hierarchy", "Contains strict depth/containment levels l(v) > l(u)"),
    ("P03_self_or_diag_ref", "Directly references or diagonalizes over its own description/index"),
    ("P04_branching_self_sim", "Recursive multi-branch (b >= 2) self-similar expansion"),
    ("P05_monotone_scale", "Strict geometric/metric scaling (shrinking or growing across steps)"),
    ("P06_unique_fixpoint_sink", "All paths/iterates collapse to a unique sink, hub, or fixed point"),
    ("P07_involution_or_bijection", "Explicit structure-preserving bijection or order-2 involution (sigma^2 = id)"),
    ("P08_orient_or_complement", "Global orientation flip or foreground/background complementation"),
    ("P09_global_periodicity", "Exact global translation, parity, or stride periodicity"),
    ("P10_defect_or_aperiodic", "Single symmetry break, diagonal escape, or destroyed global period"),
    ("P11_multi_stream_cross", "Multiple concurrent threads/waves/strands crossing, beating, or merging"),
    ("P12_choke_or_count_bound", "Cut-vertex bottleneck, star center, or cardinality bound forcing collision"),
]

# Mathematically grounded Yoneda signature vector Y(m) in {0,1}^12
# Verified against full/tables/catalog.tex formal signatures & story devices.
YONEDA_SIGNATURES: Dict[str, List[int]] = {
    #                                  P1 P2 P3 P4 P5 P6 P7 P8 P9 10 11 12
    "self_reference":          [1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # single-layer fixed point psi <-> phi(<psi>)
    "strange_loop":            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # tangled hierarchy: levels + back-edge + self-loop
    "recursion":               [0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0],  # branching self-similar tree shrinking to base
    "nesting":                 [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],  # push-only containment, no branching, no cycle
    "infinite_descent":        [0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1],  # well-ordering contradiction: monotone descent + count bound
    "contraction_fixed_point": [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],  # Banach contraction: metric shrink -> unique fixed point
    "cycle":                   [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # Z/nZ periodic directed ring
    "coprime_orbit":           [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],  # gcd(k,n)=1 full orbit on Z_n (number-theoretic bound)
    "spiral":                  [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # r = a e^{b theta}: periodic angle + monotone radial scaling
    "mobius":                  [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],  # closed band with orientation-flipping involution
    "symmetry":                [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # mirror palindrome R^2 = id
    "symmetry_breaking":       [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0],  # symmetry + single localized defect
    "figure_ground":           [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],  # complement swap A vs A^c (no directed cycle)
    "projective_duality":      [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0],  # involutive dual swap between two co-acting incidence types
    "isomorphism":             [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # structure-preserving bijection across two parallel systems
    "alternation":             [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],  # strict Z/2Z parity flip + periodicity
    "tiling":                  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # periodic translation lattice without closed directed cycle
    "aperiodic_tiling":        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # local rules without global translation period
    "interference":            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0],  # two periodic waves superposing (beats/LCM)
    "braiding":                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],  # multi-strand adjacent swaps (Artin braid relation)
    "convergence":             [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],  # multiple disjoint streams merging to unique sink
    "bottleneck":              [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # multiple streams passing through cut vertex then fanning out
    "hub":                     [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1],  # star K_{1,n}: unique central hub mediating all pairs
    "pigeonhole":              [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],  # |A| > |B| forces collision (pure counting bound)
    "diagonalization":         [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1],  # self-indexed diagonal flip escaping enumeration (count bound)
}

# Generating Morphisms of Category M
# core=True denotes the 12 primary executable morphisms for catlab v2
MORPHISMS: List[Dict] = [
    # --- 6 original catlab edges ---
    {"id": "sym_to_symbreak", "src": "symmetry", "dst": "symmetry_breaking", "op": "break_one_mirror", "core": True, "reversible": True},
    {"id": "cycle_to_strangeloop", "src": "cycle", "dst": "strange_loop", "op": "stratify_with_back_edge", "core": True, "reversible": True},
    {"id": "nesting_to_recursion", "src": "nesting", "dst": "recursion", "op": "branch_1_to_2", "core": True, "reversible": True},
    {"id": "tiling_to_aperiodic", "src": "tiling", "dst": "aperiodic_tiling", "op": "destroy_global_period", "core": True, "reversible": False},
    {"id": "iso_to_duality", "src": "isomorphism", "dst": "projective_duality", "op": "internalize_involution", "core": True, "reversible": True},
    {"id": "recursion_to_contraction", "src": "recursion", "dst": "contraction_fixed_point", "op": "collapse_to_fixpoint", "core": True, "reversible": False},
    # --- 6 new catlab v2 core generating edges ---
    {"id": "cycle_to_mobius", "src": "cycle", "dst": "mobius", "op": "add_half_twist", "core": True, "reversible": True},
    {"id": "cycle_to_coprime", "src": "cycle", "dst": "coprime_orbit", "op": "stride_1_to_coprime_k", "core": True, "reversible": True},
    {"id": "conv_to_bottleneck", "src": "convergence", "dst": "bottleneck", "op": "fan_out_after_choke", "core": True, "reversible": True},
    {"id": "hub_to_bottleneck", "src": "hub", "dst": "bottleneck", "op": "star_to_directed_cut", "core": True, "reversible": True},
    {"id": "alt_to_interference", "src": "alternation", "dst": "interference", "op": "superpose_coprime_period", "core": True, "reversible": True},
    {"id": "strangeloop_to_selfref", "src": "strange_loop", "dst": "self_reference", "op": "collapse_levels_to_direct_self", "core": True, "reversible": False},
    # --- Structural spanning morphisms completing the connected category M ---
    {"id": "selfref_to_diag", "src": "self_reference", "dst": "diagonalization", "op": "negate_diagonal_index", "core": False, "reversible": False},
    {"id": "nesting_to_descent", "src": "nesting", "dst": "infinite_descent", "op": "enforce_well_ordering_contradiction", "core": False, "reversible": False},
    {"id": "nesting_to_spiral", "src": "nesting", "dst": "spiral", "op": "unroll_angular_scaling", "core": False, "reversible": True},
    {"id": "sym_to_figground", "src": "symmetry", "dst": "figure_ground", "op": "invert_foreground_background", "core": False, "reversible": True},
    {"id": "figground_to_duality", "src": "figure_ground", "dst": "projective_duality", "op": "lift_complement_to_incidence_swap", "core": False, "reversible": True},
    {"id": "sym_to_alt", "src": "symmetry", "dst": "alternation", "op": "iterate_involution_periodically", "core": False, "reversible": True},
    {"id": "tiling_to_alt", "src": "tiling", "dst": "alternation", "op": "restrict_to_binary_parity", "core": False, "reversible": False},
    {"id": "tiling_to_interference", "src": "tiling", "dst": "interference", "op": "overlay_incommensurate_grid", "core": False, "reversible": True},
    {"id": "alt_to_braiding", "src": "alternation", "dst": "braiding", "op": "lift_swap_to_multi_strand_order", "core": False, "reversible": False},
    {"id": "conv_to_contraction", "src": "convergence", "dst": "contraction_fixed_point", "op": "impose_metric_contraction", "core": False, "reversible": False},
    {"id": "pigeonhole_to_conv", "src": "pigeonhole", "dst": "convergence", "op": "iterate_many_to_one_merge", "core": False, "reversible": False},
    {"id": "pigeonhole_to_hub", "src": "pigeonhole", "dst": "hub", "op": "route_all_pairs_through_single_slot", "core": False, "reversible": False},
    {"id": "pigeonhole_to_diag", "src": "pigeonhole", "dst": "diagonalization", "op": "lift_finite_collision_to_infinite_escape", "core": False, "reversible": False},
    {"id": "descent_to_contraction", "src": "infinite_descent", "dst": "contraction_fixed_point", "op": "replace_discrete_bound_by_metric_limit", "core": False, "reversible": False},
    {"id": "sym_to_iso", "src": "symmetry", "dst": "isomorphism", "op": "split_mirror_halves_into_two_domains", "core": False, "reversible": True},
    {"id": "mobius_to_figground", "src": "mobius", "dst": "figure_ground", "op": "cut_band_into_dual_complements", "core": False, "reversible": False},
]


def run_c1_yoneda_audit() -> Dict:
    """Verify pairwise separability of all 25 motifs under the 12-probe Yoneda basis."""
    assert set(YONEDA_SIGNATURES.keys()) == set(MOTIFS)
    mat = np.array([YONEDA_SIGNATURES[m] for m in MOTIFS], dtype=int)
    n = len(MOTIFS)
    hamming = np.zeros((n, n), dtype=int)
    collisions = []
    min_nonzero = 999
    nearest_pairs = []

    for i in range(n):
        for j in range(i + 1, n):
            d = int(np.sum(mat[i] != mat[j]))
            hamming[i, j] = hamming[j, i] = d
            if d == 0:
                collisions.append((MOTIFS[i], MOTIFS[j]))
            else:
                if d < min_nonzero:
                    min_nonzero = d
                if d == 1:
                    diff_idx = int(np.where(mat[i] != mat[j])[0][0])
                    nearest_pairs.append({
                        "a": MOTIFS[i], "b": MOTIFS[j],
                        "distinguishing_probe": PROBES[diff_idx][0],
                    })

    # Minimal greedy separating subset of probes (how many probes suffice?)
    selected = []
    remaining = list(range(len(PROBES)))
    while True:
        # count unresolved pairs
        unresolved = 0
        for i in range(n):
            for j in range(i + 1, n):
                if all(mat[i, k] == mat[j, k] for k in selected):
                    unresolved += 1
        if unresolved == 0 or not remaining:
            break
        best_p, best_unres = None, unresolved + 1
        for p in remaining:
            cand = selected + [p]
            u = sum(
                1 for i in range(n) for j in range(i + 1, n)
                if all(mat[i, k] == mat[j, k] for k in cand)
            )
            if u < best_unres:
                best_unres, best_p = u, p
        selected.append(best_p)
        remaining.remove(best_p)

    # Check category graph connectivity
    adj = {m: set() for m in MOTIFS}
    for e in MORPHISMS:
        adj[e["src"]].add(e["dst"])
        adj[e["dst"]].add(e["src"])
    visited = set()
    q = deque([MOTIFS[0]])
    visited.add(MOTIFS[0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)

    # Find 2-step & 3-step directed composition chains among core morphisms
    core_edges = [e for e in MORPHISMS if e["core"]]
    chains_2 = []
    chains_3 = []
    for e1 in MORPHISMS:
        for e2 in MORPHISMS:
            if e1["dst"] == e2["src"] and e2["dst"] != e1["src"]:
                is_core = e1["core"] and e2["core"]
                chains_2.append({
                    "chain": [e1["src"], e1["dst"], e2["dst"]],
                    "edges": [e1["id"], e2["id"]],
                    "both_core": is_core,
                })
                for e3 in MORPHISMS:
                    if e2["dst"] == e3["src"] and e3["dst"] not in (e1["src"], e1["dst"]):
                        chains_3.append({
                            "chain": [e1["src"], e1["dst"], e2["dst"], e3["dst"]],
                            "edges": [e1["id"], e2["id"], e3["id"]],
                            "all_core": is_core and e3["core"],
                        })

    audit = {
        "n_motifs": n,
        "n_probes": len(PROBES),
        "n_unique_signatures": len({tuple(row) for row in mat.tolist()}),
        "collisions": collisions,
        "min_hamming_distance": min_nonzero,
        "mean_hamming_distance": float(hamming[np.triu_indices(n, 1)].mean()),
        "hamming_1_pairs_count": len(nearest_pairs),
        "hamming_1_pairs": nearest_pairs,
        "minimal_greedy_separating_probes": [PROBES[p][0] for p in selected],
        "category_connected": len(visited) == n,
        "n_total_morphisms": len(MORPHISMS),
        "n_core_morphisms": len(core_edges),
        "n_2step_chains_total": len(chains_2),
        "n_2step_chains_core": sum(1 for c in chains_2 if c["both_core"]),
        "n_3step_chains_total": len(chains_3),
        "core_2step_chains": [c for c in chains_2 if c["both_core"]],
        "hamming_matrix": hamming.tolist(),
    }
    (OUT_DIR / "c1_yoneda_audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def category_distance_matrix() -> np.ndarray:
    """All-pairs shortest undirected path distance in category M."""
    n = len(MOTIFS)
    idx = {m: i for i, m in enumerate(MOTIFS)}
    adj = {i: set() for i in range(n)}
    for e in MORPHISMS:
        u, v = idx[e["src"]], idx[e["dst"]]
        adj[u].add(v)
        adj[v].add(u)
    D = np.full((n, n), 99, dtype=float)
    for s in range(n):
        D[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if D[s, v] > D[s, u] + 1:
                    D[s, v] = D[s, u] + 1
                    q.append(v)
    return D


def run_c2_category_geometry() -> Dict:
    """Test whether empirical model identification errors concentrate along
    short morphism paths in Category M and short Yoneda Hamming distances."""
    n = len(MOTIFS)
    idx = {m: i for i, m in enumerate(MOTIFS)}
    D_cat = category_distance_matrix()
    mat = np.array([YONEDA_SIGNATURES[m] for m in MOTIFS], dtype=int)
    D_yoneda = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            D_yoneda[i, j] = float(np.sum(mat[i] != mat[j]))

    # Load all completed v2 results
    res_dir = REPO / "eval" / "results_v2"
    id_tasks = {"scene2motif", "skeleton2motif", "story2motif", "theorem2motif"}
    conf = np.zeros((n, n), dtype=int)
    conf_by_voice = {t: np.zeros((n, n), dtype=int) for t in id_tasks}
    models_used = []

    for f in sorted(res_dir.glob("*.json")):
        if "FAILED" in f.name or "advonly" in f.name:
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        recs = d.get("records", [])
        if not recs:
            continue
        used = False
        for r in recs:
            t = r.get("task")
            if t not in id_tasks:
                continue
            a, p = r.get("answer"), r.get("pred")
            if a in idx and p in idx and a != p:
                conf[idx[a], idx[p]] += 1
                conf_by_voice[t][idx[a], idx[p]] += 1
                used = True
        if used:
            models_used.append(f.stem)

    # Symmetrized confusion rate matrix (off-diagonal)
    C_sym = conf + conf.T
    tri = np.triu_indices(n, 1)
    c_vec = C_sym[tri]
    cat_vec = D_cat[tri]
    yon_vec = D_yoneda[tri]

    # Spearman rank correlation + Mantel permutation test (10,000 perms)
    def rankdata(x):
        order = np.argsort(x)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(x), dtype=float)
        # average ties
        vals, inv, cnts = np.unique(x, return_inverse=True, return_counts=True)
        for vi, cnt in enumerate(cnts):
            if cnt > 1:
                mask = inv == vi
                ranks[mask] = ranks[mask].mean()
        return ranks

    def spearman(a, b):
        ra, rb = rankdata(a), rankdata(b)
        ra -= ra.mean()
        rb -= rb.mean()
        return float(np.dot(ra, rb) / (np.linalg.norm(ra) * np.linalg.norm(rb)))

    r_cat = spearman(-cat_vec, c_vec)  # positive => closer in M means MORE confusion
    r_yon = spearman(-yon_vec, c_vec)  # positive => closer in Yoneda means MORE confusion

    rng = np.random.default_rng(20261204)
    n_perm = 10000
    ge_cat = 0
    ge_yon = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        C_p = C_sym[np.ix_(perm, perm)][tri]
        if spearman(-cat_vec, C_p) >= r_cat:
            ge_cat += 1
        if spearman(-yon_vec, C_p) >= r_yon:
            ge_yon += 1
    p_cat = (ge_cat + 1) / (n_perm + 1)
    p_yon = (ge_yon + 1) / (n_perm + 1)

    # Error concentration by category hop distance (1-hop, 2-hop, 3+ hop)
    total_err = int(conf.sum())
    hop_stats = {}
    for h_label, cond in [("hop_1", lambda d: d == 1), ("hop_2", lambda d: d == 2), ("hop_3plus", lambda d: d >= 3)]:
        pair_mask = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j and cond(D_cat[i, j]):
                    pair_mask[i, j] = True
        err_share = float(conf[pair_mask].sum() / total_err) if total_err else 0.0
        chance_share = float(pair_mask.sum() / (n * (n - 1)))
        hop_stats[h_label] = {
            "errors": int(conf[pair_mask].sum()),
            "error_share": round(err_share, 4),
            "chance_share": round(chance_share, 4),
            "enrichment": round(err_share / chance_share, 3) if chance_share else 0.0,
        }

    # Voice-stratified 1-hop enrichment
    voice_1hop = {}
    mask1 = (D_cat == 1)
    chance1 = float(mask1.sum() / (n * (n - 1)))
    for t, cm in conf_by_voice.items():
        tot = int(cm.sum())
        share = float(cm[mask1].sum() / tot) if tot else 0.0
        voice_1hop[t] = {
            "total_errors": tot,
            "hop1_errors": int(cm[mask1].sum()),
            "hop1_share": round(share, 4),
            "chance": round(chance1, 4),
            "enrichment": round(share / chance1, 3) if chance1 else 0.0,
        }

    # Compare against existing formal_ged if available
    ged_comp = {}
    mf_path = REPO / "exp1_geometry" / "matrices_formal.json"
    if mf_path.exists():
        mf = json.loads(mf_path.read_text())
        if "formal_ged" in mf and "motifs" in mf:
            ged_order = [mf["motifs"].index(m) for m in MOTIFS]
            D_ged = np.array(mf["formal_ged"])[np.ix_(ged_order, ged_order)]
            ged_vec = D_ged[tri]
            ged_comp = {
                "spearman_neg_ged_vs_confusion": round(spearman(-ged_vec, c_vec), 4),
                "spearman_cat_vs_ged": round(spearman(cat_vec, ged_vec), 4),
                "spearman_yoneda_vs_ged": round(spearman(yon_vec, ged_vec), 4),
            }

    out = {
        "n_models_pooled": len(models_used),
        "total_id_errors": total_err,
        "spearman_neg_category_dist_vs_confusion": round(r_cat, 4),
        "mantel_p_category_dist": round(p_cat, 5),
        "spearman_neg_yoneda_hamming_vs_confusion": round(r_yon, 4),
        "mantel_p_yoneda_hamming": round(p_yon, 5),
        "error_concentration_by_category_hop": hop_stats,
        "voice_1hop_enrichment": voice_1hop,
        "comparison_with_formal_ged": ged_comp,
    }
    (OUT_DIR / "c2_category_geometry.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    c1 = run_c1_yoneda_audit()
    print("=== C1: YONEDA SEPARABILITY & CATEGORY AUDIT ===")
    print(f"Motifs: {c1['n_motifs']} | Unique Yoneda Signatures: {c1['n_unique_signatures']}/{c1['n_motifs']} | Collisions: {c1['collisions']}")
    print(f"Min Hamming: {c1['min_hamming_distance']} | Mean Hamming: {c1['mean_hamming_distance']:.2f} | Min separating probes: {len(c1['minimal_greedy_separating_probes'])}")
    print(f"Category connected: {c1['category_connected']} | Morphisms: {c1['n_total_morphisms']} (core={c1['n_core_morphisms']}) | 2-step core chains: {c1['n_2step_chains_core']} (total 2-step={c1['n_2step_chains_total']}, 3-step={c1['n_3step_chains_total']})")

    c2 = run_c2_category_geometry()
    print("\n=== C2: CATEGORY DISTANCE vs EMPIRICAL CONFUSION GEOMETRY ===")
    print(f"Pooled models: {c2['n_models_pooled']} | Total ID errors: {c2['total_id_errors']}")
    print(f"Spearman(-D_category, confusion) = {c2['spearman_neg_category_dist_vs_confusion']:.4f} (Mantel p = {c2['mantel_p_category_dist']})")
    print(f"Spearman(-D_yoneda,   confusion) = {c2['spearman_neg_yoneda_hamming_vs_confusion']:.4f} (Mantel p = {c2['mantel_p_yoneda_hamming']})")
    print("Concentration by category hop:", json.dumps(c2["error_concentration_by_category_hop"], indent=2))
    print("Voice 1-hop enrichment:", json.dumps(c2["voice_1hop_enrichment"], indent=2))
    print("Comparison with GED:", c2["comparison_with_formal_ged"])
