# GEBBench

[arXiv paper](https://arxiv.org/abs/2608.04111) | [Project page](https://gebbench.stonezhang.com/) | [BibTeX](citation.bib)

**From experience to abstraction, and from abstraction to new worlds.** GEB-Bench evaluates whether multimodal and reasoning models can perceive abstract structural invariants across sensory and symbolic worlds, wield abstractions as reusable cognitive tools, compute and compose categorical transformations ($a \to a' \Rightarrow b \to b?$), and reconstruct broken conceptual descriptions from counterexamples. Inspired by Douglas Hofstadter's *Gödel, Escher, Bach*, every task uses judge-free exact-match or deterministic-checker scoring, while surface counts, depths, and angles are unscored nuisance parameters.

```
motif z -> skeleton (programmatic graph rendering across multiple embeddings)
        -> visual scenes (natural and artistic compositions enacting the invariant)
        -> story voice (mechanically checkable narrative form devices)
        -> theorem voice (attributed mathematical theorems with identifying terms masked)
```

One recursive-branching invariant becomes an aerial river delta, a bolt of lightning, a nested tale that returns to its outer narrator, and Euler-Segner Catalan bijections—sharing no surface pixels or vocabulary, only one underlying structure.

## The Conceptual Discovery Loop

GEB-Bench is organized along four progressive capabilities:

1. **Perception and Motif-Category Geometry (`eval/`, `arr2027/category_spec.py`)**: 1,156 primary items crossing 25 motifs with 4 voices and 28 directed single-step generating edits of the motif category $\mathcal{M}$. Across 40 evaluated models (6,545 off-diagonal identification errors), perceptual confusions concentrate $2.46\times$ above chance along 1-hop generating morphisms of $\mathcal{M}$, while even leading compact frontier models (`gemini-4-hydrogen` 86.8%, `gpt-6-luna` 78.1%, `claude-haiku-5-5` 77.6%) pay a 19.5–24.5 percentage-point cross-voice mapping tax on scene-to-story transfer.
2. **Abstraction as a Cognitive Tool and Imagination (`arr2027/controls/`, `arr2027/cognitive_tools/`)**:
   - *Pure Relational Invariants and Causal Specificity*: Deconfounding pure voice-agnostic invariants from voice-specific operational menus on 210 linked scene-to-story questions shows that pure invariants lift accuracy by +16.2 to +48.1 pp (78.1%–88.1%) while cutting output tokens by 50%–69% on `gpt-6-luna` and `gemini-4-hydrogen`, whereas misaligned invariants degrade accuracy below unguided matching.
   - *Upfront Encoding Amortization and Cross-Vendor Inheritance*: Distilling three raw multimodal observations once into an unlabeled $\le 60$-word conceptual rule breaks even within $K^* \in \{1, 2\}$ downstream queries (saving 26%–51% cumulative tokens by $K=5$) and transfers across model vendors.
   - *Asymptotic Scale Invariance*: Across problem sizes $N \in \{8, 32, 128, 512, 2048\}$, algebraic invariant tools collapse test-time token scaling to $\alpha \approx 0$ while maintaining 98%–100% exact accuracy on `gemini-4-hydrogen` and `claude-haiku-5-5`.
   - *Compositional New-World Synthesis ($z_1 + z_2 \to X$)*: Under dual deterministic Python form checkers ($C_{z_1}(X) \land C_{z_2}(X)$), explicit abstract concept rules lift unseen-world synthesis from 68.8% (raw exemplars) to 85.4% pooled (100.0% on `gemini-4-hydrogen`, 93.8% on `claude-haiku-5-5`, and 0.0% to 100.0% across all models when exemplar surface formats conflict).
3. **Three-Level Categorical Isomorphism and Compositional Stepping Stones (`arr2027/cognitive_tools/`, `arr2027/analyze_all.py`)**:
   - *Exact Functorial Conjugation* $b' = \Phi(f(\Phi^{-1}(b)))$ across four isomorphic mathematical categories (Lo Shu magic square $\cong$ Fifteen game, full binary trees $\cong$ Catalan Dyck words, Fano polarity, cyclic modular rotation) reaches 93.3%–95.4% pooled accuracy.
   - *Cross-Voice Naturality Squares* ($F_u(m) \to F_u(m') \Rightarrow F_v(m) \to F_v(m')$) and *Two-Step Narrative Composition* ($g_2 \circ g_1$, 1,520-item CatLab hierarchy + expanded 6-chain narrative-twin suite) drop sharply unguided (where generic chain-of-thought gives zero gain), then recover to 78%–93% on squares and 91.7%–97.2% on two-step composition when scaffolded by explicit abstract stepping stones.
   - *Disjoint-Object Arrow-Category Operator Isomorphism* ($\{a, a'\} \cap \{b, b'\} = \emptyset$, $\Delta Y(a, a') = \Delta Y(b, b')$) exposes a sharp frontier (6.2%–21.9%), with 60%–93% of errors copying the demonstration endpoint $a'$ (`target_copy_trap`).
4. **Real-World Artifacts and Closed-Loop Conceptual Reconstruction (`arr2027/wild/`, `arr2027/cognitive_tools/`)**: 40 curated cultural and physical artifacts reproduce a 10.5–39.4 pp recognition-to-matching drop, while observing a single 1-hop boundary counterexample enables explicit linguistic tool rewriting ($\hat{z}_0 \to \hat{z}_1$) that cuts held-out boundary-foil confusion nearly in half across stories, theorems, scenes, and real-world artifacts (13.2% to 6.9%).

## Motif Library (25 Motifs)

`data/motif_library.json` defines 25 motifs across four voices (`motifs/<motif_id>/` stores `schema.json`, `math.md`, `skeleton_*.svg/png`, and `scene_*.png`):

| Motif | Signature | Story form device (mechanically checked) |
| --- | --- | --- |
| self_reference | `⊢ ψ ↔ φ(⌜ψ⌝)` | title asserts the acrostic; sentence initials spell the title |
| strange_loop | layered graph + one back edge | 3 narration levels; innermost hero = outer narrator; last line = first |
| recursion | `T ::= • \| Node(T,T)`, Catalan | paired opening/return narration markers, 0-or-2 children, base-case line |
| nesting | Cantor nested intervals | opening lines only, outer names never return, ends innermost |
| cycle | `⟨r \| rⁿ=e⟩ ≅ Z/nZ` | consequence-chained segments; last result = first line verbatim |
| mobius | `(0,t) ∼ (1, 1−t)` | two laps, direction words flipped by an involution; coda = line 1 |
| spiral | `r = a e^{bθ}` | refrain ×4, segment lengths 6/12/24/48 (ratio 2) |
| symmetry | `w = w^R`, `D_n` | Crab Canon: 2k+1 sentences, lower half = upper half reversed |
| figure_ground | `∃A (A ∈ Σ⁰₁ ∧ Ā ∉ Σ⁰₁)` | same events retold with subject/object roles complemented |
| isomorphism | `φ(a·b) = φ(a)∘φ(b)` | two worlds + a bijective dictionary; line k ↔ line k |
| alternation | `χ(G) ≤ 2 ⇔` no odd cycle | script dialogue, speakers strictly alternate |
| braiding | `σᵢσᵢ₊₁σᵢ = σᵢ₊₁σᵢσᵢ₊₁` | seat order announced per scene; swaps compose to final order |
| interference | beat / `lcm(p,q)` | period-3 and period-4 sentence rules; double hits at 12 & 24 |
| tiling | `T + λ = T`, 17 wallpaper groups | one syntactic template ×8, only three slots vary |
| symmetry_breaking | Poincaré–Hopf `Σ ind = χ(M)` | 12 sentences obey one rule; exactly sentence 7 breaks it |
| convergence | in-tree, Newman's lemma | 3 disjoint threads; final line unites all names at a new place |
| bottleneck | Menger: min cut = max disjoint paths | 3 journeys, each passes a single-log bridge exactly once mid-way |
| hub | `G ≅ K_{1,n}` | villagers never speak directly; every quote pair contains the miller |
| diagonalization | Cantor: `d(n) = 1 − f(n)(n)` | n tellers × n binary traits; the traveler's trait k flips teller k's trait k |
| infinite_descent | Fermat descent | 6 citations, strictly decreasing numbers; verdict: the first claim never existed |
| coprime_orbit | `⟨k⟩ = Z_n ⇔ gcd(k,n)=1` | lamp at stride 3 around 8: roll-call 0,3,6,1,4,7,2,5; stride-2 control strands half |
| pigeonhole | `\|A\| > \|B\| ⇒` collision | 13 guests, 12 slots; the elder asserts a collision before any check |
| projective_duality | `σ² = id`, `⊢P ⇔ ⊢P^σ` | told twice; the opening dictionary maps telling 2 back to telling 1 verbatim |
| contraction_fixed_point | Banach fixed point | chant halves each round (17→9→5→3→2→1) to a word that maps to itself |
| aperiodic_tiling | Penrose; fat/thin → φ | 21 sentences typed A/B by the Fibonacci substitution A→AB, B→A |

## Reproducing Evaluations and Analyses

### 1. Primary 8-Task Benchmark and 40-Model Category Confusion Geometry

```bash
python3 arr2027/cognitive_tools/run_primary_big3.py
python3 arr2027/category_spec.py
```

### 2. Abstraction as a Cognitive Tool, Amortization, Scaling, and Arrow-Category Isomorphism

```bash
python3 arr2027/cognitive_tools/build_cogtools.py
python3 arr2027/cognitive_tools/run_cogtools.py --model gpt-6-luna --suites all --workers 16
python3 arr2027/cognitive_tools/run_cogtools.py --model gemini-4-hydrogen --teacher-file arr2027/cognitive_tools/results/ct_gpt-6-luna.json --suites all --workers 16
python3 arr2027/cognitive_tools/run_cogtools.py --model claude-haiku-5-5 --teacher-file arr2027/cognitive_tools/results/ct_gemini-4-hydrogen.json --suites all --workers 24
python3 arr2027/cognitive_tools/analyze_and_plot_cogtools.py
```

### 3. Exact Functorial Conjugation, Compositional World Synthesis, and Tool Reconstruction

```bash
python3 arr2027/cognitive_tools/build_functor_iso_and_loop.py
python3 arr2027/cognitive_tools/run_functor_iso_and_loop.py --model gpt-6-luna --workers 16
python3 arr2027/cognitive_tools/run_functor_iso_and_loop.py --model gemini-4-hydrogen --workers 16
python3 arr2027/cognitive_tools/run_functor_iso_and_loop.py --model claude-haiku-5-5 --workers 16
python3 arr2027/cognitive_tools/analyze_functor_iso_and_loop.py
```

### 4. Matched Operational Controls, CatLab Hierarchy, and Real-World Artifacts

```bash
python3 arr2027/analyze_all.py
python3 arr2027/plot_paper_figs.py
python3 arr2027/export_latex_tables.py
```

## Project Page and Paper

- Project page: <https://gebbench.stonezhang.com/>
- Paper: [GEB-Bench: Abstract Structures Told in Many Voices](https://arxiv.org/abs/2608.04111) (Tong Zhang, Zhiyuan Shi, Junhao Hu, Yun Peng, and Tao Xie, arXiv:2608.04111)

## Citation

```bibtex
@misc{zhang2026gebbench,
  title = {{GEB-Bench}: Abstract Structures Told in Many Voices},
  author = {Zhang, Tong and Shi, Zhiyuan and Hu, Junhao and Peng, Yun and Xie, Tao},
  year = {2026},
  eprint = {2608.04111},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  doi = {10.48550/arXiv.2608.04111},
  url = {https://arxiv.org/abs/2608.04111}
}
```

[BibTeX](citation.bib) | [CITATION.cff](CITATION.cff)
