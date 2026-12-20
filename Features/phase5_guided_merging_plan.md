# Phase 5 — Pre-specified plan: sensitivity- and attention-guided token merging vs equal-effort ToMe

**Status: PROPOSAL FOR APPROVAL. Nothing in this plan has been run or implemented. No new images have been loaded.**
Written for: the project owner, to approve, edit or reject before any work starts. Every "decision rule" below is meant to be frozen *before* the data that it governs is looked at.

---

## 1. Why this phase, and what it is *not*

**Context (Phase 4 result).** On frozen DeiT-Tiny at matched analytic FLOPs, ToMe (token *merging*) beat our Phase 3 pruning-only schedules in all 16 primary cells (+9.2 to +18.6 pp agreement), and our sensitivity-based pruning allocator showed no consistent advantage over the geometric schedule (1/24 Holm-significant). ToMe was tuned only over a small family `(r, inflection)`.

**Goal.** Test whether two training-free modifications of merging can give a *modest but real* improvement over an **equally tuned** ToMe:
- **V1 — sensitivity-guided per-layer merge schedule** (reuse the Phase 3 idea, with merging instead of pruning).
- **V2 — attention-guided merging** (protect high-[CLS]-attention tokens from being merged; optionally weight the merged average by [CLS] attention).
- **V3 — V1 + V2 combined**, run **only if** both pass the development rule in §8.

**What this phase is not.**
- Not a search for any positive result on the final test data. A null or negative result is an acceptable, reportable outcome.
- Not a novelty claim. Related variants may already exist in the literature (see Gate 0). No claim of novelty is made unless a literature check supports it *and* the confirmatory result is Holm-significant.
- Not a latency study. Analytic FLOPs are the compute measure; latency stays separate and descriptive (§10).
- Not training or fine-tuning. The model stays frozen.

## 2. Research questions and hypotheses (fixed now)

| ID | Hypothesis (agreement with unpruned model, variant − equal-effort ToMe) | Primary budgets |
|---|---|---|
| **H1** | V1 (per-layer merge schedule chosen by sensitivity) has higher agreement than equal-effort ToMe at matched FLOPs. | B40, B50 |
| **H2** | V2 (attention-guided merging) has higher agreement than ToMe at *identical* realized token counts. | B40, B50 |
| **H3** | V3 (combined) beats ToMe, and is at least as good as the better of V1/V2. *(Only tested if triggered.)* | B40, B50 |
| **H4 (guard)** | No variant is meaningfully worse than ToMe at B60/B70 (non-inferiority margin 1.0 pp). | B60, B70 |

Rationale for B40/B50 as primary: ToMe has most headroom there (Phase 4 agreement 72.6 % / 83.0 %), whereas at B60/B70 it is already 90.6 % / 94.7 %. B60/B70 are reported but cannot "rescue" a failed primary result.

## 3. Data: three new, disjoint splits (nothing reused)

**Pool.** ImageNet-val rows never used in Phases 1–4: all rows except the 4,230 used in Phases 1–3, **P4-DEV (1,990)** and **P4-CONFIRM (2,985)**. Classes 0–4 are excluded as before (no unused rows), so 995 classes. Each class retains at most ~41 unused rows (roughly 40,800 rows in total; the exact count is computed by the split script and recorded).

| Split | Design | n | Seed | Purpose |
|---|---|---|---|---|
| **P5-CAL** | 1 image/class × 995 classes | 995 | 5101 | sensitivity tables, tuning of every method |
| **P5-DEV** | 2 images/class × 995 classes | 1,990 | 5202 | pick which variants advance; freeze decisions |
| **P5-CONFIRM** | 5 images/class × 995 classes | 4,975 | 5303 | **single** confirmatory run |
| reserve | the remainder | — | — | untouched; used only if an implementation (not result) error forces a rerun |

- Disjointness from each other **and** from all 9,205 earlier images is asserted by source row and by image hash, and the manifests are SHA-256-hashed and frozen before any model run.
- **Why a larger confirmatory set (4,975 vs 2,985):** the paired CI half-width for an agreement difference shrinks to roughly ±1.2 pp (about ±1.5 pp at n = 2,985, scaling with 1/√n). The minimum detectable effect will be **computed from the P5-DEV discordant-pair rate and written into the freeze**; the working assumption (to be checked, not relied on) is ≈1.3 pp at 80 % power before Holm. Effects below this size cannot be confirmed with this design and will be reported as inconclusive, not as "no effect".
- Class-balanced, not the natural ImageNet distribution (stated in every report).

## 4. Methods (exact definitions)

All methods use the Phase 4 engine (explicit-attention DeiT-Tiny blocks), merge **inside each block after attention** as ToMe does, never merge the [CLS] token, merge at most 50 % of non-protected tokens per layer, use size-weighted averaging and proportional attention.

### V0 — ToMe, equal-effort tuned (the comparator)
`(r, inflection)` family as in Phase 4, re-tuned on P5-CAL under the same compute allowance as the new variants (§6). Two reference points are also reported: **V0b** constant-*r* ToMe (inflection 0) and **V0-P4**, ToMe exactly as frozen in Phase 4 (secondary context only, since it was tuned on a different split).

### V1 — Sensitivity-guided per-layer merge schedule
A vector `r = (r_1,…,r_12)`, each `r_l` a non-negative integer, subject to the 50 % rule and realized-count feasibility.
1. **Sensitivity tables (label-free, P5-CAL):** `D(l, r)` = mean KL(p_full ‖ p_{merge only at layer l with r}); consecutive-layer interaction table `D2` for adjacent-layer pairs, as in Phase 3's chain model. Table grids and interpolation are fixed in the freeze before any run.
2. **Chain proxy:** `L̂(r) = Σ_l D(l, r_l) + Σ_l [interaction corrections]` (same first-order Markov form as Phase 3).
3. **Exact constrained search:** minimise `L̂` over all feasible integer vectors whose analytic FLOPs lie in `[B − 1 pp, B + 1 pp]`; the lower-FLOPs vector wins near-ties.
4. **Verification:** the M = 8 best, diverse (L∞ distance ≥ 2) candidates are run on P5-CAL; the best true agreement is chosen (ties → smaller FLOPs, then lower `L̂`).
5. The Phase 3 lesson applies: the proxy ranked coarse differences well but fine ones poorly (within-cell Spearman ≈ 0.53), so verification is mandatory, not optional.

### V2 — Attention-guided merging (identical token counts to ToMe)
At each layer, using that layer's head-averaged [CLS]→patch attention `a_i`:
- **Protection (π):** the top-π fraction of patch tokens by `a_i` cannot be a merge *source*. π ∈ {0, 0.1, 0.2, 0.3}.
- **Weighted merge (γ):** merged value = Σ_i (s_i · a_i^γ · x_i) / Σ_i (s_i · a_i^γ), with `s_i` the token size; sizes still accumulate as plain sums. γ ∈ {0, 0.5, 1}.
- `(π, γ) = (0, 0)` **must reproduce ToMe bit-exactly** (unit test). Because protection and weighting do not change which counts survive, V2 at the same `(r, inflection)` has the **same realized token counts and analytic FLOPs as ToMe**; the comparison isolates merge quality.

### V3 — Combined (conditional)
V1's per-layer schedule with V2's best `(π, γ)`, re-verified on P5-CAL. Run only if V1 **and** V2 each pass §8.

### Reference (continuity, secondary)
Phase 3 geometric prune-only schedule, regenerated on the new splits, to relate Phase 5 to Phase 4.

## 5. Budgets and FLOPs matching
- Budgets B40/B50/B60/B70 = 40/50/60/70 % of the unpruned analytic FLOPs; a configuration is feasible if its realized FLOPs are within ±1 pp.
- **Comparability rule (primary claims):** a variant's confirmatory FLOPs must not exceed equal-effort ToMe's by more than 0.5 pp. If it does, the comparison is flagged and **cannot support a positive claim** (the difference could be bought with extra compute). V2 satisfies this by construction.
- FLOPs are computed from realized token counts per block. Auxiliary costs (matching, attention-based scoring, sensitivity tables) are **counted separately**, never inside model FLOPs.

## 6. Equal-effort tuning rule (the key fairness fix)
Each method (V0, V1, V2, and V3 if triggered) gets the **same allowance on P5-CAL: at most 400 full evaluations** (one evaluation = one forward pass over all 995 images for one candidate).
- V0: the full ToMe grid for the budget (≤ 360 points: *r* 1..40 × inflection {−1, −0.75, −0.5, −0.25, 0, 0.25, 0.5, 0.75, 1}); the feasible subset is evaluated exhaustively.
- V1: sensitivity-table runs **plus** verification runs, counted against the same 400.
- V2: the 12 `(π, γ)` combinations applied to V0's top-5 candidates per budget (60 runs per budget).
The number of evaluations and CPU minutes actually used by each method are logged and reported. Selection uses the Phase 4 rule: maximum agreement count; near-ties (≤ 3 images of 995 → recalibrated threshold recorded in the freeze) broken by smaller FLOPs gap, then simpler parameters, then generation order.

## 7. Gates (stop for review at each)
| Gate | Content | Exit criteria |
|---|---|---|
| **0** | Literature/novelty check of V1 and V2 (and obvious relatives, e.g. importance-aware or energy-based merging variants) with sources; build the three splits; hash manifests; disjointness checks. | Written related-work note; split manifests frozen. **No model run.** |
| **1** | Implement V1, V2 on the Phase 4 engine; tests. **Per-layer-*r* parity of our ToMe against the official code** (isolated environment, as in Phase 4) must pass before V1 is built on it. | Tests pass; `(0,0)` reproduces ToMe bit-exactly; V2 token counts equal ToMe's; all counts/sizes sum correctly. |
| **2** | Calibration on **P5-CAL only**: tables, tuning for every method under §6, logs. | Candidates and selection logs delivered. |
| **3** | **P5-DEV:** evaluate the tuned candidates once each; apply the §8 advance rule; freeze final configs and the analysis script; validate the analysis pipeline on P5-DEV (independent recomputation, reproducibility). | Freeze file + hashes; preflight passes. |
| **4** | **Single P5-CONFIRM run** with the frozen configs and the frozen analysis (§9). | Marker `completed`, hashes re-verified. |
| **5** | Final report, claims matrix, limitations (§12). | Evidence-based readiness assessment before any paper. |

## 8. Development advance rule (evaluated on P5-DEV, never on P5-CONFIRM)
A variant advances to confirmation only if, on **P5-DEV** against equal-effort ToMe at the same budget:
1. its agreement point estimate is higher by **≥ 0.5 pp** at **at least one** of B40/B50, **and**
2. it is not lower by more than **0.5 pp** at the other primary budget or at B60/B70, **and**
3. the FLOPs comparability rule (§5) holds.
If a variant does not advance, it is reported as "did not advance" with its dev numbers; it is **not** run on P5-CONFIRM. If neither V1 nor V2 advances, the phase ends with a negative result and V3 is not run.

## 9. Confirmatory analysis (frozen before the run)
- **Primary family (agreement, variant − equal-effort ToMe):** cells = {advancing variants} × {B40, B50}; paired bootstrap (10,000 resamples, seed 42), exact McNemar, **Holm over the declared cells** (2–6 cells, count recorded in the freeze).
- **Success tiers (declared now):**
  - *Positive:* ≥ 1 primary cell Holm-significant in favour of the variant, **and** no primary cell Holm-significantly in favour of ToMe.
  - *Suggestive only:* all primary point estimates positive, none significant.
  - *Null / negative:* otherwise.
- **Guard family (H4):** B60/B70 non-inferiority at −1.0 pp margin (lower bound of the paired CI).
- **Separate families (never combined with agreement):** ground-truth top-1; secondary comparisons against V0b, V0-P4 and the geometric reference; exploratory per-layer diagnostics. Each is its own Holm family.
- Reported separately: agreement, top-1, realized analytic FLOPs, auxiliary cost, offline tuning cost, latency (§10). Wilson intervals for each metric.

## 10. Latency and overhead (descriptive only)
Latency is measured on P5-DEV only, CPU, with repeated interleaved runs against the unpruned reference, and reported as descriptive ratios. **No latency ranking or speed claim is made from it** (Phase 4 showed ToMe slower than unpruned at B60/B70 in this engine). A real speed claim would require a separate controlled latency study (and ideally a GPU), which is outside this plan.

## 11. Integrity rules (lessons from the Phase 4 incident)
1. **No test or script may call the confirmatory loader against real data paths.** Guard tests run only against temporary directories (`monkeypatch`), and the loader verifies the frozen-config bytes and hashes before decoding anything.
2. P5-CONFIRM images are decoded **only** inside the single frozen run, which writes its `started` marker first and `completed`/`failed` last. A failure is preserved, not rerun, unless the cause is an implementation error documented in an amendment.
3. No tuning, candidate substitution, threshold change or exploratory analysis on P5-CONFIRM. The analysis script, configs and manifests are hash-frozen first.
4. All deviations go in an append-only `protocol_amendments.md`.
5. Phase 1–4 files, outputs, hashes and conclusions are preserved; Phase 5 writes to its own folder. Nothing is committed to Git unless explicitly requested.
6. The 4,975 P5-CONFIRM images are used once; the split is "spent" afterwards.

## 12. Anticipated limitations (to be restated in the report)
DeiT-Tiny only; training-free; class-balanced 995-class subset; analytic FLOPs only; CPU only; the sensitivity proxy is weak within a budget; V2 relatives may exist in the literature; the detectable effect size (~1.3 pp) may exceed the true effect, in which case the result is inconclusive.

## 13. Honest expectations (not commitments)
- V2 changes only *which* tokens are merged and how they are averaged, at identical FLOPs, so a small gain at B40/B50 is plausible but may be below the detectable size.
- V1's room is largest at B40; Phase 3's pruning analogue gave only +0.6–0.9 pp, so I would not expect a large gain.
- My rough prior is that a Holm-significant win is **less likely than not** (well under even odds); a null result is the single most likely outcome. The design is built so that either outcome is informative and honest.

## 14. Deliverables
`results/phase5_guided_merging/` containing: split manifests + hashes; related-work note; implementation notes; tuning logs with evaluation counts; dev results and the advance decision; frozen config + analysis freeze; per-image confirmatory arrays; confirmatory analysis; final report; claims matrix; amendments log. Code under `src/phase5/`, `scripts/phase5_*.py`, tests under `tests/phase5/`.

## 15. Compute estimate (unmeasured; to be replaced by measurements)
Phase 4's confirmatory run (all methods and comparators, 2,985 images) took about 6,250 s on 4 CPU threads. Phase 5's confirmatory run is smaller in methods but larger in images (4,975); expect roughly 1–2 hours. Calibration (up to 400 evaluations × 995 images × 3–4 methods × 4 budgets) is the dominant cost and may take 1–2 days of CPU; the exact figure will be measured in a dry run on a handful of images before Gate 2.

## 16. Decisions needed from you before Gate 0
1. Confirm scope: **DeiT-Tiny only** (DeiT-Small left as a possible later phase).
2. Confirm split sizes (995 / 1,990 / 4,975) or choose others.
3. Confirm that **V3 stays conditional** (run only if V1 and V2 both pass the dev rule).
4. Approve a web-based literature check at Gate 0 to label V1/V2 relatives.
5. Approve or change the 0.5 pp advance threshold and the 400-evaluation allowance.
