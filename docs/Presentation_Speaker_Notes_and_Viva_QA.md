# End-to-End Presentation Speaker Notes & Viva Q&A Guide
**For:** `BLGM_Final_Project_Presentation_Condensed.pptx` (14 Slides)

---

## Slide 1 — Title Slide
* **What to say:**
  > "Good morning/afternoon. Our project is **Block-Local Guarded Token Merging with Latency-Aware Schedule Search for Efficient Vision Transformers**. Vision Transformers are accurate, but they process all 197 image tokens in every layer. We present **BLGM**—a training-free token-merging method—paired with a hardware-calibrated per-layer schedule search, evaluated with strict statistical controls."
* **Key points to highlight:** Training-free (no weight updates), frozen pretrained `DeiT-Tiny` (`timm 1.0.14`), ImageNet-1K evaluation.

---

## Slide 2 — From Exploration to a Method (Phases 1–6)
* **What to say:**
  > "This slide shows the empirical journey that led to BLGM. We started with **Phase 1** single-layer pruning and found strong depth asymmetry: early layers (L2–L4) collapse if pruned aggressively, while deep layers (L8–L12) are highly redundant. In **Phase 2**, progressive geometric pruning beat single-stage by **+5.5 pp** on 2,000 images (24/24 Holm-significant), while unfloored equal-drop collapsed when final tokens dropped to 1–4. In **Phase 3**, our sensitivity-chain pruning allocator gained only **+0.87 pp** over geometric (0/24 Holm-significant)—showing prune-only optimization had hit a ceiling. In **Phase 4**, we benchmarked against **ToMe (merging)** on 2,985 images: ToMe won **16/16** cells by **+9.2 to +18.6 pp** agreement, proving merging is far superior to pruning. **Phase 5** showed that naive heuristic tuning overfits (+14 images on calibration became −3 on dev). That directly motivated **BLGM + Schedule Search**."
* **What it signifies:** Every design choice in BLGM is backed by prior empirical failures rather than guesswork.

---

## Slide 3 — Problem Definition and Research Gap
* **Formula explained:**
  $$\min_{r}\; T(r) \quad \text{s.t.} \quad \mathcal{D}_{\text{KL}}\big(p_{\text{teacher}} \parallel p_{\text{merged}}(r)\big) \le \varepsilon$$
  * $r = (r_0, \dots, r_{L-1})$: vector of tokens merged per layer.
  * $T(r)$: **measured wall-clock latency** on the target device (not just FLOPs).
  * $\mathcal{D}_{\text{KL}}(p_{\text{teacher}} \parallel p_{\text{merged}}(r))$: KL divergence measuring how closely the compressed model's output probability distribution matches the unmerged teacher.
* **Three Gaps Addressed:**
  1. **Overhead gap:** ToMe scores every A token against every B token in all 12 layers $\rightarrow$ solved by **block-local matching + ranked reuse**.
  2. **Allocation gap:** Constant $r$ ignores layer depth and hardware latency cliffs $\rightarrow$ solved by **latency-aware schedule search**.
  3. **Protection gap:** Salient foreground tokens (lesions, objects) can be averaged into background $\rightarrow$ solved by the **$O(N \cdot d)$ CLS-attention guard**.

---

## Slide 4 — Related Work and Positioning
* **Table explained:**
  * **ToMe (ICLR 2023):** Training-free bipartite matching on keys, but global $O(N_A N_B d)$, constant $r$, no saliency guard.
  * **EViT-style (ICLR 2022):** Keeps top CLS-attended tokens and fuses the rest into one token; training-free adaptation trails ToMe in every cell.
  * **DiffRate (ICCV 2023):** Learns per-layer rates, but optimizes FLOPs budgets rather than measured hardware latency.
  * **Saliency-Driven Merging (2026):** Uses heuristic saliency rules without hardware-aware allocation.
* **What to say:** *"We benchmark directly against parity-verified official ToMe, EViT-style, DiffRate, and constant-$r$ BLGM."*

---

## Slide 5 — Framework: BLGM + Schedule Search
* **Diagram explained (Two-Stage Architecture):**
  * **Offline (once per model & device):** Measure hardware LUT ($T_{\text{block}}(N)$, $T_{\text{merge}}(N, r)$) $\rightarrow$ run prefix-cached marginal search on 96 `search` images $\rightarrow$ output fixed schedule $r^* = (r_0, \dots, r_{11})$.
  * **Online (every inference, zero search cost):** In each block $l$, run MHSA (with proportional attention $\log s$), apply BLGM merge ($r_l$) using local matching + CLS guard + ranked reuse, run MLP on $N_l - r_l$ tokens, and read `[CLS]` at the head.
* **What it signifies:** Zero offline search overhead leaks into deployment inference.

---

## Slide 6 — BLGM 1: Block-Local Matching
* **Formula explained:**
  $$\text{block\_id}(r, c) = \left\lfloor \frac{r}{w} \right\rfloor \cdot \left\lceil \frac{S}{w} \right\rceil + \left\lfloor \frac{c}{w} \right\rfloor, \qquad \text{block\_id}(\text{[CLS]}) = -1$$
  * On a $14 \times 14$ patch grid ($S = 14$), `window` $w = 7$ creates $2 \times 2 = 4$ spatial blocks of $7 \times 7$ tokens each.
  * An `A` token only matches `B` tokens with the same `block_id` via grouped batched `bmm`, cutting matching complexity from $\mathcal{O}(N_A N_B d)$ to $\mathcal{O}(N_A w^2 d / 2)$.
  * If no local `B` exists, it falls back globally with a `-2.0` score penalty (or skips).
* **Table explained (`Window ablation, n = 500`):**
  * `w = 2`: **88,033** global fallbacks, `68.05%` mean top-1 (blocks of 4 tokens run out of `B` hosts immediately).
  * `w = 4`: **9,176** fallbacks, `68.40%` mean top-1.
  * `w = 7`: only **90.5** fallbacks, `68.40%` mean top-1 (`65.2%` at $r=16$ vs. ToMe `68.4%`).
* **What it signifies:** $w = 7$ eliminates almost all fallbacks while enforcing spatial locality, though local-only matching still needs the guard and reuse at high $r$.

---

## Slide 7 — BLGM 2: $O(N \cdot d)$ CLS-Attention Guard
* **Formula explained:**
  $$a_{\text{cls}} = \frac{1}{H}\sum_{h=1}^H \text{softmax}\!\left(\frac{q_{\text{cls}, h} K_h^\top}{\sqrt{d}} + \log s^\top\right)_{1:}, \qquad P = \lceil p \cdot N_{\text{patch}} \rceil, \qquad r_{\text{eff}} = \min(r_l, N_A - P)$$
  * Only the single `[CLS]` query row $q_{\text{cls}}$ is multiplied by $K^\top$ ($\mathcal{O}(N \cdot d)$), so we **never materialize the full $N \times N$ attention matrix** (compatible with FlashAttention / PyTorch SDPA).
  * Top-$P$ tokens by $a_{\text{cls}}$ (per sample, fixed count so batch shapes stay rectangular) cannot be merged as sources or destinations.
* **Figure explained (`pcam_overlay.png`):**
  * Shows real PatchCamelyon tumor patches with the top-10% CLS-guarded tokens highlighted in green—demonstrating how the guard preserves dense tumor/nuclei clusters while uniform stroma/background merges.
* **Evidence callout:** On ImageNet ($n=500$), `E3` ($p=0.1$) gets **`69.65%`** mean top-1 vs. **`69.15%`** for random protection of equal size (+0.50 pp, within ±3–4 pp noise—promising, not yet conclusive).

---

## Slide 8 — BLGM 3: Ranked Cross-Layer Reuse
* **Diagram & Metrics explained:**
  * On **refresh layers** (e.g., L3, L6), BLGM scores, ranks, and caches unmerged candidates `(tid_src, tid_dst, score)`. On **reuse layers** (e.g., L4, L5), roles stay fixed, persistent `tid`s map to current indices in $\mathcal{O}(N)$, and the next $k-1$ layers pop/rescore from the cache.
  * **Why rank, not pairs:** Exact top-$r$ pair IoU between consecutive layers is only **`0.021–0.055`**, so reusing fixed pairs fails. However, **Spearman rank correlation** of surviving pairs rises from `0.32–0.48` (layers 0–3) to **`0.58–0.64`** (layers 7–11).
  * **Impact:** Cuts matching MFLOPs by **`-48%` to `-64%`** (`k=2 / 3` cached).

---

## Slide 9 — Schedule Search: Greedy + Relocation
* **5-Step Pipeline explained:**
  1. **Prefix cache:** Cache hidden states + `BLGMState` at every block input; resuming from block $l$ matches full forward within `< 1e-5`.
  2. **Evaluate candidates:** Try $r_l + \Delta$ ($\Delta = 2$) on 96 `search` images using the real patched model (`realized_r`).
  3. **Marginal selection:** Maximize $\Delta T / \max(\Delta \text{KL}, 10^{-6})$ using the measured LUT (whose MAPE dropped from `39.5%` to **`2.60%`** after fitting per-layer overhead, capturing the CPU tile cliff at $N = 191$).
  4. **Trajectory:** 110 usable schedules generated in `1,745 s` on CPU.
  5. **Relocation (`local_search.py`):** Refines schedules with `add`, `remove`, and `shift(j → i)` moves in `joint`, `budget` (cost $\le C_{\text{ToMe}}$), or `accuracy` ($\text{KL} \le \text{KL}_{\text{ToMe}}$) modes.

---

## Slide 10 — Results I: Merging Dominates Pruning
* **Table explained (`P4-CONFIRM`, $n = 2,985$, 995 classes, unpruned Top-1 = `69.89%`):**
  * Across every compute budget (B40–B70), ToMe beats Geometric pruning and the Phase 3 allocator on both agreement and Top-1 (e.g., B40: `59.26%` vs. `47.14%` Top-1; B70: `69.65%` vs. `65.76%`).
* **Callouts:** ToMe wins **16/16** agreement cells (+9.2 to +18.6 pp) and **16/16** Top-1 cells (+3.4 to +12.9 pp), whereas Phase 3's pruning allocator only gained +0.87 pp (0/24 Holm-significant).

---

## Slide 11 — Results II: BLGM Component Sweeps
* **Table & Chart explained (`DeiT-Tiny`, $n = 500$, $r \in \{4, 8, 12, 16\}$):**
  * `B0` Unmerged: `70.80%` | `ToMe`: `69.15%` (`68.4%` at $r=16$).
  * `E1` Local-only ($w=7$): `68.40%` (`65.2%` at $r=16$) — locality alone hurts at high compression.
  * `E2` + Reuse (`k=2, rescore`): **`69.55%`** (`68.4%` at $r=16$), cutting matching MFLOPs from `1.296` to `0.697`.
  * `E3` + CLS Guard ($p=0.1$): **`69.65%`** mean (highest).
  * `C1` Random pairing collapses to **`40.0%`** at $r=16$ (`58.35%` mean), proving similarity matching is essential; `C2` Random protection gets `69.15%` (same as ToMe).
  * *(Note: the chart y-axis starts at 64% to clearly show differences between 65% and 71%.)*

---

## Slide 12 — Results III: Latency-Aware Schedule
* **Table explained (`dev` $n = 250$, CPU `fp32`, `bs = 16`, interleaved):**
  * **`r = 8` matched accuracy (`S1 = [0,0,4,0,20,0,34,22,46,27,16,0]`):** **`70.0%`** vs. ToMe **`70.4%`** (`-0.4 pp`, 95% CI `[-2.8, +2.0]`, McNemar `p = 1.000` — statistical parity), using **5.2% fewer GFLOPs** (`0.903` vs. `0.953`) and **`320.5` vs. `347.0 ms`** (~7.6% faster in that interleaved run, and ~30% faster than constant-$r$ BLGM `S5`).
  * **`r = 12` matched accuracy:** `70.0%` vs. `70.4%`, but `0.869` vs. `0.812` GFLOPs (stalled above ToMe's cost).
  * **`r = 16` matched accuracy:** `+4.0 pp` (`71.6%` vs. `67.6%`) came from using **+63% more compute** (`1.101` vs. `0.677` GFLOPs), so we explicitly **do not claim** it as a like-for-like win.

---

## Slide 13 — Conclusion and Future Directions
* **Conclusions:**
  1. Merging decisively beats pruning (`16/16` cells, $n=2,985$).
  2. BLGM generalizes ToMe (`6.6e-7` parity) and cuts matching MFLOPs by 48–64% at ToMe-level accuracy.
  3. Latency-aware schedule search matches ToMe at `r = 8` with 5.2% fewer GFLOPs and skips merging in 5/12 layers.
* **Future Directions:**
  * Run **relocation & fixed-budget search** (`local_search.py`) + **GPU (`fp16`) LUT & full ImageNet-1K** using the prepared Colab notebook (`BLGM_Final_Colab.ipynb`).
  * Scale domain validation on **PatchCamelyon** (histopathology) and **PlantVillage** (edge crop disease).

---

## Slide 14 — Thank You
* Close cleanly and invite questions.

---

## Top Probable Viva / Professor Questions & Crisp Answers

1. **Q: Why did you optimize KL divergence to the teacher instead of ground-truth cross-entropy during schedule search?**
   * **A:** Using KL divergence against the unmerged teacher requires **no ground-truth labels** (works on unlabeled calibration images) and measures full output-distribution preservation rather than just hard top-1 flips, giving a smooth, dense signal for marginal greedy steps.

2. **Q: Why did `S1` stall at `0.869` GFLOPs and fail to reach ToMe's cost at `r=12` (`0.812`) and `r=16` (`0.677`)?**
   * **A:** Because add-only greedy search prioritizes late layers (L6–L10) where $\Delta\text{KL}$ is tiny, hitting our `min_tokens = 25` floor before removing enough tokens in early layers. Once `N_end` hits 25, adding early merges without removing late merges is blocked. That is exactly why we implemented **relocation local search** (`shift(j → i)` moves + `--mode budget`) in `local_search.py`.

3. **Q: Why does `E1` (block-local matching) drop to `65.2%` at `r=16` while ToMe gets `68.4%`?**
   * **A:** At aggressive merge rates ($r=16$), forcing pairs to stay inside $7 \times 7$ blocks limits partner choices once local blocks become homogeneous or imbalanced, forcing suboptimal merges. Adding **ranked reuse (`rescore`)** and the **CLS guard (`E3`)** recovers accuracy (`67.8%–68.4%`).

4. **Q: How is your CLS guard compatible with FlashAttention / SDPA if it uses CLS attention?**
   * **A:** FlashAttention avoids materializing the $N \times N$ matrix. Our guard only computes the single `[CLS]` query row $q_{\text{cls}} K^\top$—an $\mathcal{O}(N \cdot d)$ vector-matrix product—so the $N \times N$ attention matrix is never stored.

5. **Q: In Slide 12, why did `r=8` matched accuracy run at `320.5 ms` while `r=8` matched cost (the same schedule) ran at `694.9 ms`?**
   * **A:** Those two entries were measured in different sequential rounds on a shared CPU subject to thermal throttling and OS background load—which is why we report interleaved per-round comparisons (`320.5 vs 347.0 ms` and `694.9 vs 727.1 ms`) and mark CPU wall-clock speedups as **inconclusive** until verified on a dedicated GPU.

6. **Q: Does `r = 8` in `S1_matched_acc_r8` mean your schedule merges 8 tokens per layer?**
   * **A:** No—`r = 8` is only the **ToMe baseline** we compare against (`[8, 8, ..., 8]`, ending at 101 tokens). Our learned schedule is `[0, 0, 4, 0, 20, 0, 34, 22, 46, 27, 16, 0]`, which skips 5 layers completely (`0` merges) and ends at 28 tokens with 5.2% fewer GFLOPs.

7. **Q: What is the runtime overhead of searching the schedule?**
   * **A:** Search runs **offline once** per `(model, device)` pair (`1,745 s` on CPU for 110 points on 96 images, accelerated by prefix caching). At deployment/inference time, the search cost is **zero**—the model just executes the fixed 12-integer list.
