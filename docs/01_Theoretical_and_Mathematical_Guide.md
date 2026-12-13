# Complete Theoretical & Mathematical Guide: From Layer-Wise Token Pruning to BLGM and Latency-Aware Schedule Search

**Project Scope:** Training-free token reduction in frozen Vision Transformers (ViTs / DeiT), spanning exploratory Phases 1–5, **Block-Local Guarded Token Merging (BLGM)**, **Latency-Aware Merge Schedule Search**, and domain applications in **Histopathology** and **Edge Crop Disease Detection**.

---

## 1. Foundational Problem Formulation

### 1.1 Vision Transformer Architecture & Compute Scaling
A standard Vision Transformer (e.g., `deit_tiny_patch16_224`) partitions an input image $\mathbf{I} \in \mathbb{R}^{3 \times H_{\text{img}} \times W_{\text{img}}}$ ($224 \times 224$) into $N = (224/16)^2 = 196$ non-overlapping patch embeddings, prepends a learnable classification token `[CLS]`, and adds positional embeddings, yielding an initial sequence of $T_0 = 1 + N = 197$ tokens in $\mathbb{R}^{T_0 \times D}$ ($D = 192$, $H = 3$ attention heads, head dimension $d = D/H = 64$, $L = 12$ transformer blocks).

Each transformer block $l \in \{0, \dots, L-1\}$ applies Multi-Head Self-Attention (MHSA) followed by a 2-layer MLP (expansion ratio $m = 4$):
$$\mathbf{x}'_l = \mathbf{x}_l + \text{DropPath}\big(\text{ls}_1(\text{MHSA}(\text{LN}_1(\mathbf{x}_l)))\big), \qquad \mathbf{x}_{l+1} = \mathbf{x}'_l + \text{DropPath}\big(\text{ls}_2(\text{MLP}(\text{LN}_2(\mathbf{x}'_l)))\big)$$

For a sequence of $T$ tokens entering a block, the theoretical floating-point operations (2×MACs convention) are:
$$\text{FLOPs}_{\text{block}}(T) = \underbrace{2\,T\,(4D^2 + 2mD^2)}_{\text{QKV, Proj, and MLP (linear in } T)} + \underbrace{4\,T^2 D}_{\text{QK}^\top \text{ and } \mathbf{A}\mathbf{V} \text{ (quadratic in } T)}$$
(In the MACs convention used by `fvcore` and `scripts/flops.py`, $\text{MACs}_{\text{block}}(T) = \frac{1}{2}\text{FLOPs}_{\text{block}}(T)$.)

Because every token removed or merged before block $l$ reduces the token count $T_j$ for **all subsequent blocks** $j \ge l$, total model compute scales roughly as $\sum_{l=0}^{L-1} \text{FLOPs}_{\text{block}}(T_l)$ plus fixed patch-embedding and classification-head costs.

### 1.2 Research Integrity & Metric Separation
Throughout all phases, four distinct quantities are **never conflated**:
1. **Prediction Agreement ($A$):** $\frac{1}{M}\sum_{m=1}^M \mathbf{1}\big[\arg\max p_{\text{orig}}^{(m)} = \arg\max p_{\text{reduced}}^{(m)}\big]$ — measures *behavioural preservation* relative to the unreduced teacher.
2. **Task Accuracy (Top-1 / ROC-AUC / Sensitivity):** Performance against ground-truth labels.
3. **Analytic Compute ($\hat{C}$ / GFLOPs):** Formulaic operation count from realized token counts $T_0, \dots, T_{L-1}$.
4. **Empirical Wall-Clock Latency ($T_{\text{meas}}$):** Measured runtime on target hardware (CPU or GPU). FLOPs reductions do not automatically yield wall-clock speedups due to memory bandwidth, kernel launch/Python overhead, and hardware tile-size cliffs.

---

## 2. Phase 1: Layer-Wise Information Dynamics (Single-Layer Pruning)

### 2.1 Research Question & Methodology
Phase 1 asked: *Does visual token task sensitivity vary systematically with transformer depth $l$, and what is the marginal performance gained per unit of compute ($\Delta P_l / \Delta C_l$)?*

At a single layer $l \in \{2, 4, 6, 8, 10, 12\}$, all $1+N$ tokens are processed through blocks $1 \dots l$. Patch tokens $t_1, \dots, t_N$ are scored by an importance function $S_l(t_i)$, the top-$k$ patch tokens ($k \in \{12.5\%, \dots, 100\%\}$ of $N$) are kept in their original spatial order alongside `[CLS]`, and blocks $l+1 \dots L$ process the shortened sequence of length $1+k$.

### 2.2 Mathematical Formulations
* **Token Importance Scorers:**
  * *Random Calibration:* $S_l(t_i) \sim \text{Uniform}(0, 1)$.
  * *CLS-Attention Saliency:* $S_l(t_i) = \frac{1}{H}\sum_{h=1}^H \mathbf{A}^{(l)}_{h, \text{cls}, i}$.
  * *Prediction-KL (Approximate Gradient Saliency):* $S_l(t_i) = \big\| t_i \odot \nabla_{t_i} \mathcal{L}_{\text{orig}} \big\|_2$ (a first-order gradient×activation sensitivity proxy, requiring a backward pass).
* **Confidence Retention & Distributional Drift:**
  $$\text{CR}_l(k) = \frac{1}{M}\sum_{m=1}^M \frac{p^{(m)}_{\text{comp}}(y_{\text{orig}})}{p^{(m)}_{\text{orig}}(y_{\text{orig}}) + \epsilon}, \qquad \mathcal{D}_{\text{KL}}(p_{\text{orig}} \parallel p_{\text{comp}})$$
* **Analytic Compute & Marginal Efficiency:**
  $$C_l(k) = C_{\text{embed}} + \sum_{j=1}^l \text{FLOPs}_{\text{block}}(1+N) + \sum_{j=l+1}^L \text{FLOPs}_{\text{block}}(1+k) + C_{\text{head}}, \qquad \frac{\Delta P_l}{\Delta C_l} = \frac{P_l(k_{j+1}) - P_l(k_j)}{\hat{C}_l(k_{j+1}) - \hat{C}_l(k_j)}$$

### 2.3 Findings & How They Informed Phase 2
* **Depth asymmetry:** Late layers ($l \ge 8$) tolerated aggressive pruning (~94%+ agreement at 12.5% tokens), whereas early layers ($l=2, 4$) were highly sensitive.
* **Diminishing marginal returns:** $\Delta P / \Delta C$ dropped sharply with depth and above 50% retention in late layers.
* **Scorer & hardware lessons:** `CLS-attention` was no better than random at layer 2, `Prediction-KL (approx)` was strongest but required a slow backward pass, and CPU latency fell less than analytic FLOPs.
* **Transition to Phase 2:** Because early layers need many tokens while late layers need very few, pruning *gradually across multiple stages* should outperform a single-layer cut at equal FLOPs.

---

## 3. Phase 2: Progressive Multi-Stage Pruning & Trajectory Isolation

### 3.1 Methodology & Schedule Families
Phase 2 generalized pruning to a single forward pass with a retention schedule $\{(l_j, K_j)\}_{j=1}^S$, keeping $K_j$ patch tokens after block $l_j$. All comparisons were **matched on analytic FLOPs** (within $\pm 1\text{–}2\text{ pp}$ of a single-stage anchor) prior to seeing accuracy, and evaluated across five controlled studies (including 2,000 class-diverse ImageNet images across 1,000 classes).

* **Geometric Schedule:** $K_j = \text{round}(N \cdot \rho^j)$, with decay ratio $\rho \in (0, 1)$ solved via binary search to match target FLOPs.
* **Equal-Drop Schedule:** $K_j = N - j \cdot D$, and **Floored Equal-Drop:** $K_j = \max(F, N - j \cdot D)$ with final-token floor $F \in \{8, 16, 24, 32\}$.
* **Statistical Protocol:** Wilson 95% confidence intervals for single proportions; 10,000-resample paired bootstrap CIs and exact two-sided McNemar tests for paired differences; Holm-Bonferroni correction within pre-specified test families.

### 3.2 Findings & How They Informed Phase 3
* **Geometric vs. equal-drop:** Geometric multi-stage pruning beat single-stage pruning (+5.5 pp mean, 24/24 Holm-significant on 2,000 images), whereas unconstrained equal-drop *lost* −4.1 pp and collapsed (as low as ~8% agreement) whenever the final stage left only 1–4 tokens.
* **Token floor & trajectory isolation:** Enforcing a floor $F \in \{8, 16, 24, 32\}$ rescued equal-drop (+28 pp mean), and trajectory-isolation controls (same $K_{\text{final}}$, varying intermediate $K_j$) showed that intermediate token counts matter at tight budgets (40–50% FLOPs) but barely matter at loose budgets (60–70%).
* **Scorer caveat:** A later check on 2,000 images showed `CLS-attention` at layer 2 performed *worse* than random (by 1.5–4.9 pp), proving that Phase 2 gains were relative to a weak early-layer scorer.
* **Transition to Phase 3:** Rather than relying on a fixed geometric $\rho$, could we *measure* layer-wise sensitivity to allocate token counts $K_1 > K_2 > K_3 \ge F$ optimally for any FLOPs budget?

---

## 4. Phase 3: Budget-Aware Token Allocation (`LS-Chain + verify`)

### 4.1 Methodology & Mathematical Formulation
Using 500 unlabeled calibration images, Phase 3 measured:
1. Single-stage KL damage $D(a, k) = \mathbb{E}\big[\mathcal{D}_{\text{KL}}(p_{\text{orig}} \parallel p_{\{a:k\}})\big]$
2. Two-stage conditional KL damage $D2(l_{j-1}, K_{j-1}; l_j, K_j)$

It then scored any candidate 3-stage schedule $K = (K_1, K_2, K_3)$ with a first-order Markov chain surrogate:
$$\hat{L}(K) = D(l_1, K_1) + \sum_{j=2}^{S} \Big[ D2(l_{j-1}, K_{j-1}; l_j, K_j) - D(l_{j-1}, K_{j-1}) \Big]$$
An exact search enumerated all integer schedules $K_1 > K_2 > K_3 \ge F$ whose FLOPs did not exceed the matching geometric baseline (within 1 pp below), and verified the top-8 distinct candidates on the 500 calibration images before freezing schedules for validation (1,500 images) and a single fresh confirmatory run (2,000 images).

### 4.2 Findings & How They Informed Phase 4
* **Null superiority over geometric:** On 2,000 fresh confirmatory images, `LS-Chain + verify` gained +0.87 pp mean agreement over geometric (18 positive, 6 negative), with **0/24 Holm-significant** (best $p = 0.06$). It clearly beat single-stage (+4.4 pp) and floored equal-drop (+2.33 pp).
* **Transition to Phase 4:** Optimizing *prune-only* schedules yielded diminishing returns against a simple geometric rule. Phase 4 therefore benchmarked our prune-only pipeline against published training-free **token-merging** and adaptive methods.

---

## 5. Phase 4: Confirmatory Benchmark Against Published Methods

### 5.1 Methodology & Token Merging (ToMe) Mathematics
Under a frozen protocol (`P4-DEV` $n=1,990$ for selection; `P4-CONFIRM` $n=2,985$ across 995 classes for a single confirmatory run), Phase 4 compared our Phase 3 schedules against **ToMe** (faithful parity-verified adaptation), **EViT-style** (training-free reproduction-inspired baseline), and **DiffRate** (released rates on a separate native-budget track).

In each transformer block (between MHSA and MLP), **ToMe** performs:
1. **Bipartite Split:** Partition tokens into alternating sets $A$ (even positions) and $B$ (odd positions), keeping `[CLS]` protected.
2. **Cosine Similarity:** Using head-averaged attention keys $\bar{K} = \frac{1}{H}\sum_{h=1}^H K_h \in \mathbb{R}^{N \times d}$, compute:
   $$S_{ij} = \frac{\bar{K}_{A,i}^\top \bar{K}_{B,j}}{\|\bar{K}_{A,i}\|_2 \, \|\bar{K}_{B,j}\|_2}$$
3. **Size-Weighted Merging (`merge_wavg`):** Match each $A$ token to $\arg\max_j S_{ij}$, merge the top-$r$ $A$ tokens into their $B$ destinations via scatter-reduce:
   $$x_{\text{merged}} = \frac{\sum_{i \in \mathcal{G}} s_i x_i}{\sum_{i \in \mathcal{G}} s_i}, \qquad s_{\text{merged}} = \sum_{i \in \mathcal{G}} s_i$$
4. **Proportional Attention:** Bias future attention logits by token size $s$:
   $$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + \log s^\top\right) V$$

### 5.2 Findings & How They Informed Phase 5
* **Merging >> Pruning:** ToMe beat geometric pruning in **all 16 primary agreement cells (+9.2 to +18.6 pp)** and **all 16 top-1 cells (+3.4 to +12.9 pp)** (e.g., at 40% FLOPs: ToMe 59.26% vs. geometric 47.14% top-1). Phase 3's allocator was 1/24 Holm-significant.
* **Latency disconnect:** On CPU (`P4-DEV`), ToMe at B60/B70 ran *slower* than the unpruned explicit-attention baseline despite fewer FLOPs.
* **Transition to Phase 5:** Merging preserves information far better than discarding tokens. Phase 5 asked whether guiding ToMe could improve upon equally tuned ToMe.

---

## 6. Phase 5: Guided Merging Pilot (`V0` vs. `V1` / `V2`)

### 6.1 Methodology & Findings
With an equal tuning budget ($\le 400$ evaluations on `P5-CAL`, $n=250$), Phase 5 tested:
* **`V0`:** Tuned ToMe ($r$, inflection shape).
* **`V1`:** Per-layer merge counts chosen via KL sensitivity + dynamic programming.
* **`V2`:** ToMe with top-$p$ `[CLS]`-attention token protection and attention-weighted merging $w_i = (a_i / \bar{a})^\gamma$ ($\gamma \in \{0, 0.5, 1\}$, clamped to $[0.1, 10]$).

On `P5-DEV` ($n=250$), neither `V1` nor `V2` met the pre-specified advance rule (`V0`: 195/217/231/229 agreements; `V1`: 192/215/231/231; `V2`: 198/219/227/234 at B40–B70), so per protocol §6 `P5-CONFIRM` ($n=500$) was never run.

**Transition to BLGM & Schedule Search:** Phase 5 revealed two structural gaps:
1. Heuristic per-layer tuning on small splits overfits (e.g. `V1` led on `P5-CAL` by +14 images at B40 but trailed by −3 on `P5-DEV`).
2. Global matching + per-layer merge overhead in every block limits real-world speedups.

---

## 7. Block-Local Guarded Token Merging (BLGM)

BLGM (`blgm/`) redesigns ToMe around three vectorized mechanisms designed to **reduce matching overhead** and **preserve spatially localized high-saliency regions** while maintaining exact global equivalence to ToMe (`window == S`, `protect_p = 0`, `reuse_k = 1` $\implies$ `< 1e-6` logit parity).

### 7.1 Block-Local Matching (`window`)
Each patch token at grid coordinate $(r, c)$ on an $S \times S$ grid ($S = 14$) is assigned a persistent spatial block ID:
$$\text{block\_id}(r, c) = \left\lfloor \frac{r}{w} \right\rfloor \cdot \left\lceil \frac{S}{w} \right\rceil + \left\lfloor \frac{c}{w} \right\rfloor, \qquad \text{block\_id}(\text{CLS}) = -1$$
Because only $A$ tokens are removed and merged into $B$ tokens, surviving $B$ tokens retain their original `block_id`. On refresh layers, $A$ tokens only match $B$ tokens sharing the same `block_id`, computed via a **grouped batched-matmul** of shape $(B \cdot n_{\text{blocks}}, \text{maxA}, \text{maxB})$, reducing matching complexity from $\mathcal{O}(N_A N_B d)$ to $\mathcal{O}(N_A w^2 d / 2)$. If an unprotected $A$ token has no valid local $B$ partner:
* `fallback="global"`: uses its best global unprotected $B$ score minus `2.0` (ranking below all local matches).
* `fallback="skip"`: keeps score $-\infty$ and is never selected.

### 7.2 $O(N \cdot d)$ CLS Importance Guard (`protect_p`, `guard_start_layer`)
To prevent high-saliency foreground tokens from being diluted without materializing the full $N \times N$ attention matrix (compatible with FlashAttention / PyTorch SDPA), BLGM computes only the `[CLS]` query row:
$$a_{\text{cls}} = \frac{1}{H}\sum_{h=1}^H \text{softmax}\!\left(\frac{q_{\text{cls}, h} K_h^\top}{\sqrt{d}} + \log s^\top\right)_{1:} \in \mathbb{R}^{B \times (N-1)}$$
When active ($l \ge \text{guard\_start\_layer}$ and $p > 0$), the top $P = \lceil p \cdot N_{\text{patch}} \rceil$ tokens per sample are masked out as **both** $A$ sources and $B$ destinations. To keep batch tensor shapes rectangular, the effective merge count is clamped batch-uniformly:
$$r_{\text{eff}} = \min\big(r_l,\; N_A - P,\; \min_{b} \text{finite\_candidates}_b\big)$$

### 7.3 Ranked Cross-Layer Reuse (`reuse_k`, `reuse_mode`)
Because consecutive transformer blocks exhibit increasing rank correlation among surviving token pairs in deeper layers, BLGM caches the ranked candidate list `(tid_src, tid_dst, score)` on **refresh layers** ($t \bmod k = 0$) using persistent token IDs (`tid`). On the next $k - 1$ **reuse layers**:
1. Roles $A/B$ remain fixed ($B$ tokens are never removed between refreshes, so cached destinations always exist).
2. Persistent `tid`s map to current sequence positions in $\mathcal{O}(N)$ via a vectorized `scatter_` inverse lookup table.
3. Newly protected tokens (from the current layer's $a_{\text{cls}}$) are filtered out; if any sample has $< r_{\text{eff}}$ valid entries, an **early refresh** triggers automatically.
4. Remaining pairs are either ranked by cached score (`reuse_mode="cached"`, $\mathcal{O}(1)$ similarity cost) or rescored in $\mathcal{O}(N_A d)$ via pair-only cosine dot products (`reuse_mode="rescore"`).

---

## 8. Latency-Aware Merge Schedule Search (`blgm/schedule/`)

Rather than merging a constant $r$ in every layer (which pays `T_merge` overhead in all $L$ blocks and ignores hardware tile cliffs), schedule search precomputes a hardware-specific per-layer schedule $r = (r_0, \dots, r_{L-1})$ once per `(model, device, config)` with **zero runtime search cost**.

### 8.1 Hardware Latency Lookup Table (LUT)
For a target device, dtype, and batch size, `build_lut.py` measures:
* $T_{\text{embed}}$ and $T_{\text{head}}$
* $T_{\text{block}}(N)$ across token counts $N \in [N_{\min}, 197]$ (linearly interpolated)
* $T_{\text{merge}}(N, r, \text{is\_reuse})$ on a coarse $(N, r)$ grid (bilinearly interpolated; $0$ when $r_l = 0$)

The predicted end-to-end batch latency is:
$$T(r) = T_{\text{embed}} + \sum_{l=0}^{L-1} \Big[ T_{\text{block}}(N_l) + \mathbf{1}[r_{\text{eff}, l} > 0]\,T_{\text{merge}}(N_l, r_{\text{eff}, l}, \text{is\_reuse}_l) + T_{\text{overhead}} \Big] + T_{\text{head}}$$
If raw LUT validation MAPE on 10 random schedules exceeds 10%, a fixed per-layer overhead $T_{\text{overhead}}$ is fitted by least squares. Crucially, the LUT is **never smoothed**, preserving hardware step-function cliffs (such as the CPU MKL tile cliff at $N = 191$ where $T_{\text{block}}$ jumps from `~31 ms` to `~60 ms`, or GPU tensor-core tile boundaries).

### 8.2 Prefix Caching & Marginal Greedy Search
Let $p_{\text{teacher}}$ be the unmerged ($r = 0$) softmax output on the `search` split. The search minimizes KL divergence $\mathcal{D}_{\text{KL}}(p_{\text{teacher}} \parallel p_{\text{merged}}(r))$ in `fp32`. Using **prefix caching** (`prefix_cache.py`), hidden states and deep-copied `BLGMState` are stored at every block input so evaluating a candidate at layer $l$ only executes blocks $l \dots L-1$ (proven exact to `< 1e-5`).

At each greedy step, for every eligible layer $l \in [\text{merge\_start}, L-2]$ (excluding the final block $L-1$, which has zero effect on `[CLS]` logits and zero $T_{\text{block}}$ savings), the search evaluates $r'_l = r_l + \Delta$ using **realized** $r_{\text{eff}}$ and selects:
$$\arg\max_l \frac{T(r) - T(r')}{\max\big(\text{KL}(r') - \text{KL}(r),\; 10^{-6}\big)}$$
*(With negative $\Delta\text{KL}$ prioritized first, and downstream token reduction per unit KL used as fallback when $\Delta T \le 0$ at startup/tile cliffs.)*

### 8.3 Relocation Local Search & Fixed-Budget Mode (`local_search.py`)
Add-only greedy search can saturate late layers at `min_tokens`, leaving it unable to shift merges earlier to hit tighter compute budgets (e.g., ToMe `r=12` or `r=16`). Relocation local search overcomes this by evaluating three move families from prefix `min(touched_layers)`:
* `add(i, Δ)`, `remove(i, Δ)`, and **`shift(j → i, Δ)`** (moving $\Delta$ merges from layer $j$ to layer $i$, conserving total merges when unclamped).

It supports three modes:
1. **Joint (`local`):** Minimize $J(r) = \text{KL}(r) + \lambda\,T(r)$.
2. **Fixed-Budget (`budget`):** Initialize from ToMe's constant-$r$ schedule and minimize $\text{KL}(r)$ subject to $\text{cost}(r_{\text{realized}}) \le C_{\text{ToMe}}$.
3. **Accuracy-Constrained (`accuracy`):** Minimize $\text{cost}(r_{\text{realized}})$ subject to $\text{KL}(r) \le \text{KL}_{\text{ToMe}}$.

---

## 9. Practical Applications & Why BLGM Is Needed

Standard token pruning discards low-scoring tokens irreversibly, while standard ToMe merges tokens globally without spatial constraints or saliency protection and applies a fixed $r$ at every layer regardless of hardware cost. BLGM + Latency-Aware Schedule Search directly addresses these failure modes in two high-impact real-world domains:

### 9.1 Histopathology (Whole-Slide Images / PatchCamelyon)
* **Why compute & token reduction are needed:** A single gigapixel whole-slide image (WSI) is tiled into thousands of patches, making ViT inference a major clinical and research bottleneck. Yet a large fraction of each tile consists of redundant uniform stroma, adipose tissue, or blank glass slide background.
* **Why BLGM's design fits:**
  * **Guard (`protect_p`):** In pathology, missing a small cluster of malignant nuclei or mitotic figures (a false negative) is clinically unacceptable. Standard ToMe can average sparse tumor-cell tokens into surrounding normal tissue; BLGM's $O(N \cdot d)$ CLS-attention guard protects the highest-saliency cellular clusters from being merged.
  * **Block-local matching (`window`):** Restricting merges to local spatial blocks compresses uniform background/stroma regions cleanly without blending distant anatomical structures together.
  * **Schedule Search:** By skipping merges in early feature-extraction layers and concentrating merges in redundant middle/late layers, BLGM preserves tumor sensitivity and ROC-AUC while cutting compute.

### 9.2 Crop Disease Detection on Low-Cost Edge Devices (PlantVillage / Rural Deployment)
* **Why compute & token reduction are needed:** Farmers in rural regions (such as agricultural extension networks in India) rely on low-cost smartphones or offline edge hardware (e.g., Raspberry Pi) with strict battery, RAM, and latency constraints (`batch_size = 1`, no cloud GPU).
* **Why BLGM's design fits:**
  * **Background redundancy:** Field photographs of leaves contain large homogeneous regions of soil, sky, or healthy green lamina alongside localized necrotic spots, rust pustules, or blight lesions. Block-local merging compresses background blocks while the CLS guard protects disease lesions.
  * **Zero-overhead inference & hardware LUTs:** Because the per-layer schedule $r$ is precomputed once on the target edge hardware's LUT (`build_lut.py --batch-size 1`), inference adds zero search overhead and avoids layers where `T_merge` exceeds block compute savings on ARM/mobile CPUs.

*(Beyond these two tested/prototyped domains, the same spatial-locality + saliency-guard + hardware-LUT principles apply directly to **deepfake/media forensics**, where localized facial blending artifacts must not be smoothed into background skin/walls, and **aerial/autonomous perception**.)*
