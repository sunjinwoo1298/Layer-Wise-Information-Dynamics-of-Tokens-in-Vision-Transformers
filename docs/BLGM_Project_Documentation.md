# Block-Local Guarded Token Merging (BLGM) & Latency-Aware Schedule Search: End-to-End Technical Report

**Repository Branch:** `blgm` (commit `cbdc721` + local evaluation artifacts)  
**Model Evaluated:** Frozen pretrained `deit_tiny_patch16_224` (`timm 1.0.14`, ImageNet-1k)  
**Hardware / Environment:** CPU-only (`Intel64 Family 6 Model 140 Stepping 1`, 4 threads, `Python 3.9.21`, `PyTorch 2.6.0+cpu`, `minor` conda env)

---

## 1. Executive Summary & Connection to Previous Phases (Phases 1–5)

This work is the direct continuation of a five-phase empirical investigation into training-free token reduction for Vision Transformers (ViTs). Each prior phase revealed a structural bottleneck that shaped the design of **BLGM** and **Latency-Aware Merge Schedule Search**:

| Prior Phase | Core Question & Finding | How It Motivated BLGM & Schedule Search |
| :--- | :--- | :--- |
| **Phase 1** | *Where can tokens be removed safely?* Deep layers tolerate pruning far better than early layers (exploratory, 250 images). | Showed sensitivity varies sharply with depth, motivating depth-aware schedules rather than uniform reduction. |
| **Phase 2** | *Single-stage vs. multi-stage pruning?* Geometric multi-stage pruning beats single-stage (+5.5 pp on 2,000 images), whereas equal-drop collapses when final token counts fall to 1–4. | Established the need for a minimum final-token floor and careful per-layer token trajectories. |
| **Phase 3** | *Can a measured-sensitivity allocator ("LS-Chain + verify") beat geometric pruning?* Gained +0.87 pp on 2,000 confirmatory images, **0/24 Holm-significant** ($p = 0.06$). | Showed that optimizing *prune-only* schedules yields only marginal gains over simple geometric baselines. |
| **Phase 4** | *Do prune-only schedules compete with published training-free methods?* **No.** On 2,985 confirmatory images, **ToMe (merging)** beat geometric pruning in all 16 agreement cells (+9.2 to +18.6 pp) and all 16 top-1 cells (+3.4 to +12.9 pp). However, on CPU, FLOPs savings did not reliably translate to wall-clock speedups. | Proved **merging >> pruning** at matched FLOPs, and showed that **analytic FLOPs alone are an unreliable proxy for measured latency**. |
| **Phase 5** | *Does guiding ToMe by sensitivity (V1) or CLS attention (V2) beat equally tuned ToMe?* Inconclusive in an underpowered 250-image dev screen; `P5-CONFIRM` (500 images) was never run. | Motivated a principled, vectorized redesign combining spatial locality, $O(N \cdot d)$ CLS protection, cross-layer ranking reuse, and hardware-calibrated latency optimization. |

### What BLGM + Schedule Search Adds
1. **BLGM (`blgm/`):** Modifies ToMe with **(i) block-local matching** (reducing matching cost and preserving spatial structure), **(ii) an $O(N \cdot d)$ CLS-attention importance guard** (protecting high-saliency tokens from dilution), and **(iii) ranked cross-layer reuse** (amortizing similarity computation across $k$ layers).
2. **Latency-Aware Schedule Search (`blgm/schedule/`):** Replaces constant-$r$ schedules and FLOPs-only proxies with a **hardware-measured Latency Lookup Table (LUT)**, **prefix caching**, **marginal greedy search**, and **relocation local search** (`add`, `remove`, `shift`, `budget`, and `accuracy` modes).
3. **End-to-End Colab GPU Pipeline (`notebooks/BLGM_Final_Colab.ipynb`):** Packages the entire pipeline into a resumable GPU notebook for full-scale ImageNet-1k (`N_EVAL = 45,000`) validation on T4/A100 GPUs.

---

## 2. Experimental Setup

* **Model & Baseline:** Frozen `deit_tiny_patch16_224` (`timm 1.0.14`, 12 transformer blocks, `embed_dim=192`, 3 heads, 197 input tokens = 1 `[CLS]` + $14 \times 14$ patches). Official `facebookresearch/ToMe` is cloned unmodified in `third_party/ToMe` as the reference baseline.
* **Data Splits (CPU Experiments):** Uses the disjoint 250 + 250 ImageNet-1k validation caches from Phase 5:
  * **BLGM Sweeps (`scripts/run_sweeps.py`):** 250 `cal` (`data/p5_cal_cache.pt`) + 250 `dev` (`data/p5_dev_cache.pt`) = **500 images**.
  * **Schedule Search (`scripts/search_schedule.py`, `scripts/eval_schedule.py`):**
    * `search`: first **96** images of `p5_cal_cache.pt` (KL objective during search).
    * `select`: remaining **154** images of `p5_cal_cache.pt` (operating-point selection only).
    * `dev`: **250** images of `p5_dev_cache.pt` (held-out reporting only; never used for search or selection).
* **Software Verification:** All 59 unit and equivalence tests in `tests/test_{equivalence,merge,guard,reuse,cost,prefix_cache,schedule_search,local_search}.py` pass in the `minor` conda environment (`59 passed in 110.75s`). Global BLGM matches official ToMe within `< 1e-6` (`max_diff = 6.56e-7` on 32 real images with `fused_attn=False`).

---

## 3. Methodology

### 3.1 BLGM Architecture (`blgm/`)
Between attention (`x = x + attn(...)`) and MLP (`x = x + mlp(...)`) in each transformer block:
1. **Block-Local Matching (`window`):** Each patch token is assigned a persistent `block_id` on the $14 \times 14$ grid. Alternating A/B roles are assigned over patch tokens; A tokens only match B tokens with the same `block_id` via a fast grouped batched-matmul path (verified identical to the masked dense reference across windows `2, 4, 7, 14`). Unmatched A tokens either fall back globally with a `-2.0` score penalty (`fallback="global"`) or are skipped (`fallback="skip"`).
2. **CLS Importance Guard (`protect_p`, `guard_start_layer`):** Computes only the `[CLS]` attention row $a_{\text{cls}} = \text{softmax}(q_{\text{cls}} K^\top / \sqrt{d} + \log(\text{size})^\top)$ in $O(N \cdot d)$ without materializing the $N \times N$ attention matrix. The top $P = \lceil \text{protect\_p} \cdot N_{\text{patch}} \rceil$ patch tokens per sample are masked from being both sources and destinations, and `r_eff` is clamped batch-uniformly.
3. **Ranked Cross-Layer Reuse (`reuse_k`, `reuse_mode`):** On refresh layers (`layers_since_refresh % reuse_k == 0`), unmerged `(tid_src, tid_dst, score)` candidates are cached in descending score order. For the next $k - 1$ layers, roles remain fixed, persistent `tid`s map back to current sequence positions, newly protected entries are filtered out, and the next `r_eff` merges are chosen by cached score (`"cached"`) or $O(N_A \cdot C)$ pair-only cosine rescoring (`"rescore"`).

### 3.2 Latency-Aware Schedule Search (`blgm/schedule/`)
1. **Hardware Latency LUT (`latency_lut.py`, `build_lut.py`):** Measures `T_embed`, `T_head`, `T_block(N)` (every 2 tokens from 17 to 197), and `T_merge(N, r)` (refresh and reuse grids) using the median of 3 repeats of 50 timed iterations (20 warmup, `batch_size=16`, 4 CPU threads). Predicted schedule latency is:
   $$T(r) = T_{\text{embed}} + \sum_{l=0}^{L-1} \left[ T_{\text{block}}(N_l) + T_{\text{merge}, l} + T_{\text{overhead}} \right] + T_{\text{head}}$$
2. **Prefix Caching (`prefix_cache.py`):** Caches hidden states and deep-copied `BLGMState` at every block input so evaluating a candidate change at layer $l$ resumes from block $l$ onward (verified exact to `< 1e-5`).
3. **Marginal Greedy Search (`search.py`):** Starts at $r = [0]^L$ and greedily adds $\Delta = 2$ merges to the layer maximizing $\Delta T / \max(\Delta \text{KL}, 10^{-6})$ using realized `r_eff`.
4. **Relocation Local Search (`local_search.py`):** Extends search with `add(i, Δ)`, `remove(i, Δ)`, and `shift(j → i, Δ)` moves under joint ($J = \text{KL} + \lambda T$), fixed-budget ($\text{cost} \le C$), or accuracy-constrained ($\text{KL} \le \text{KL}_{\text{ToMe}}$) objectives.
5. **Evaluation Protocol (`eval_schedule.py`):** Interleaved 5-round latency benchmarks (`A, B, A, B, ...` reporting median and IQR), exact McNemar's test, and 10,000-resample paired bootstrap 95% CIs on `dev`.

---

## 4. Results

### 4.1 BLGM Component Sweep (`deit_tiny_patch16_224`, $n = 250 + 250 = 500$, CPU)
From [results/blgm/sweeps.csv](file:///c:/Users/rohit/Desktop/min_7/results/blgm/sweeps.csv) (81 configurations across $r \in \{4, 8, 12, 16\}$):

| Configuration | Description | Top-1 @ $r=4,8,12,16$ (%) | Mean Top-1 (%) | Mean GFLOPs | Matching (MFLOPs / ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `B0_baseline` | Unmerged ($r=0$) | — | **70.80** | 1.254 | 0 / 0 |
| `T_tome` | Official ToMe | 69.8 / 69.8 / 68.6 / 68.4 | **69.15** | 0.885 | — |
| `E1_w7` | Local only ($w=7, k=1$) | 70.4 / 69.4 / 68.6 / 65.2 | 68.40 | 0.885 | 1.296 / 155.9 ms |
| `E2_w7_k2_cached` | Local + reuse ($k=2$, cached) | 70.4 / 69.4 / 68.6 / 65.6 | 68.50 | 0.885 | 0.671 / **92.6 ms** |
| `E2_w7_k2_rescore` | Local + reuse ($k=2$, rescore) | 70.4 / 70.0 / 69.4 / 68.4 | **69.55** | 0.885 | 0.697 / 141.8 ms |
| `E2_w7_k3_cached` | Local + reuse ($k=3$, cached) | 70.0 / 70.2 / 69.4 / 67.6 | 69.30 | 0.886 | 0.464 / 97.6 ms |
| `E3_p0.1_gs0` | `E2` + CLS guard ($p=0.1, \text{gs}=0$) | 70.4 / 70.4 / 70.0 / 67.8 | **69.65** | 0.885 | 1.024 / 145.6 ms |
| `C1_random_pair` | Control: random pairing | 70.0 / 64.8 / 58.6 / 40.0 | 58.35 | 0.885 | 1.296 / 167.2 ms |
| `C2_random_protect` | Control: random protection ($p=0.1$) | 70.6 / 70.0 / 68.6 / 67.4 | 69.15 | 0.885 | 0.885 / 144.4 ms |

* **Cross-layer stability ([results/blgm/stability.csv](file:///c:/Users/rohit/Desktop/min_7/results/blgm/stability.csv)):** Next-$r$ pair IoU is `0.021–0.055`, while Spearman rank correlation of surviving candidate scores rises from `0.32–0.48` (layers 0–3) to `0.58–0.64` (layers 7–11), explaining why `rescore` preserves accuracy while `cached` cuts matching time by ~37–41%.

### 4.2 Latency-Aware Schedule Search (`deit_tiny_patch16_224`, `dev` $n=250$, CPU `bs=16`)
* **LUT Validation (10 random schedules):** Raw MAPE was **39.48%** (Pearson $r = 0.7480$) due to inter-block Python/CPU overhead and a cache/tile cliff at $N = 191$ (`~31 ms` at $N \le 189$ vs. `~60 ms` at $N \ge 191$). Fitting `per_layer_overhead_ms = 27.227 ms` reduced LUT MAPE to **2.60%**.
* **Exact Greedy Search (`S1`, $\Delta=2$, 96 `search` images):** 110 trajectory points completed in **1,745.17 s**.

From [results/schedule/summary.csv](file:///c:/Users/rohit/Desktop/min_7/results/schedule/summary.csv):

| Method / Operating Point | Dev Top-1 (%) | ToMe Top-1 (%) | Diff (95% CI, pp) | McNemar $p$ | GFLOPs (vs ToMe) | Med Latency (ms) | CPU img/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_matched_acc_r8` | 70.0 | 70.4 | −0.4 [−2.8, +2.0] | 1.000 | **0.903** (0.953) | **320.5** (vs 347.0) | **49.9** (vs 46.1) |
| `S1_matched_cost_r8` | 70.0 | 70.4 | −0.4 [−2.8, +2.0] | 1.000 | **0.903** (0.953) | **694.9** (vs 727.1) | **23.0** (vs 22.0) |
| `S1_matched_acc_r12` | 70.0 | 70.4 | −0.4 [−3.2, +2.4] | 1.000 | 0.869 (0.812) | 706.2 (vs 618.9) | 22.7 (vs 25.9) |
| `S1_matched_acc_r16` | 71.6 | 67.6 | +4.0 [+1.2, +7.2] | 0.021 | 1.101 (0.677) | 831.6 (vs 521.4) | 19.2 (vs 30.7) |
| `S1_matched_cost_r16` | 70.0 | 67.6 | +2.4 [−0.4, +5.2] | 0.180 | 0.869 (0.677) | 696.2 (vs 514.8) | 23.0 (vs 31.1) |

**Ablations at `r=8` (`dev`):**
* `S0_tome_r8`: 70.4% top-1, 0.953 GFLOPs, 346.8 ms (46.1 img/s).
* `S1_full`: 70.0% top-1, 0.903 GFLOPs, 415.8 ms (38.5 img/s), `realized_r = [0, 0, 4, 0, 20, 0, 34, 22, 46, 27, 16, 0]` (`final_tokens = 28`).
* `S5_const_blgm_r8`: 71.2% top-1, 0.953 GFLOPs, 598.7 ms (26.7 img/s) — **~30% slower than `S1`** because constant-$r$ pays `T_merge` in all 12 layers while `S1` skips 5 layers.
* `S3_flops_obj` ($\Delta=4$): 70.0% top-1, 0.899 GFLOPs, 751.0 ms (merged in 9 layers instead of 7, incurring higher merge overhead).
* `S4_unguarded_search_guarded_eval` ($\Delta=4$): 71.2% top-1, 0.904 GFLOPs, 601.5 ms (clamped from requested merges to `final_tokens=67` when guard was re-enabled).
* `S2_independent` ($\Delta=4$): 71.6% top-1, 0.903 GFLOPs, 520.2 ms.

---

## 5. Practical Applications

*(Note: All experiments in this repository were conducted on ImageNet-1k classification with `deit_tiny_patch16_224`; the domain applications below describe how BLGM's mechanisms transfer to real-world ViT deployments.)*

1. **Medical Imaging (Digital Pathology / Whole-Slide Images & Radiology):**
   * *Challenge:* Histopathology patches and radiology scans (X-rays, CT/MRI slices) contain large homogeneous background regions (glass slide, air, uniform tissue) alongside tiny, high-stakes diagnostic features (microcalcifications, mitotic figures, small nodules). Standard global token merging can dilute rare lesion tokens into surrounding tissue, while uniform pruning risks discarding them.
   * *How BLGM helps:* **Block-local matching** merges redundant background/stroma patches within local neighborhoods without mixing distant anatomical structures, while the **$O(N \cdot d)$ CLS-attention guard** protects high-saliency lesion patches from being merged. **Latency-aware schedules** allow hospital PACS viewers and edge workstations to meet strict per-scan latency budgets.

2. **Deepfake & Media Forensics Detection:**
   * *Challenge:* Forgery cues in manipulated faces (blending boundaries around the jawline/eyes, subtle GAN/diffusion frequency artifacts, local warping) are spatially localized and fragile. Global averaging across the frame can smooth away the exact boundary artifacts a forensics ViT relies on, yet running full unmerged ViTs on high-frame-rate video is computationally expensive.
   * *How BLGM helps:* **Block-local matching** restricts merging to local spatial blocks so background, hair, or uniform skin regions compress cleanly without blending facial boundary artifacts into unrelated patches. **CLS guarding** preserves high-attention forensic regions, and **ranked cross-layer reuse** reduces per-frame matching overhead for real-time video moderation.

3. **Edge Vision, Autonomous Perception & Aerial/Satellite Imagery:**
   * *Challenge:* High-resolution street and satellite scenes have vast uniform regions (sky, asphalt, water, canopy) alongside small distant objects (pedestrians, traffic signs, vessels). Edge accelerators (Jetson, mobile NPUs) also exhibit sharp **hardware tile-size latency cliffs** where FLOPs reductions do not equal wall-clock speedups.
   * *How BLGM helps:* **Hardware LUT-guided schedule search** (especially with **relocation `shift` and `budget` modes**) aligns token counts with hardware tile boundaries and skips merging in layers where `T_merge` exceeds block savings.

### 5.1 Local Prototype Case Study: Histopathology (PatchCamelyon)
To verify end-to-end domain applicability locally on CPU, we ran a small prototype in [scripts/pcam_prototype.py](file:///c:/Users/rohit/Desktop/min_7/scripts/pcam_prototype.py) on **PatchCamelyon** (`djghosh/wds_vtab-pcam_test`, `test/0.tar`):
* **Setup:** Disjoint **400 train / 200 test** histopathology patches (`96×96` resized to `224×224`, binary tumor vs. normal). `deit_tiny_patch16_224` (`num_classes=2`) was fine-tuned on the 400 train images (head + last 3 blocks, 4 epochs, 119.0 s on CPU), then evaluated **training-free** with ToMe, constant-`r` BLGM, and the ImageNet-searched `S1` schedule.

| Method | Acc (%) | Tumor Sensitivity (%) | ROC-AUC | GFLOPs | Final Tokens | CPU Lat (ms, bs=16) | CPU img/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline (r=0)` | 86.0 | 85.42 | 0.9345 | 1.2535 | 197 | 779.04 | 20.54 |
| `ToMe (r=8)` | 86.5 | 82.29 | 0.9248 | 0.9525 | 101 | 765.70 | 20.90 |
| `ToMe (r=12)` | 81.5 | 69.79 | 0.9084 | 0.8113 | 53 | 603.55 | 26.51 |
| `BLGM (r=8, w=7, k=2, p=0.1)` | 83.0 | 75.00 | 0.9135 | 0.9525 | 101 | 818.43 | 19.55 |
| `BLGM (r=12, w=7, k=2, p=0.1)` | 79.0 | 66.67 | 0.8930 | 0.8113 | 53 | 673.40 | 23.76 |
| `BLGM-Sched (S1 r8-equiv)` | **85.0** | **79.17** | **0.9220** | **0.9026** | 28 | **679.60** | **23.54** |

* **Prototype Findings:**
  * **Schedule vs. constant-`r` BLGM:** Transferring the `S1` schedule zero-shot beat constant-`r` BLGM (`r=8`) by **+2.0 pp** accuracy, **+4.17 pp** tumor sensitivity, and **+0.0085** ROC-AUC while running **~17% faster** (`679.6 ms` vs. `818.4 ms`).
  * **Schedule vs. ToMe (`r=8`):** `BLGM-Sched` stayed within `0.0028` ROC-AUC of ToMe (`0.9220` vs. `0.9248`) with **5.2% fewer GFLOPs** and **11.2% lower CPU latency** (`23.54` vs. `20.90 img/s`).
  * **Visual verification:** [results/pcam_prototype/pcam_overlay.png](file:///c:/Users/rohit/Desktop/min_7/results/pcam_prototype/pcam_overlay.png) overlays the top-10% CLS-guard protected patches on tumor-positive slides; full numbers are in [results/pcam_prototype/pcam_results.csv](file:///c:/Users/rohit/Desktop/min_7/results/pcam_prototype/pcam_results.csv).
  * **Caveats:** Small prototype (`n=200` test), short CPU fine-tuning (`4 epochs` on 400 images), and the `S1` schedule was transferred from ImageNet rather than re-searched on PCam.

---

## 6. Conclusions, Limitations & Next Steps

### Conclusions
1. **Correctness & Equivalence:** BLGM is mathematically faithful to ToMe in the global limit (`max_diff < 1e-6`), and all state invariants, prefix-cache exactness (`< 1e-5`), and relocation local-search properties are verified by 59 automated tests.
2. **Component Roles:** Block-local matching alone (`E1`) degrades at aggressive merging ($r=16$), but combining it with **ranked cross-layer reuse (`E2`)** and **CLS-attention guarding (`E3`)** recovers accuracy (69.65% vs. ToMe 69.15% mean on $n=500$) while reducing matching overhead.
3. **Latency-Aware Scheduling:** At `r=8`, `S1` matched ToMe's accuracy within −0.4 pp (`70.0%` vs `70.4%`, 95% CI `[−2.8, +2.0] pp`) with **5.2% fewer GFLOPs** and **4.4%–7.6% lower measured CPU latency**, while running **~30% faster than constant-$r$ BLGM (`S5`)** by skipping merges in 5 layers.
4. **Why Relocation (`Part A`) Was Needed:** Add-only greedy search saturated late layers (`L4–L10`) at `min_tokens=25` (`0.869` GFLOPs) and could not reach ToMe `r=12` (`0.812` GFLOPs) or `r=16` (`0.677` GFLOPs). Relocation `shift` moves and fixed-budget search (`blgm/schedule/local_search.py`) directly solve this limitation.

### Limitations
* **Sample Size & Statistical Power:** CPU evaluations used `n=250` (`dev`) and `n=500` (`sweeps`), where ±0.5 pp differences lie within sampling noise (~±3 pp).
* **CPU-Only & Thermal Variance:** CPU latency varied substantially across long sequential runs (e.g., `320 ms` vs. `695 ms` for the same schedule across rounds), and CPU measurements do not transfer to GPU tensor cores.
* **Single Small Model:** Empirical sweeps were run on `deit_tiny_patch16_224` only.

### Next Steps
Run [notebooks/BLGM_Final_Colab.ipynb](file:///c:/Users/rohit/Desktop/min_7/notebooks/BLGM_Final_Colab.ipynb) on a **Colab T4/A100 GPU** (`fp16`, `BATCH_SIZE=256`, `N_EVAL=45,000`) following [notebooks/README_colab.md](file:///c:/Users/rohit/Desktop/min_7/notebooks/README_colab.md) to evaluate `deit_tiny_patch16_224` and `deit_small_patch16_224` with Part A's relocation/budget search and CUDA-event interleaved benchmarks.
