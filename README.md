# Layer-Wise Information Dynamics of Visual Tokens in Vision Transformers

An exploratory research framework to empirically characterize token-level task sensitivity, information retention curves, and marginal computation efficiency across the depth of Vision Transformers (ViTs / DeiT).

---

## 1. Project Context & Objectives

The goal of this research is to investigate how task-relevant visual representations evolve across the depth of a Vision Transformer and quantify the exact trade-off between retained token counts and computational cost.

### Core Research Questions
1. *Does visual token task sensitivity $S_l(t)$ change systematically across transformer depth $l$?*
2. *How does task retention $P_l(k)$ degrade when retaining $k$ visual tokens at layer $l$?*
3. *What is the marginal task performance gained per unit of computation ($\frac{\Delta P_l}{\Delta C_l}$) across different transformer depths?*

> [!IMPORTANT]
> **Research Integrity Principle:** This is an exploratory empirical measurement framework, not a predetermined token-pruning claim. The system does not assume that information decreases monotonically with depth, that later layers are always more compressible, or that attention maps equal information.

---

## 2. Mathematical Formulations

### A. Token Sensitivity / Selection Metric ($S_l(t_i)$)
Visual patch tokens $t_i$ ($i \in \{1, \dots, N\}$) at layer $l$ are scored using decoupled strategies:
* **Prediction Sensitivity (KL Divergence):**
  $$S_l(t_i) = \mathcal{D}_{\text{KL}}\left( p_{\text{orig}} \parallel p_{\text{perturbed}, i} \right)$$
* **Gradient-Weighted Saliency:**
  $$S_l(t_i) = \left\| t_i \odot \nabla_{t_i} \mathcal{L}_{\text{orig}} \right\|_2$$
* **CLS-Attention Saliency:**
  $$S_l(t_i) = \frac{1}{H} \sum_{h=1}^H \mathbf{A}_{h, \text{cls}, i}^{(l)}$$
* **Random Calibration Baseline:**
  $$S_l(t_i) \sim \text{Uniform}(0, 1)$$

### B. Decoupled Evaluation Metrics ($P_l(k)$)
To avoid circular evaluation bias, token selection is evaluated against independent performance metrics:
1. **Prediction Agreement:**
   $$A_l(k) = \frac{1}{M} \sum_{m=1}^M \mathbf{1}\left[ \arg\max p^{(m)}_{\text{orig}} = \arg\max p^{(m)}_{\text{compressed}} \right]$$
2. **Top-1 / Top-5 Task Accuracy:** Evaluated against ground-truth labels.
3. **Top-Class Confidence Retention:**
   $$\text{CR}_l(k) = \frac{1}{M} \sum_{m=1}^M \frac{p^{(m)}_{\text{compressed}}(y_{\text{orig}})}{p^{(m)}_{\text{orig}}(y_{\text{orig}}) + \epsilon}$$
4. **Output KL / JS Divergence:** Measuring full distributional drift.

### C. Computation Modeling ($C_l(k)$)
* **Theoretical End-to-End FLOPs:**
  $$C_l(k) = \text{FLOPs}_{\text{embed}} + \sum_{j=1}^l \text{FLOPs}_{\text{block}}(1 + N) + \sum_{j=l+1}^L \text{FLOPs}_{\text{block}}(1 + k) + \text{FLOPs}_{\text{head}}$$
  $$\hat{C}_l(k) = \frac{C_l(k)}{C_{\text{baseline}}}$$
  where standard Transformer Block FLOPs account for quadratic Multi-Head Attention ($\mathcal{O}(T^2 d)$) and linear MLP projections ($\mathcal{O}(T d^2)$).
* **Empirical Latency & Memory:** Separately measured via CUDA synchronization events and high-precision timers. **FLOPs and latency are never conflated.**

### D. Marginal Efficiency
$$\frac{\Delta P_l}{\Delta C_l} = \frac{P_l(k_{j+1}) - P_l(k_j)}{\hat{C}_l(k_{j+1}) - \hat{C}_l(k_j)}$$

---

## 3. Project Structure

```
.
├── configs/
│   ├── smoke_test.yaml              # Fast test configuration (10 samples)
│   ├── deit_tiny_cifar100_debug.yaml# Debug mode on CIFAR-100
│   └── deit_tiny_imagenet.yaml      # Primary ImageNet research configuration
├── src/
│   ├── models/
│   │   └── vit_wrapper.py           # ViT interception & partial forward execution
│   ├── data/
│   │   └── dataset.py               # ImageNet val, CIFAR-100 (debug), synthetic loaders
│   ├── importance/
│   │   ├── base.py                  # Abstract TokenImportanceScorer interface
│   │   ├── random_scorer.py         # Baseline 2: Uniform random scoring
│   │   ├── prediction_kl.py         # Baseline 3: Prediction KL (Exact & Approx)
│   │   └── attention_scorer.py      # Baseline 4: CLS Attention scoring
│   ├── compression/
│   │   └── token_pruning.py         # Top-k visual token selector (spatial order preserved)
│   ├── metrics/
│   │   ├── prediction.py            # Decoupled agreement, accuracy, KL, confidence
│   │   ├── compute.py               # Theoretical FLOPs and latency benchmark engine
│   │   └── information.py           # Marginal efficiency (Delta P / Delta C)
│   ├── experiments/
│   │   ├── runner.py                # Experiment lifecycle orchestrator & sanity checks
│   │   └── layerwise_analysis.py    # Statistical aggregation (SEM, 95% CIs)
│   └── visualization/
│       └── plots.py                 # 6 publication-ready research plots
├── scripts/
│   ├── run_experiment.py            # CLI for running experiments
│   └── analyze_results.py           # CLI for re-analysis and plotting
├── tests/                           # Comprehensive unit and smoke test suite
└── requirements.txt
```

---

## 4. Quickstart

### Installation
Ensure you have Python 3.10+ and install dependencies:
```bash
pip install -r requirements.txt
```

### 1. Run Unit Tests & Smoke Test
```bash
pytest tests/ -v
```

### 2. Run Smoke Test via CLI
Runs a fast end-to-end evaluation (10 samples, layers 4 and 8, 3 retention ratios):
```bash
python scripts/run_experiment.py --config configs/smoke_test.yaml
```

### 3. Run Primary ImageNet Experiment
```bash
python scripts/run_experiment.py --config configs/deit_tiny_imagenet.yaml --num-samples 500
```

### 4. Analyze Results and Refresh Plots
```bash
python scripts/analyze_results.py --results-dir results/smoke_test
```

---

## 5. Output Deliverables

After running an experiment, the results folder (e.g. `results/smoke_test/`) contains:
* `config.json`: Full experiment parameters and metadata.
* `layer_metrics.csv`: Detailed layer-wise metrics ($\mu, \sigma, \text{SEM}, \text{CI}_{95}$ for agreement, accuracy, FLOPs, latency).
* `marginal_efficiency.csv`: Step-wise $\frac{\Delta P}{\Delta C}$ ratios across token budgets.
* `summary.txt`: Structured empirical observations.
* `plots/`:
  1. `information_vs_tokens.png`: $P_l(k)$ vs $k$ across transformer depth.
  2. `information_vs_compute.png`: $P_l(k)$ vs $\hat{C}_l(k)$.
  3. `compute_vs_tokens.png`: Theoretical FLOPs scaling.
  4. `marginal_information.png`: $\frac{\Delta P}{\Delta C}$ efficiency across layers.
  5. `accuracy_vs_compute.png`: Pareto frontier comparing Random vs Importance vs Attention.
  6. `flops_vs_latency.png`: Discrepancy analysis between theoretical FLOPs and hardware latency.

---

## 6. Block-Local Guarded Token Merging (BLGM) — Branch `blgm`

Implemented in [blgm/](file:///c:/Users/rohit/Desktop/min_7/blgm/__init__.py) with design notes in [DECISIONS.md](file:///c:/Users/rohit/Desktop/min_7/DECISIONS.md), reference baseline in `third_party/ToMe`, scripts in [scripts/](file:///c:/Users/rohit/Desktop/min_7/scripts/run_sweeps.py), and unit tests in `tests/test_{equivalence,merge,guard,reuse}.py`.

### Quickstart (CPU, `minor` conda env)
```bash
# Run all 39 BLGM unit & equivalence tests
python -m pytest tests/test_equivalence.py tests/test_merge.py tests/test_guard.py tests/test_reuse.py -v

# Evaluate on 250 + 250 ImageNet val images
python scripts/eval_imagenet.py --model deit_tiny_patch16_224 --method blgm --r 8 --window 7 --reuse-k 2 --protect-p 0.1 --max-images 500

# Run FLOPs, stability, sweep, and plotting
python scripts/flops.py --model deit_tiny_patch16_224 --r 8 --window 7
python scripts/stability.py --model deit_tiny_patch16_224 --n-images 32 --r 8 --window 7
python scripts/run_sweeps.py --models deit_tiny_patch16_224 --r-values 4 8 12 16
python scripts/plot.py --csv results/blgm/sweeps.csv --out-dir results/blgm/plots
```

### Summary of CPU Sweep Results (`deit_tiny_patch16_224`, 250 cal + 250 dev images)
Full table: [results/blgm/sweeps.csv](file:///c:/Users/rohit/Desktop/min_7/results/blgm/sweeps.csv) | Plots: [accuracy_vs_gflops_deit_tiny_patch16_224.png](file:///c:/Users/rohit/Desktop/min_7/results/blgm/plots/accuracy_vs_gflops_deit_tiny_patch16_224.png), [accuracy_vs_throughput_deit_tiny_patch16_224.png](file:///c:/Users/rohit/Desktop/min_7/results/blgm/plots/accuracy_vs_throughput_deit_tiny_patch16_224.png), [stability.png](file:///c:/Users/rohit/Desktop/min_7/results/blgm/stability.png).

| Config | r=4 | r=8 | r=12 | r=16 | Mean Top-1 (%) | Mean GFLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_baseline` (r=0) | — | — | — | — | 70.80 | 1.254 |
| `T_tome` (official) | 69.80 | 69.80 | 68.60 | 68.40 | 69.15 | 0.885 |
| `E1_w7` (local only, k=1) | 70.40 | 69.40 | 68.60 | 65.20 | 68.40 | 0.885 |
| `E2_w7_k2_rescore` | 70.40 | 70.00 | 69.40 | 68.40 | 69.55 | 0.885 |
| `E2_w7_k3_cached` | 70.00 | 70.20 | 69.40 | 67.60 | 69.30 | 0.886 |
| `E3_p0.1_gs0` (+ CLS guard) | 70.40 | 70.40 | 70.00 | 67.80 | 69.65 | 0.885 |
| `C1_random_pair` | 70.00 | 64.80 | 58.60 | 40.00 | 58.35 | 0.885 |
| `C2_random_protect` | 70.60 | 70.00 | 68.60 | 67.40 | 69.15 | 0.885 |

**Honest assessment:**
- **Equivalence & invariants:** Global BLGM matches `third_party/ToMe` within `< 1e-6` (with `fused_attn=False`), reference vs. grouped block-local matching selects identical pairs, and all 5 invariants hold across batch sizes and `fp32`/`fp16`.
- **Block-local alone (`E1`) did not beat ToMe:** At `r=16`, local-only matching dropped to 64.0%–65.2% vs. ToMe's 68.4%.
- **Ranked reuse (`E2`) & CLS guard (`E3`):** `E3_p0.1_gs0` (69.65% mean) and `E2_w7_k2_rescore` (69.55% mean) slightly outperformed ToMe (69.15% mean) on this 500-image subset, while `E2_w7_k3_cached` reduced matching overhead (`97.6 ms` vs `~142–150 ms`). However, at $n=500$, a ~0.5 pp difference is within sampling noise (~±3–4 pp) and is not statistically established; no GPU throughput claims are made.

---

## 7. Latency-Aware Merge Schedule Search (`blgm/schedule/`)

Implemented in [blgm/schedule/](file:///c:/Users/rohit/Desktop/min_7/blgm/schedule/search.py) with scripts [build_lut.py](file:///c:/Users/rohit/Desktop/min_7/scripts/build_lut.py), [search_schedule.py](file:///c:/Users/rohit/Desktop/min_7/scripts/search_schedule.py), and [eval_schedule.py](file:///c:/Users/rohit/Desktop/min_7/scripts/eval_schedule.py), plus tests in `tests/test_{cost,prefix_cache,schedule_search}.py`.

### Setup (`deit_tiny_patch16_224`, CPU `fp32`, `bs=16`, 4 threads)
* **Splits:** `search` = first 96 images of `data/p5_cal_cache.pt`; `select` = remaining 154 images of `data/p5_cal_cache.pt`; `dev` = 250 images of `data/p5_dev_cache.pt` (report-only).
* **LUT Validation (10 random schedules):** Raw MAPE was 39.48% (Pearson $r = 0.7480$); fitting `per_layer_overhead_ms = 27.227 ms` reduced MAPE to **2.60%** ([lut_deit_tiny_patch16_224_cpu_fp32_bs16.json](file:///c:/Users/rohit/Desktop/min_7/results/schedule/lut_deit_tiny_patch16_224_cpu_fp32_bs16.json)).
* **Exact Search (`S1`, $\Delta=2$):** 110 trajectory points in **1,745.17 s** ([trajectory_deit_tiny_s1.json](file:///c:/Users/rohit/Desktop/min_7/results/schedule/trajectory_deit_tiny_s1.json)).

### Results on `dev` ($n=250$) — [results/schedule/summary.csv](file:///c:/Users/rohit/Desktop/min_7/results/schedule/summary.csv)

| Method / Operating Point | Dev Top-1 (%) | ToMe Top-1 (%) | Diff (95% CI, pp) | McNemar $p$ | GFLOPs (vs ToMe) | Med Latency (ms) | CPU img/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_matched_acc_r8` | 70.0 | 70.4 | −0.4 [−2.8, +2.0] | 1.000 | **0.903** (0.953) | **320.5** (vs 347.0) | **49.9** (vs 46.1) |
| `S1_matched_cost_r8` | 70.0 | 70.4 | −0.4 [−2.8, +2.0] | 1.000 | **0.903** (0.953) | **694.9** (vs 727.1) | **23.0** (vs 22.0) |
| `S1_matched_acc_r12` | 70.0 | 70.4 | −0.4 [−3.2, +2.4] | 1.000 | 0.869 (0.812) | 706.2 (vs 618.9) | 22.7 (vs 25.9) |
| `S1_matched_acc_r16` | 71.6 | 67.6 | +4.0 [+1.2, +7.2] | 0.021 | 1.101 (0.677) | 831.6 (vs 521.4) | 19.2 (vs 30.7) |
| `S1_matched_cost_r16` | 70.0 | 67.6 | +2.4 [−0.4, +5.2] | 0.180 | 0.869 (0.677) | 696.2 (vs 514.8) | 23.0 (vs 31.1) |

**Ablations at `r=8` (`dev`):**
* `S0_tome_r8`: 70.4% top-1, 0.953 GFLOPs, 346.8 ms (46.1 img/s).
* `S1_full`: 70.0% top-1, 0.903 GFLOPs, 415.8 ms (38.5 img/s), `realized_r = [0, 0, 4, 0, 20, 0, 34, 22, 46, 27, 16, 0]`.
* `S2_independent` ($\Delta=4$): 71.6% top-1, 0.903 GFLOPs, 520.2 ms.
* `S3_flops_obj` ($\Delta=4$): 70.0% top-1, 0.899 GFLOPs, 751.0 ms (merged in 9 layers instead of 7, incurring higher merge overhead).
* `S4_unguarded_search_guarded_eval` ($\Delta=4$): 71.2% top-1, 0.904 GFLOPs, 601.5 ms (clamped to `final_tokens=67` when guard was re-enabled).
* `S5_const_blgm_r8`: 71.2% top-1, 0.953 GFLOPs, 598.7 ms (26.7 img/s).

**Honest Assessment:**
* **At `r=8`, the searched schedule (`S1`) matched ToMe's accuracy within −0.4 pp** (70.0% vs 70.4%, 95% CI `[−2.8, +2.0] pp`, $p = 1.0$) while using **5.2% fewer GFLOPs** (`0.903` vs `0.953`) and **4.4%–7.6% lower measured CPU latency** in interleaved runs (`320.5 vs 347.0 ms`; `694.9 vs 727.1 ms`), and was **~30% faster than constant-$r$ BLGM (`S5`, 598.7 ms)** by skipping merges in 5 layers.
* **At `r=12` and `r=16`, `S1` did not match ToMe's latency or GFLOPs:** because the greedy search concentrated merges in late layers (`L4–L10`) until hitting `min_tokens=25` at `0.869 GFLOPs`, it could not reach ToMe `r=12` (`0.812 GFLOPs`) or `r=16` (`0.677 GFLOPs`).
* **CPU variance:** Noticeable thermal/CPU-load drift occurred during the long sequential benchmark run (e.g. `320 ms` vs `695 ms` for the same schedule across different rounds), so CPU latency numbers should not be extrapolated to GPU. Plots: [accuracy_vs_latency.png](file:///c:/Users/rohit/Desktop/min_7/results/schedule/accuracy_vs_latency.png), [accuracy_vs_gflops.png](file:///c:/Users/rohit/Desktop/min_7/results/schedule/accuracy_vs_gflops.png), [schedule_heatmap.png](file:///c:/Users/rohit/Desktop/min_7/results/schedule/schedule_heatmap.png), [token_counts_vs_tome.png](file:///c:/Users/rohit/Desktop/min_7/results/schedule/token_counts_vs_tome.png), [lut_pred_vs_meas.png](file:///c:/Users/rohit/Desktop/min_7/results/schedule/lut_pred_vs_meas.png).
