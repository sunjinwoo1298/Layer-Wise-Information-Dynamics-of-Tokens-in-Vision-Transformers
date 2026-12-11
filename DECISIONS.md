# BLGM Implementation Decisions

1. **Environment & Hardware (CPU-only, `minor` conda env):**
   - Python 3.9.21, PyTorch `2.6.0+cpu`, `timm 1.0.14`, `pytest`, `pandas`, `matplotlib`.
   - `fvcore` is not installed in `minor`; `scripts/flops.py` will use `fvcore` if available and otherwise fall back to exact analytic FLOPs (matching the spec's cross-check formula) and `torch.utils.flop_counter.FlopCounterMode` (built into PyTorch 2.6).
   - No CUDA GPU is available on this machine. `scripts/benchmark.py` supports both CUDA (`torch.cuda.Event` / `torch.cuda.synchronize`) and CPU (`time.perf_counter` / `torch.profiler` or per-phase timing) so all benchmarks and profiling run cleanly on CPU.
   - All experiments and tests use the existing 250 + 250 ImageNet validation subsets in `data/p5_cal_cache.pt` (250 images) and `data/p5_dev_cache.pt` (250 images) rather than the full 50k ImageNet validation set.

2. **Model Scope:**
   - `deit_tiny_patch16_224`, `deit_small_patch16_224`, `deit_base_patch16_224`, and `vit_large_patch16_224` are all present in `timm 1.0.14`.
   - For CPU runtime feasibility on 250+250 images, `run_sweeps.py` defaults to `deit_tiny_patch16_224` and `deit_small_patch16_224` (and supports `deit_base_patch16_224` / `vit_large_patch16_224` via `--models`).

3. **ToMe Equivalence Details (`A/B` Role Parity & Unmerged Order):**
   - In `third_party/ToMe`, `a = x[..., ::2, :]` (even indices: CLS at 0, patches at 2, 4, ...) and `b = x[..., 1::2, :]` (odd indices: patches at 1, 3, 5, ...), and `unm_idx` is sorted ascending (`unm_idx.sort(dim=1)[0]`) before concatenating `[CLS, unmerged_A, B]`.
   - To guarantee exact equivalence with ToMe when `window == grid_side`, `protect_p=0`, `reuse_k=1`, `one_to_one=False`:
     - On refresh layers, patch tokens at sequence index `1, 3, 5, ...` (0-indexed patch `0, 2, 4, ...`) are assigned role `B` (`role=1`), and patch tokens at sequence index `2, 4, 6, ...` (0-indexed patch `1, 3, 5, ...`) are assigned role `A` (`role=0`).
     - Unmerged A tokens preserve their relative sequence order (`unm_idx.sort(dim=-1)[0]`).

4. **`timm 1.0.14` `Block` and `Attention` Compatibility:**
   - `timm 1.0.14` `Block` includes `ls1` and `ls2` (LayerScale) and `Attention` includes `q_norm`, `k_norm`, and `fused_attn` (SDPA).
   - `BLGMBlock` preserves `self.ls1` and `self.ls2`, and `BLGMAttention` preserves `self.q_norm` and `self.k_norm`.
   - When `self.fused_attn` is enabled, `BLGMAttention` uses `F.scaled_dot_product_attention` with additive `attn_mask = size.log()[:, None, None, :, 0]` (never materializing the $N \times N$ attention matrix). CLS importance `a_cls` is always computed separately in $O(N \cdot d)$ from `q[:, :, :1, :]` and `k`.
   - Note for ToMe equivalence testing: `third_party/ToMe` uses explicit `(q @ k.T) * scale` rather than SDPA, which can differ from SDPA by ~`4.7e-4` on real images over 12 blocks. Setting `fused_attn=False` on `BLGMAttention` yields `max_diff < 1e-6` against `ToMe`.

5. **Batch-Uniform `r_eff` Under Guard & Reuse:**
   - Tensor shapes must remain rectangular across the batch. Whenever per-sample masking (protection or finite local candidates or reuse cache exhaustion) leaves fewer than `r_eff` valid candidates in any sample, `r_eff` is clamped to `min_b(valid_count[b])` (or triggers early refresh on reuse layers if the cache has `< r_eff` valid entries for any sample).

6. **Git Branch:**
   - All work is implemented on a dedicated `blgm` branch, leaving `main` untouched.

7. **Schedule Search LUT Calibration (`MAPE > 10%`):**
   - For `deit_tiny_patch16_224` on CPU (`fp32`, `bs=16`, `threads=4`), raw LUT prediction had `MAPE = 39.48%` (`Pearson r = 0.7480`) against 10 random feasible schedules because isolated single-block timing omits inter-block Python/memory overhead. Per §4.2, a fixed per-layer overhead term (`per_layer_overhead_ms = 27.227 ms`) was fitted by least squares, reducing MAPE to `2.60%`.

8. **Non-Positive `delta_cost` at Startup / Tile Cliffs (`search.py`):**
   - On CPU, `T_block(N)` exhibits a sharp step at `N=191` (`~31 ms` at `N<=189` vs. `~60 ms` at `N>=191`) and `T_merge` adds a fixed startup cost (~`12–17 ms`) when `r_l` transitions from `0` to `2`. Consequently, the very first `step_delta=2` step can have `delta_cost <= 0`.
   - Per §6, layers are only marked infeasible when `realized_r'_l == realized_r_l` (guard/clamp blocked) or `N_end < min_tokens`, except the final block (`L - 1`) which is excluded because merging after the last attention has zero effect on CLS logits (`KL = 0`) and zero `T_block` savings.
9. **Relocation Local Search (`blgm/schedule/local_search.py`):**
   - Like `search.py`, the final block `L - 1` is excluded from `add`/`remove`/`shift` moves because merging after the last attention has zero effect on CLS logits and zero `T_block` savings.
   - In `budget` and `accuracy` modes, if the initial schedule violates the constraint (`cost > budget` or `KL > kl_target`), moves are ranked with a two-level tuple `(0 if feasible else 1, primary_metric, secondary_metric)` so infeasible starts first move toward feasibility before optimizing the primary metric. Once feasible, no move that violates the constraint can be accepted.

10. **Colab Notebook (`notebooks/BLGM_Final_Colab.ipynb`) & Local `QUICK_MODE` Validation:**
    - In Google Colab (`IN_COLAB == True`), Stage 0 strictly requires a CUDA GPU and raises an error if none is attached. Outside Colab (`IN_COLAB == False`), Stage 0 falls back cleanly to CPU/`fp32`/`batch_size=16` when `QUICK_MODE=True` and `Stage 1` uses `data/p5_cal_cache.pt` + `data/p5_dev_cache.pt` if `IMAGENET_VAL_PATH` is absent, allowing full top-to-bottom local execution checks.
    - Stage 6 (`select`) strictly filters out any candidate schedule whose `gflops` or `pred_latency_ms` exceeds the ToMe reference at that `r`; if no candidate satisfies the cost cap, the operating point is recorded as `None` (rejected) rather than comparing at higher compute.
    - `val_labels.txt` in Stage 1 accepts either `0..999` integer per line or `<filename> <0..999>` per line in sorted JPEG filename order.
