"""Hardware latency lookup table (LUT) builder and interpolator."""

import json
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import timm

from blgm.config import BLGMConfig
from blgm.merge import blgm_merge_step
from blgm.state import init_state


def _measure_median_ms(
    fn: Callable[[], None],
    device: torch.device,
    warmup: int = 20,
    iters: int = 50,
    repeats: int = 3,
) -> float:
    """20 warmup, median of 50 timed iters, repeated 3 times -> median of medians (ms)."""
    is_cuda = device.type == "cuda"
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        if is_cuda:
            torch.cuda.synchronize(device)

        medians: List[float] = []
        for _ in range(repeats):
            times: List[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                times.append((time.perf_counter() - t0) * 1000.0)
            medians.append(statistics.median(times))
        return statistics.median(medians)


class LatencyLUT:
    """Measured per-component hardware latency LUT with linear/bilinear interpolation."""

    def __init__(self, data: Dict):
        self.data = data
        self.n_grid: List[int] = [int(k) for k in data["t_block_ms"].keys()]
        self.n_grid.sort()
        self.t_block_vals: List[float] = [float(data["t_block_ms"][str(n)]) for n in self.n_grid]

        self.merge_n_grid: List[int] = sorted(int(x) for x in data["merge_n_grid"])
        self.merge_r_grid: List[int] = sorted(int(x) for x in data["merge_r_grid"])
        self.t_merge_refresh: List[List[float]] = data["t_merge_refresh_ms"]
        self.t_merge_reuse: List[List[float]] = data["t_merge_reuse_ms"]
        self.t_embed_ms: float = float(data["t_embed_ms"])
        self.t_head_ms: float = float(data["t_head_ms"])
        self.per_layer_overhead_ms: float = float(data.get("per_layer_overhead_ms", 0.0))

    def t_block(self, n_tokens: int) -> float:
        """1D linear interpolation of T_block(N), clamped to grid endpoints."""
        if n_tokens <= self.n_grid[0]:
            return max(0.0, self.t_block_vals[0])
        if n_tokens >= self.n_grid[-1]:
            return max(0.0, self.t_block_vals[-1])
        # Binary search
        lo, hi = 0, len(self.n_grid) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self.n_grid[mid] == n_tokens:
                return max(0.0, self.t_block_vals[mid])
            if self.n_grid[mid] < n_tokens:
                lo = mid
            else:
                hi = mid
        n0, n1 = self.n_grid[lo], self.n_grid[hi]
        if n0 == n1:
            return max(0.0, self.t_block_vals[lo])
        alpha = (n_tokens - n0) / (n1 - n0)
        val = (1.0 - alpha) * self.t_block_vals[lo] + alpha * self.t_block_vals[hi]
        return max(0.0, val)

    def _interp_2d(self, table: List[List[float]], n_tok: int, r_val: int) -> float:
        """Bilinear interpolation on (merge_n_grid, merge_r_grid), clamped to grid."""
        ng = self.merge_n_grid
        rg = self.merge_r_grid

        def _find_bracket(grid: List[int], val: int) -> Tuple[int, int, float]:
            if val <= grid[0]:
                return 0, 0, 0.0
            if val >= grid[-1]:
                last = len(grid) - 1
                return last, last, 0.0
            for idx in range(len(grid) - 1):
                if grid[idx] <= val <= grid[idx + 1]:
                    if grid[idx] == val:
                        return idx, idx, 0.0
                    if grid[idx + 1] == val:
                        return idx + 1, idx + 1, 0.0
                    a = (val - grid[idx]) / (grid[idx + 1] - grid[idx])
                    return idx, idx + 1, a
            return 0, 0, 0.0

        ni0, ni1, an = _find_bracket(ng, n_tok)
        ri0, ri1, ar = _find_bracket(rg, r_val)

        v00 = table[ni0][ri0]
        v01 = table[ni0][ri1]
        v10 = table[ni1][ri0]
        v11 = table[ni1][ri1]

        v0 = (1.0 - ar) * v00 + ar * v01
        v1 = (1.0 - ar) * v10 + ar * v11
        return max(0.0, (1.0 - an) * v0 + an * v1)

    def t_merge(self, n_tokens: int, r_val: int, is_reuse: bool = False) -> float:
        """Bilinearly interpolated merge latency (0 if r_val <= 0)."""
        if r_val <= 0:
            return 0.0
        table = self.t_merge_reuse if is_reuse else self.t_merge_refresh
        return self._interp_2d(table, n_tokens, r_val)

    def predict_latency_ms(
        self,
        token_counts: List[int],
        realized_r: List[int],
        reuse_k: int = 1,
        merge_start_layer: int = 0,
    ) -> float:
        """Predict end-to-end batch latency T(r) in ms."""
        total = self.t_embed_ms + self.t_head_ms
        # Track refresh/reuse cadence faithfully from merge_start_layer
        layers_since_refresh = 0
        for l_idx, (n_l, r_l) in enumerate(zip(token_counts[:-1], realized_r)):
            total += self.t_block(n_l) + self.per_layer_overhead_ms
            if r_l > 0 and l_idx >= merge_start_layer:
                is_reuse = (reuse_k > 1) and (layers_since_refresh % reuse_k != 0)
                total += self.t_merge(n_l, r_l, is_reuse=is_reuse)
                if is_reuse:
                    layers_since_refresh += 1
                else:
                    layers_since_refresh = 1 if reuse_k > 1 else 0
        return max(0.0, total)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "LatencyLUT":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))


def build_latency_lut(
    model_name: str = "deit_tiny_patch16_224",
    device_str: str = "cpu",
    dtype_str: str = "fp32",
    batch_size: int = 16,
    num_threads: int = 4,
    n_step: int = 2,
    n_min: int = 17,
    cfg: Optional[BLGMConfig] = None,
    warmup: int = 20,
    iters: int = 50,
    repeats: int = 3,
) -> LatencyLUT:
    """Measure T_embed, T_head, T_block(N), and T_merge(N, r) on target hardware."""
    if cfg is None:
        cfg = BLGMConfig(r=8, window=7, reuse_k=2, reuse_mode="rescore", protect_p=0.1)

    if device_str == "cpu":
        torch.set_num_threads(num_threads)
    device = torch.device(device_str)
    dtype = torch.float16 if dtype_str == "fp16" else torch.float32

    model = timm.create_model(model_name, pretrained=False).eval().to(device=device, dtype=dtype)
    embed_dim = model.embed_dim
    num_heads = model.blocks[0].attn.num_heads
    head_dim = embed_dim // num_heads

    # 1. Measure T_embed
    x_img = torch.randn(batch_size, 3, 224, 224, device=device, dtype=dtype)

    def run_embed():
        t = model.patch_embed(x_img)
        t = model._pos_embed(t)
        t = model.patch_drop(t)
        _ = model.norm_pre(t)

    t_embed_ms = _measure_median_ms(run_embed, device, warmup=warmup, iters=iters, repeats=repeats)

    # 2. Measure T_head
    x_head = torch.randn(batch_size, 100, embed_dim, device=device, dtype=dtype)

    def run_head():
        t = model.norm(x_head)
        _ = model.forward_head(t)

    t_head_ms = _measure_median_ms(run_head, device, warmup=warmup, iters=iters, repeats=repeats)

    # 3. Measure T_block(N)
    blk = model.blocks[0]
    n_grid = list(range(n_min, 198, n_step))
    if n_grid[-1] != 197:
        n_grid.append(197)

    t_block_ms: Dict[str, float] = {}
    for n_tok in n_grid:
        x_blk = torch.randn(batch_size, n_tok, embed_dim, device=device, dtype=dtype)

        def run_blk():
            _ = blk(x_blk)

        t_block_ms[str(n_tok)] = _measure_median_ms(
            run_blk, device, warmup=warmup, iters=iters, repeats=repeats
        )

    # 4. Measure T_merge(N, r) on coarse grid for refresh and reuse
    merge_n_grid = [25, 50, 80, 115, 155, 197]
    merge_r_grid = [2, 4, 8, 12, 16]
    t_merge_refresh: List[List[float]] = []
    t_merge_reuse: List[List[float]] = []

    for n_tok in merge_n_grid:
        row_ref: List[float] = []
        row_reuse: List[float] = []
        x_m = torch.randn(batch_size, n_tok, embed_dim, device=device, dtype=dtype)
        metric_m = torch.randn(batch_size, n_tok, head_dim, device=device, dtype=dtype)
        a_cls_m = torch.rand(batch_size, n_tok - 1, device=device, dtype=dtype)

        for r_val in merge_r_grid:
            if r_val > (n_tok - 1) // 2:
                # Clamp measurement at feasible r, or measure max feasible
                eff_r = max(1, (n_tok - 1) // 2)
            else:
                eff_r = r_val

            def run_refresh():
                st = init_state(
                    batch_size, 197, cfg.window, device, dtype, [eff_r] * 12, has_cls=True
                )
                st.size = st.size[:, :n_tok, :].clone()
                st.block_id = st.block_id[:, :n_tok].clone()
                st.tid = st.tid[:, :n_tok].clone()
                st.role = st.role[:, :n_tok].clone()
                st.layers_since_refresh = 0
                _ = blgm_merge_step(x_m, metric_m, st, cfg, r_layer=eff_r, a_cls=a_cls_m, has_cls=True)

            row_ref.append(
                _measure_median_ms(run_refresh, device, warmup=warmup, iters=iters, repeats=repeats)
            )

            # Reuse measurement: prebuild a valid cache once, then clone shallow dict each iter
            st_pre = init_state(
                batch_size, 197, cfg.window, device, dtype, [eff_r] * 12, has_cls=True
            )
            st_pre.size = st_pre.size[:, :n_tok, :].clone()
            st_pre.block_id = st_pre.block_id[:, :n_tok].clone()
            st_pre.tid = st_pre.tid[:, :n_tok].clone()
            st_pre.role = st_pre.role[:, :n_tok].clone()
            cfg_reuse = BLGMConfig(
                r=eff_r,
                window=cfg.window,
                reuse_k=max(2, cfg.reuse_k),
                reuse_mode=cfg.reuse_mode,
                protect_p=cfg.protect_p,
            )
            # Populate cache with one refresh step
            x_after = blgm_merge_step(
                x_m, metric_m, st_pre, cfg_reuse, r_layer=1, a_cls=a_cls_m, has_cls=True
            )
            cached_dict = {k: v.clone() for k, v in st_pre.cache.items()}
            x_reuse = x_after.clone()
            metric_reuse = metric_m[:, : x_reuse.shape[1], :].clone()
            a_cls_reuse = torch.rand(batch_size, x_reuse.shape[1] - 1, device=device, dtype=dtype)

            def run_reuse():
                st_r = init_state(
                    batch_size, 197, cfg.window, device, dtype, [eff_r] * 12, has_cls=True
                )
                st_r.size = st_pre.size.clone()
                st_r.block_id = st_pre.block_id.clone()
                st_r.tid = st_pre.tid.clone()
                st_r.role = st_pre.role.clone()
                st_r.cache = cached_dict
                st_r.layers_since_refresh = 1
                _ = blgm_merge_step(
                    x_reuse, metric_reuse, st_r, cfg_reuse, r_layer=eff_r, a_cls=a_cls_reuse, has_cls=True
                )

            row_reuse.append(
                _measure_median_ms(run_reuse, device, warmup=warmup, iters=iters, repeats=repeats)
            )

        t_merge_refresh.append(row_ref)
        t_merge_reuse.append(row_reuse)

    data = {
        "model": model_name,
        "device": device_str,
        "dtype": dtype_str,
        "batch_size": batch_size,
        "num_threads": num_threads if device_str == "cpu" else None,
        "torch": torch.__version__,
        "timm": timm.__version__,
        "t_embed_ms": t_embed_ms,
        "t_head_ms": t_head_ms,
        "t_block_ms": t_block_ms,
        "merge_n_grid": merge_n_grid,
        "merge_r_grid": merge_r_grid,
        "t_merge_refresh_ms": t_merge_refresh,
        "t_merge_reuse_ms": t_merge_reuse,
        "per_layer_overhead_ms": 0.0,
    }
    return LatencyLUT(data)
