"""Marginal greedy search for latency-aware BLGM merge schedules."""

import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch

from blgm.config import BLGMConfig
from blgm.schedule.cost import analytic_schedule_gflops, token_counts_from_r
from blgm.schedule.latency_lut import LatencyLUT
from blgm.schedule.objective import kl_divergence_to_teacher, teacher_agreement
from blgm.schedule.prefix_cache import build_prefix_cache, forward_from_prefix


def _schedule_cost(
    token_counts: List[int],
    realized_r: List[int],
    embed_dim: int,
    cfg: BLGMConfig,
    lut: Optional[LatencyLUT],
    objective: str,
) -> float:
    if objective == "latency":
        assert lut is not None, "Latency objective requires a LatencyLUT"
        return lut.predict_latency_ms(
            token_counts,
            realized_r,
            reuse_k=cfg.reuse_k,
            merge_start_layer=cfg.merge_start_layer,
        )
    if objective == "flops":
        return analytic_schedule_gflops(token_counts, embed_dim)
    raise ValueError(f"Unknown objective: {objective!r}")


def greedy_search_abstract(
    num_layers: int,
    step_delta: int,
    eval_fn: Callable[[List[int], int], Tuple[List[int], float, float]],
    merge_start_layer: int = 0,
    max_steps: Optional[int] = None,
    kl_max: Optional[float] = None,
) -> List[Dict]:
    """Generic marginal greedy search loop (used for both real models and unit tests).

    Args:
        num_layers: Number of blocks L.
        step_delta: Step size Delta added to r_l.
        eval_fn: Callable(r_cand, changed_layer) -> (realized_r, kl, cost).
        merge_start_layer: First layer allowed to merge.
        max_steps: Optional step cap.
        kl_max: Optional KL stopping threshold.
    """
    r_cur = [0] * num_layers
    realized_cur, kl_cur, cost_cur = eval_fn(r_cur, 0)
    r_cur = list(realized_cur)

    trajectory: List[Dict] = [
        {
            "step": 0,
            "r": list(r_cur),
            "kl": kl_cur,
            "cost": cost_cur,
            "changed_layer": None,
            "step_time_s": 0.0,
        }
    ]

    infeasible = set()
    step = 0
    while True:
        if max_steps is not None and step >= max_steps:
            break
        t_step = time.perf_counter()
        best_key = None
        best_cand = None

        for l_idx in range(merge_start_layer, num_layers):
            if l_idx in infeasible:
                continue
            r_cand = list(r_cur)
            r_cand[l_idx] += step_delta
            realized_cand, kl_cand, cost_cand = eval_fn(r_cand, l_idx)
            if realized_cand[l_idx] == r_cur[l_idx]:
                infeasible.add(l_idx)
                continue

            delta_kl = kl_cand - kl_cur
            delta_cost = cost_cur - cost_cand

            if delta_kl < 0.0 and delta_cost > 0.0:
                key = (1, math.inf, delta_cost, -l_idx)
            elif delta_cost > 0.0:
                key = (0, delta_cost / max(delta_kl, 1e-6), delta_cost, -l_idx)
            else:
                key = (-1, -max(delta_kl, 1e-6), delta_cost, -l_idx)

            if best_key is None or key > best_key:
                best_key = key
                best_cand = (realized_cand, kl_cand, cost_cand, l_idx)

        if best_cand is None:
            break

        step += 1
        r_cur, kl_cur, cost_cur, best_l = best_cand
        r_cur = list(r_cur)
        step_s = time.perf_counter() - t_step
        trajectory.append(
            {
                "step": step,
                "r": list(r_cur),
                "kl": kl_cur,
                "cost": cost_cur,
                "changed_layer": best_l,
                "step_time_s": round(step_s, 3),
            }
        )
        if kl_max is not None and kl_cur > kl_max:
            break

    return trajectory


def run_marginal_greedy_search(
    model: torch.nn.Module,
    cfg: BLGMConfig,
    images: torch.Tensor,
    lut: Optional[LatencyLUT] = None,
    step_delta: int = 2,
    objective: str = "latency",
    sensitivity: str = "marginal",
    lazy_m: int = 0,
    min_tokens: int = 17,
    kl_max: Optional[float] = None,
    max_steps: Optional[int] = None,
    verbose: bool = True,
) -> Dict:
    """Run faithful marginal greedy schedule search on `images` (search split)."""
    t_total = time.perf_counter()
    model.eval()
    n_layers = len(model.blocks)
    embed_dim = model.embed_dim

    # Teacher logits (r=0)
    r_zero = [0] * n_layers
    cache = build_prefix_cache(model, images, r_zero, start_layer=0)
    teacher_logits = cache.logits.clone()
    kl_cur = 0.0
    agree_cur = 1.0
    r_cur = list(cache.realized_r)
    tc_cur = list(cache.token_counts)
    cost_cur = _schedule_cost(tc_cur, r_cur, embed_dim, cfg, lut, objective)
    gflops_cur = analytic_schedule_gflops(tc_cur, embed_dim)
    lat_cur = (
        lut.predict_latency_ms(tc_cur, r_cur, cfg.reuse_k, cfg.merge_start_layer)
        if lut is not None
        else 0.0
    )

    trajectory: List[Dict] = [
        {
            "step": 0,
            "r": list(r_cur),
            "token_counts": list(tc_cur),
            "kl": kl_cur,
            "agreement": agree_cur,
            "pred_latency_ms": round(lat_cur, 3),
            "gflops": round(gflops_cur, 4),
            "changed_layer": None,
            "infeasible_layers": [],
            "step_time_s": 0.0,
        }
    ]

    # Precompute independent sensitivity at r=0 if requested (ablation S2)
    indep_dkl: Optional[Dict[int, float]] = None
    if sensitivity == "independent":
        indep_dkl = {}
        for l_idx in range(cfg.merge_start_layer, n_layers):
            r_cand = list(r_zero)
            r_cand[l_idx] += step_delta
            logits_c, _, _ = forward_from_prefix(model, cache, l_idx, r_cand)
            indep_dkl[l_idx] = kl_divergence_to_teacher(teacher_logits, logits_c)

    infeasible = {n_layers - 1}  # Final block has 0 CLS KL and 0 T_block savings
    prev_scores: Dict[int, float] = {}
    last_changed_layer: Optional[int] = None
    lazy_mismatches = 0
    step = 0

    while True:
        if max_steps is not None and step >= max_steps:
            break
        t_step = time.perf_counter()
        if step > 0 and last_changed_layer is not None:
            cache = build_prefix_cache(
                model, images, r_cur, start_layer=last_changed_layer, prev_cache=cache
            )

        # Determine candidate layers (all feasible, or lazy top-M + last_changed)
        all_feasible = [
            l for l in range(cfg.merge_start_layer, n_layers) if l not in infeasible
        ]
        if not all_feasible:
            break

        if lazy_m > 0 and prev_scores:
            ranked = sorted(
                all_feasible, key=lambda l: prev_scores.get(l, math.inf), reverse=True
            )
            cand_layers = list(dict.fromkeys(ranked[:lazy_m] + ([last_changed_layer] if last_changed_layer in all_feasible else [])))
        else:
            cand_layers = all_feasible

        best_key = None
        best_cand = None
        new_scores: Dict[int, float] = {}

        for l_idx in cand_layers:
            r_cand = list(r_cur)
            r_cand[l_idx] += step_delta
            logits_c, realized_c, tc_c = forward_from_prefix(model, cache, l_idx, r_cand)

            if realized_c[l_idx] == r_cur[l_idx] or tc_c[-1] < min_tokens:
                infeasible.add(l_idx)
                continue

            kl_c = kl_divergence_to_teacher(teacher_logits, logits_c)
            if sensitivity == "independent" and indep_dkl is not None:
                delta_kl = indep_dkl[l_idx]
            else:
                delta_kl = kl_c - kl_cur

            cost_c = _schedule_cost(tc_c, realized_c, embed_dim, cfg, lut, objective)
            delta_cost = cost_cur - cost_c

            if delta_kl < 0.0 and delta_cost > 0.0:
                score_val = math.inf
                key = (1, math.inf, delta_cost, -l_idx)
            elif delta_cost > 0.0:
                score_val = delta_cost / max(delta_kl, 1e-6)
                key = (0, score_val, delta_cost, -l_idx)
            else:
                # Fallback when delta_cost <= 0 (e.g. T_merge startup / tile cliff):
                # rank by downstream token savings per unit KL
                tok_saved = sum(a - b for a, b in zip(tc_cur[:-1], tc_c[:-1]))
                score_val = tok_saved / max(delta_kl, 1e-6)
                key = (-1, score_val, delta_cost, -l_idx)

            new_scores[l_idx] = score_val
            if best_key is None or key > best_key:
                best_key = key
                best_cand = (
                    realized_c,
                    tc_c,
                    kl_c,
                    teacher_agreement(teacher_logits, logits_c),
                    cost_c,
                    l_idx,
                )

        if best_cand is None:
            break

        step += 1
        r_cur, tc_cur, kl_cur, agree_cur, cost_cur, best_l = best_cand
        r_cur = list(r_cur)
        last_changed_layer = best_l
        prev_scores.update(new_scores)

        gflops_cur = analytic_schedule_gflops(tc_cur, embed_dim)
        lat_cur = (
            lut.predict_latency_ms(tc_cur, r_cur, cfg.reuse_k, cfg.merge_start_layer)
            if lut is not None
            else 0.0
        )
        step_s = time.perf_counter() - t_step

        trajectory.append(
            {
                "step": step,
                "r": list(r_cur),
                "token_counts": list(tc_cur),
                "kl": round(kl_cur, 6),
                "agreement": round(agree_cur, 4),
                "pred_latency_ms": round(lat_cur, 3),
                "gflops": round(gflops_cur, 4),
                "changed_layer": best_l,
                "infeasible_layers": sorted(infeasible),
                "step_time_s": round(step_s, 3),
            }
        )
        if verbose:
            print(
                f"step={step:2d} layer={best_l:2d} N_end={tc_cur[-1]:3d} "
                f"KL={kl_cur:.4f} agree={agree_cur*100:.1f}% "
                f"lat={lat_cur:.1f}ms gflops={gflops_cur:.3f} "
                f"infeas={sorted(infeasible)} ({step_s:.1f}s)",
                flush=True,
            )

        if kl_max is not None and kl_cur > kl_max:
            break

    total_s = time.perf_counter() - t_total
    return {
        "model": getattr(model, "default_cfg", {}).get("architecture", "vit"),
        "objective": objective,
        "sensitivity": sensitivity,
        "step_delta": step_delta,
        "lazy_m": lazy_m,
        "lazy_mismatches": lazy_mismatches,
        "total_time_s": round(total_s, 2),
        "config": {
            "window": cfg.window,
            "reuse_k": cfg.reuse_k,
            "reuse_mode": cfg.reuse_mode,
            "protect_p": cfg.protect_p,
            "guard_start_layer": cfg.guard_start_layer,
            "merge_start_layer": cfg.merge_start_layer,
            "fallback": cfg.fallback,
        },
        "trajectory": trajectory,
    }
