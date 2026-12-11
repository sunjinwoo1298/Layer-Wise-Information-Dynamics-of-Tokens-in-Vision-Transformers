"""Relocation local search (add, remove, shift) with joint, budget, and accuracy modes."""

import time
from typing import Callable, Dict, List, Optional, Tuple

import torch

from blgm.config import BLGMConfig
from blgm.schedule.cost import analytic_schedule_gflops
from blgm.schedule.latency_lut import LatencyLUT
from blgm.schedule.objective import kl_divergence_to_teacher, teacher_agreement
from blgm.schedule.prefix_cache import build_prefix_cache, forward_from_prefix
from blgm.schedule.search import _schedule_cost


def _generate_moves(
    r_cur: List[int],
    step_delta: int,
    merge_start_layer: int,
    active_end_layer: int,
    allow_add: bool = True,
    allow_remove: bool = True,
    allow_shift: bool = True,
) -> List[Tuple[str, Tuple[int, ...], List[int], int]]:
    """Generate all feasible (move_type, move_args, r_cand, earliest_layer) moves."""
    moves: List[Tuple[str, Tuple[int, ...], List[int], int]] = []
    layers = list(range(merge_start_layer, active_end_layer))

    if allow_add:
        for i in layers:
            cand = list(r_cur)
            cand[i] += step_delta
            moves.append(("add", (i,), cand, i))

    if allow_remove:
        for i in layers:
            if r_cur[i] >= step_delta:
                cand = list(r_cur)
                cand[i] -= step_delta
                moves.append(("remove", (i,), cand, i))

    if allow_shift:
        for j in layers:
            if r_cur[j] < step_delta:
                continue
            for i in layers:
                if i == j:
                    continue
                cand = list(r_cur)
                cand[j] -= step_delta
                cand[i] += step_delta
                moves.append(("shift", (j, i), cand, min(i, j)))

    return moves


def local_search_abstract(
    init_r: List[int],
    step_delta: int,
    eval_fn: Callable[[List[int], int], Tuple[List[int], float, float]],
    mode: str = "local",
    lam: float = 0.01,
    budget: Optional[float] = None,
    kl_target: Optional[float] = None,
    merge_start_layer: int = 0,
    max_rounds: int = 50,
    allow_final_layer: bool = True,
) -> List[Dict]:
    """Generic relocation local search loop (used for both real models and unit tests).

    Args:
        init_r: Initial schedule.
        step_delta: Move step size Delta.
        eval_fn: Callable(r_cand, earliest_layer) -> (realized_r, kl, cost).
        mode: "local" (min KL + lam*cost), "budget" (min KL s.t. cost <= budget),
              or "accuracy" (min cost s.t. KL <= kl_target).
        lam: Tradeoff weight for "local" mode.
        budget: Cost cap for "budget" mode.
        kl_target: KL cap for "accuracy" mode.
        merge_start_layer: First layer allowed to merge.
        max_rounds: Maximum relocation rounds.
        allow_final_layer: Whether the last block is eligible (False for ViTs).
    """
    num_layers = len(init_r)
    active_end = num_layers if allow_final_layer else max(merge_start_layer + 1, num_layers - 1)

    r_cur, kl_cur, cost_cur = eval_fn(list(init_r), 0)
    r_cur = list(r_cur)

    def _obj(kl_v: float, cost_v: float) -> Tuple[int, float, float]:
        if mode == "local":
            return (0, kl_v + lam * cost_v, cost_v)
        if mode == "budget":
            assert budget is not None
            feasible = 0 if cost_v <= budget + 1e-9 else 1
            # If infeasible (cost > budget), prioritize lowering cost; once feasible, minimize KL
            primary = kl_v if feasible == 0 else cost_v
            return (feasible, primary, cost_v)
        if mode == "accuracy":
            assert kl_target is not None
            feasible = 0 if kl_v <= kl_target + 1e-9 else 1
            primary = cost_v if feasible == 0 else kl_v
            return (feasible, primary, kl_v)
        raise ValueError(f"Unknown mode: {mode!r}")

    trajectory: List[Dict] = [
        {
            "round": 0,
            "r": list(r_cur),
            "kl": kl_cur,
            "cost": cost_cur,
            "move": "init",
            "round_time_s": 0.0,
        }
    ]

    cur_obj = _obj(kl_cur, cost_cur)
    for rnd in range(1, max_rounds + 1):
        t_rnd = time.perf_counter()
        moves = _generate_moves(
            r_cur,
            step_delta=step_delta,
            merge_start_layer=merge_start_layer,
            active_end_layer=active_end,
            allow_add=True,
            allow_remove=True,
            allow_shift=True,
        )

        best_obj = cur_obj
        best_cand = None

        for m_type, m_args, r_cand, earliest_l in moves:
            realized_c, kl_c, cost_c = eval_fn(r_cand, earliest_l)
            if realized_c == r_cur:
                continue
            cand_obj = _obj(kl_c, cost_c)
            if cand_obj < best_obj:
                best_obj = cand_obj
                best_cand = (realized_c, kl_c, cost_c, f"{m_type}{m_args}")

        if best_cand is None:
            break

        r_cur, kl_cur, cost_cur, move_str = best_cand
        r_cur = list(r_cur)
        cur_obj = best_obj
        trajectory.append(
            {
                "round": rnd,
                "r": list(r_cur),
                "kl": kl_cur,
                "cost": cost_cur,
                "move": move_str,
                "round_time_s": round(time.perf_counter() - t_rnd, 3),
            }
        )

    return trajectory


def run_relocation_local_search(
    model: torch.nn.Module,
    cfg: BLGMConfig,
    images: torch.Tensor,
    init_r: List[int],
    lut: Optional[LatencyLUT] = None,
    step_delta: int = 2,
    objective: str = "latency",
    mode: str = "local",
    lam: float = 0.001,
    budget: Optional[float] = None,
    kl_target: Optional[float] = None,
    min_tokens: int = 17,
    max_rounds: int = 40,
    verbose: bool = True,
) -> Dict:
    """Run faithful prefix-cached relocation local search on `images`."""
    t_total = time.perf_counter()
    model.eval()
    n_layers = len(model.blocks)
    embed_dim = model.embed_dim

    # Teacher logits (r=0)
    r_zero = [0] * n_layers
    teacher_cache = build_prefix_cache(model, images, r_zero, start_layer=0)
    teacher_logits = teacher_cache.logits.clone()

    # Initial schedule prefix cache
    cache = build_prefix_cache(model, images, list(init_r), start_layer=0)
    r_cur = list(cache.realized_r)
    tc_cur = list(cache.token_counts)
    kl_cur = kl_divergence_to_teacher(teacher_logits, cache.logits)
    agree_cur = teacher_agreement(teacher_logits, cache.logits)
    cost_cur = _schedule_cost(tc_cur, r_cur, embed_dim, cfg, lut, objective)
    gflops_cur = analytic_schedule_gflops(tc_cur, embed_dim)
    lat_cur = (
        lut.predict_latency_ms(tc_cur, r_cur, cfg.reuse_k, cfg.merge_start_layer)
        if lut is not None
        else 0.0
    )

    def _obj(kl_v: float, cost_v: float) -> Tuple[int, float, float]:
        if mode == "local":
            return (0, kl_v + lam * cost_v, cost_v)
        if mode == "budget":
            assert budget is not None
            feasible = 0 if cost_v <= budget + 1e-9 else 1
            primary = kl_v if feasible == 0 else cost_v
            return (feasible, primary, cost_v)
        if mode == "accuracy":
            assert kl_target is not None
            feasible = 0 if kl_v <= kl_target + 1e-9 else 1
            primary = cost_v if feasible == 0 else kl_v
            return (feasible, primary, kl_v)
        raise ValueError(f"Unknown mode: {mode!r}")

    trajectory: List[Dict] = [
        {
            "round": 0,
            "r": list(r_cur),
            "token_counts": list(tc_cur),
            "kl": round(kl_cur, 6),
            "agreement": round(agree_cur, 4),
            "pred_latency_ms": round(lat_cur, 3),
            "gflops": round(gflops_cur, 4),
            "cost": round(cost_cur, 4),
            "move": "init",
            "round_time_s": 0.0,
        }
    ]

    cur_obj = _obj(kl_cur, cost_cur)
    active_end = max(cfg.merge_start_layer + 1, n_layers - 1)

    for rnd in range(1, max_rounds + 1):
        t_rnd = time.perf_counter()
        moves = _generate_moves(
            r_cur,
            step_delta=step_delta,
            merge_start_layer=cfg.merge_start_layer,
            active_end_layer=active_end,
            allow_add=True,
            allow_remove=True,
            allow_shift=True,
        )

        best_obj = cur_obj
        best_cand = None

        for m_type, m_args, r_cand, earliest_l in moves:
            logits_c, realized_c, tc_c = forward_from_prefix(
                model, cache, earliest_l, r_cand
            )
            if realized_c == r_cur or tc_c[-1] < min_tokens:
                continue

            kl_c = kl_divergence_to_teacher(teacher_logits, logits_c)
            cost_c = _schedule_cost(tc_c, realized_c, embed_dim, cfg, lut, objective)
            cand_obj = _obj(kl_c, cost_c)
            if cand_obj < best_obj:
                best_obj = cand_obj
                best_cand = (
                    realized_c,
                    tc_c,
                    kl_c,
                    teacher_agreement(teacher_logits, logits_c),
                    cost_c,
                    f"{m_type}{m_args}",
                    earliest_l,
                )

        if best_cand is None:
            break

        r_cur, tc_cur, kl_cur, agree_cur, cost_cur, move_str, earliest_l = best_cand
        r_cur = list(r_cur)
        cur_obj = best_obj
        cache = build_prefix_cache(
            model, images, r_cur, start_layer=earliest_l, prev_cache=cache
        )

        gflops_cur = analytic_schedule_gflops(tc_cur, embed_dim)
        lat_cur = (
            lut.predict_latency_ms(tc_cur, r_cur, cfg.reuse_k, cfg.merge_start_layer)
            if lut is not None
            else 0.0
        )
        rnd_s = time.perf_counter() - t_rnd
        trajectory.append(
            {
                "round": rnd,
                "r": list(r_cur),
                "token_counts": list(tc_cur),
                "kl": round(kl_cur, 6),
                "agreement": round(agree_cur, 4),
                "pred_latency_ms": round(lat_cur, 3),
                "gflops": round(gflops_cur, 4),
                "cost": round(cost_cur, 4),
                "move": move_str,
                "round_time_s": round(rnd_s, 3),
            }
        )
        if verbose:
            print(
                f"round={rnd:2d} move={move_str:14s} N_end={tc_cur[-1]:3d} "
                f"KL={kl_cur:.4f} agree={agree_cur*100:.1f}% "
                f"lat={lat_cur:.1f}ms gflops={gflops_cur:.3f} ({rnd_s:.1f}s)",
                flush=True,
            )

    total_s = time.perf_counter() - t_total
    return {
        "model": getattr(model, "default_cfg", {}).get("architecture", "vit"),
        "mode": mode,
        "objective": objective,
        "step_delta": step_delta,
        "lam": lam,
        "budget": budget,
        "kl_target": kl_target,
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
        "final_r": list(r_cur),
        "trajectory": trajectory,
    }
