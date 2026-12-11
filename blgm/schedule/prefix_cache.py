"""Prefix caching for fast exact candidate evaluation from layer l onward."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from blgm.config import BLGMConfig
from blgm.state import BLGMState, init_state
from blgm.utils import parse_r


def clone_state(state: BLGMState) -> BLGMState:
    """Deep-copy a BLGMState so candidate runs never mutate cached state."""
    cloned_cache = None
    if state.cache is not None:
        cloned_cache = {k: v.clone() for k, v in state.cache.items()}
    return BLGMState(
        size=state.size.clone(),
        block_id=state.block_id.clone(),
        tid=state.tid.clone(),
        role=state.role.clone(),
        cache=cloned_cache,
        layers_since_refresh=state.layers_since_refresh,
        fallback_count=state.fallback_count,
        r_schedule=list(state.r_schedule) if state.r_schedule is not None else None,
        layer_idx=state.layer_idx,
        n_orig=state.n_orig,
        token_counts=list(state.token_counts) if state.token_counts is not None else None,
        realized_r=list(state.realized_r) if state.realized_r is not None else None,
        profile_stats=None,
    )


@dataclass
class PrefixCache:
    """Hidden states and BLGMState entering each transformer block."""

    block_inputs: List[torch.Tensor]
    block_states: List[BLGMState]
    logits: torch.Tensor
    realized_r: List[int]
    token_counts: List[int]


def build_prefix_cache(
    model: torch.nn.Module,
    images: torch.Tensor,
    r_schedule: List[int],
    start_layer: int = 0,
    prev_cache: Optional[PrefixCache] = None,
) -> PrefixCache:
    """Run forward pass (or resume from start_layer) and cache inputs/states at each block."""
    model.eval()
    info = model._blgm_info
    cfg: BLGMConfig = info["cfg"]
    n_blocks = len(model.blocks)
    r_sched = parse_r(n_blocks, r_schedule, cfg.merge_start_layer)
    info["r_schedule"] = r_sched

    with torch.inference_mode():
        if start_layer > 0 and prev_cache is not None:
            block_inputs = list(prev_cache.block_inputs[:start_layer])
            block_states = [clone_state(s) for s in prev_cache.block_states[:start_layer]]
            x = prev_cache.block_inputs[start_layer].clone()
            state = clone_state(prev_cache.block_states[start_layer])
            state.r_schedule = list(r_sched)
            info["state"] = state
        else:
            x = model.patch_embed(images)
            x = model._pos_embed(x)
            x = model.patch_drop(x)
            x = model.norm_pre(x)
            state = init_state(
                batch_size=x.shape[0],
                num_tokens=x.shape[1],
                window=cfg.window,
                device=x.device,
                dtype=x.dtype,
                r_schedule=r_sched,
                has_cls=info["has_cls"],
            )
            info["state"] = state
            block_inputs = []
            block_states = []
            start_layer = 0

        for idx in range(start_layer, n_blocks):
            block_inputs.append(x.clone())
            block_states.append(clone_state(state))
            x = model.blocks[idx](x)

        x_norm = model.norm(x)
        logits = model.forward_head(x_norm)

    return PrefixCache(
        block_inputs=block_inputs,
        block_states=block_states,
        logits=logits,
        realized_r=list(state.realized_r),
        token_counts=list(state.token_counts),
    )


def forward_from_prefix(
    model: torch.nn.Module,
    cache: PrefixCache,
    start_layer: int,
    r_schedule: List[int],
) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Resume forward pass from cached block `start_layer` with candidate `r_schedule`."""
    model.eval()
    info = model._blgm_info
    cfg: BLGMConfig = info["cfg"]
    n_blocks = len(model.blocks)
    r_sched = parse_r(n_blocks, r_schedule, cfg.merge_start_layer)
    info["r_schedule"] = r_sched

    x = cache.block_inputs[start_layer].clone()
    state = clone_state(cache.block_states[start_layer])
    state.r_schedule = list(r_sched)
    info["state"] = state

    with torch.inference_mode():
        for idx in range(start_layer, n_blocks):
            x = model.blocks[idx](x)
        x_norm = model.norm(x)
        logits = model.forward_head(x_norm)

    return logits, list(state.realized_r), list(state.token_counts)
