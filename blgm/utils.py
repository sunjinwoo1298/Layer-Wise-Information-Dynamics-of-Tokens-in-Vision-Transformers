"""Utility helpers for BLGM."""

import logging
from typing import Union

logger = logging.getLogger("blgm")


def parse_r(
    num_layers: int,
    r: Union[int, list[int]],
    merge_start_layer: int = 0,
) -> list[int]:
    """Normalize r into a per-layer list of length num_layers."""
    if isinstance(r, int):
        sched = [0 if i < merge_start_layer else r for i in range(num_layers)]
        return sched
    sched = list(r)
    if len(sched) != num_layers:
        raise ValueError(
            f"BLGMConfig.r list length ({len(sched)}) must equal num_layers ({num_layers})."
        )
    for i in range(min(merge_start_layer, num_layers)):
        sched[i] = 0
    return sched
