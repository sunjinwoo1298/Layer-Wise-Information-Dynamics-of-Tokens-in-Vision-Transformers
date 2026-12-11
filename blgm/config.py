"""Configuration for Block-Local Guarded Token Merging (BLGM)."""

from dataclasses import dataclass
from typing import Union


@dataclass
class BLGMConfig:
    """Configuration for BLGM token merging on ViT/DeiT models."""

    r: Union[int, list[int]] = 8
    merge_start_layer: int = 0
    window: int = 14
    reuse_k: int = 1
    reuse_mode: str = "cached"  # "cached" | "rescore"
    protect_p: float = 0.0
    guard_start_layer: int = 0
    prop_attn: bool = True
    metric: str = "k"  # "k" | "x"
    one_to_one: bool = False
    fallback: str = "global"  # "global" | "skip"
    use_grouped: bool = True
    random_pair: bool = False  # Control C1: random pairing within window
    random_protect: bool = False  # Control C2: random protection instead of CLS-based

    def __post_init__(self) -> None:
        if self.reuse_k < 1:
            raise ValueError(f"reuse_k must be >= 1, got {self.reuse_k}")
        if self.reuse_mode not in ("cached", "rescore"):
            raise ValueError(f"Invalid reuse_mode: {self.reuse_mode!r}")
        if not (0.0 <= self.protect_p < 1.0):
            raise ValueError(f"protect_p must be in [0, 1), got {self.protect_p}")
        if self.metric not in ("k", "x"):
            raise ValueError(f"Invalid metric: {self.metric!r}")
        if self.fallback not in ("global", "skip"):
            raise ValueError(f"Invalid fallback: {self.fallback!r}")
        if self.window < 1:
            raise ValueError(f"window must be >= 1, got {self.window}")
