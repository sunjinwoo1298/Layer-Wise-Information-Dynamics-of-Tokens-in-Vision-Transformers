"""Block-Local Guarded Token Merging (BLGM) for Vision Transformers."""

from blgm.config import BLGMConfig
from blgm.patch_timm import apply

__all__ = ["BLGMConfig", "apply"]
