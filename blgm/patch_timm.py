"""Patch timm VisionTransformer models for BLGM."""

import copy
import time
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from timm.models.vision_transformer import Attention, Block, VisionTransformer

from blgm.config import BLGMConfig
from blgm.importance import compute_cls_importance
from blgm.merge import blgm_merge_step
from blgm.state import BLGMState, init_state
from blgm.utils import parse_r


class BLGMAttention(Attention):
    """Patched timm Attention that supports proportional attention and O(N*d) CLS importance."""

    def forward(
        self,
        x: torch.Tensor,
        size: Optional[torch.Tensor] = None,
        need_cls_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        bsz, n_tok, ch = x.shape
        qkv = (
            self.qkv(x)
            .reshape(bsz, n_tok, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        a_cls = None
        if need_cls_attn:
            with torch.no_grad():
                a_cls = compute_cls_importance(q[:, :, :1, :], k, self.scale, size)

        if self.fused_attn:
            attn_mask = size.log()[:, None, None, :, 0] if size is not None else None
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            if size is not None:
                attn = attn + size.log()[:, None, None, :, 0]
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            out = attn @ v

        out = out.transpose(1, 2).reshape(bsz, n_tok, ch)
        out = self.proj(out)
        out = self.proj_drop(out)

        metric = k.mean(dim=1)
        return out, metric, a_cls


class BLGMBlock(Block):
    """Patched timm Block that executes BLGM merging between attn and mlp."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        info = self._blgm_info
        cfg: BLGMConfig = info["cfg"]
        state: BLGMState = info["state"]
        layer_idx = state.layer_idx

        attn_size = state.size if (cfg.prop_attn and state.size is not None) else None
        need_cls = (
            cfg.protect_p > 0.0
            and layer_idx >= cfg.guard_start_layer
            and info["has_cls"]
        )

        x_in = x
        profile = info.get("profile", False)
        if profile and state.profile_stats is None:
            state.profile_stats = {"attn_ms": 0.0, "merge_ms": 0.0, "mlp_ms": 0.0}

        if profile:
            t0 = time.perf_counter()
            x_attn, metric, a_cls = self.attn(
                self.norm1(x), size=attn_size, need_cls_attn=need_cls
            )
            x = x + self.drop_path1(self.ls1(x_attn))
            state.profile_stats["attn_ms"] += (time.perf_counter() - t0) * 1000.0
        else:
            x_attn, metric, a_cls = self.attn(
                self.norm1(x), size=attn_size, need_cls_attn=need_cls
            )
            x = x + self.drop_path1(self.ls1(x_attn))

        r_layer = state.r_schedule[layer_idx] if state.r_schedule else 0
        n_before = x.shape[1]
        if r_layer > 0:
            merge_metric = x_in if cfg.metric == "x" else metric
            if profile:
                t1 = time.perf_counter()
                x = blgm_merge_step(
                    x=x,
                    metric=merge_metric,
                    state=state,
                    cfg=cfg,
                    r_layer=r_layer,
                    a_cls=a_cls,
                    has_cls=info["has_cls"],
                )
                state.profile_stats["merge_ms"] += (time.perf_counter() - t1) * 1000.0
            else:
                x = blgm_merge_step(
                    x=x,
                    metric=merge_metric,
                    state=state,
                    cfg=cfg,
                    r_layer=r_layer,
                    a_cls=a_cls,
                    has_cls=info["has_cls"],
                )

        realized = n_before - x.shape[1]
        if state.realized_r is not None:
            state.realized_r.append(realized)
        state.layer_idx += 1
        state.token_counts.append(x.shape[1])

        if profile:
            t2 = time.perf_counter()
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
            state.profile_stats["mlp_ms"] += (time.perf_counter() - t2) * 1000.0
        else:
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


def make_blgm_class(transformer_class):
    class BLGMVisionTransformer(transformer_class):
        """VisionTransformer patched with BLGM state management."""

        def forward(self, *args, **kwargs) -> torch.Tensor:
            info = self._blgm_info
            cfg: BLGMConfig = info["cfg"]
            r_sched = parse_r(len(self.blocks), cfg.r, cfg.merge_start_layer)
            info["r_schedule"] = r_sched
            info["state"] = None
            return super().forward(*args, **kwargs)

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            x = self.patch_embed(x)
            x = self._pos_embed(x)
            x = self.patch_drop(x)
            x = self.norm_pre(x)

            info = self._blgm_info
            cfg: BLGMConfig = info["cfg"]
            info["state"] = init_state(
                batch_size=x.shape[0],
                num_tokens=x.shape[1],
                window=cfg.window,
                device=x.device,
                dtype=x.dtype,
                r_schedule=info["r_schedule"],
                has_cls=info["has_cls"],
            )

            x = self.blocks(x)
            x = self.norm(x)
            return x

    return BLGMVisionTransformer


def apply(
    model: VisionTransformer,
    cfg: BLGMConfig,
    inplace: bool = True,
) -> VisionTransformer:
    """Patch a timm VisionTransformer with BLGM.

    Args:
        model: Pretrained timm VisionTransformer (must have CLS token).
        cfg: BLGMConfig instance.
        inplace: If False, deep-copies model before patching.
    """
    if not inplace:
        model = copy.deepcopy(model)

    # Validate r list length immediately against number of blocks
    parse_r(len(model.blocks), cfg.r, cfg.merge_start_layer)

    BLGMViT = make_blgm_class(model.__class__)
    model.__class__ = BLGMViT
    has_cls = getattr(model, "cls_token", None) is not None
    model._blgm_info = {
        "cfg": cfg,
        "state": None,
        "r_schedule": [],
        "has_cls": has_cls,
        "profile": False,
    }

    for module in model.modules():
        if isinstance(module, Block):
            module.__class__ = BLGMBlock
            module._blgm_info = model._blgm_info
        elif isinstance(module, Attention):
            module.__class__ = BLGMAttention

    return model
