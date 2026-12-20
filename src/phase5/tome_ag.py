"""
Phase 5 merge operator: ToMe-style bipartite soft matching with two optional, training-free, attention-guided modifications.

  * protection (pi): the top-pi fraction of A-set patch tokens, ranked by head-mean [CLS] attention, may not be merge SOURCES. Protection never
    reduces the realized merge count: n_protected = min(floor(pi * |A patches|), |A patches| - r), so token counts (and analytic FLOPs) equal ToMe's.
  * weighting (gamma): merged token = sum_i s_i w_i x_i / sum_i s_i w_i with w_i = clamp(a_i / mean(a), 0.1, 10)^gamma (a_i = [CLS] attention to token i,
    [CLS] weight 1); sizes still accumulate as plain sums (proportional attention is unchanged).
With (pi, gamma) = (0, 0) this is bit-identical to src.phase4.tome.ToMe (unit-tested). r can be an int, an (r, inflection) pair, or an explicit per-layer list.
"""

import time
from typing import List

import torch

from src.phase4.engine import Compressor
from src.phase4.tome import LAYERS, parse_r


def matching(metric: torch.Tensor, r: int, protect_idx=None):
    """ToMe bipartite soft matching (same operations/order as src.phase4.tome.bipartite_soft_matching). protect_idx: (B, n) A-set indices (>=1) that cannot be sources."""
    T = metric.shape[1]
    r = min(r, (T - 1) // 2)
    if r <= 0:
        return None, 0
    metric = metric / metric.norm(dim=-1, keepdim=True)
    a, b = metric[:, ::2, :], metric[:, 1::2, :]
    scores = a @ b.transpose(-1, -2)
    scores[:, 0, :] = -float("inf")
    if protect_idx is not None and protect_idx.shape[1] > 0:
        scores.scatter_(1, protect_idx[..., None].expand(-1, -1, scores.shape[-1]), -float("inf"))
    node_max, node_idx = scores.max(dim=-1)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]
    unm_idx = edge_idx[:, r:, :]
    src_idx = edge_idx[:, :r, :]
    dst_idx = node_idx[..., None].gather(dim=1, index=src_idx)
    unm_idx = unm_idx.sort(dim=1)[0]

    def merge(x: torch.Tensor, mode: str) -> torch.Tensor:
        src, dst = x[:, ::2, :], x[:, 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=1, index=unm_idx.expand(n, t1 - r, c))
        s = src.gather(dim=1, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(1, dst_idx.expand(n, r, c), s, reduce=mode)
        return torch.cat([unm, dst], dim=1)

    return merge, r


class ToMeAG(Compressor):
    name = "tome_ag"
    uses_size = True
    needs_keys = True

    def __init__(self, r, pi: float = 0.0, gamma: float = 0.0, num_layers: int = LAYERS):
        self.rs: List[int] = parse_r(num_layers, r)
        self.r_spec, self.pi, self.gamma = r, float(pi), float(gamma)
        self.needs_attn_cls = self.pi > 0 or self.gamma > 0

    def compress(self, i, x, attn_cls, keys):
        t0 = time.perf_counter()
        T = keys.shape[1]
        r_req = self.rs[i]
        r_eff = min(r_req, (T - 1) // 2)
        merge = None
        if r_eff > 0:
            protect = None
            if self.pi > 0 and attn_cls is not None:
                n_a = (T + 1) // 2 - 1                                   # A-set patch tokens (positions 2, 4, ...)
                n_prot = min(int(self.pi * n_a), n_a - r_eff)
                if n_prot > 0:
                    protect = attn_cls[:, 1::2].topk(n_prot, dim=1).indices + 1     # cls_row index j <-> token j+1; A-set index of token 2k is k
            merge, r_eff = matching(keys, r_req, protect)
        if merge is not None:
            if self.gamma > 0 and attn_cls is not None:
                a = attn_cls / attn_cls.mean(dim=1, keepdim=True)
                w = torch.cat([torch.ones_like(a[:, :1]), a.clamp(0.1, 10.0) ** self.gamma], dim=1)[..., None]
                mass = self.size * w
                x = merge(x * mass, "sum") / merge(mass, "sum")
                self.size = merge(self.size, "sum")
            else:
                x = merge(x * self.size, "sum")
                self.size = merge(self.size, "sum")
                x = x / self.size
            self.aux_flops += 2.0 * ((T + 1) // 2) * (T // 2) * keys.shape[-1]
        self.events.append({"block": i, "r_requested": r_req, "r_effective": r_eff})
        self.aux_seconds += time.perf_counter() - t0
        return x
