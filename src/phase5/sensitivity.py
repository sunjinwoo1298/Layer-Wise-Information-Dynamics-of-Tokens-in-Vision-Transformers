"""
Phase 5 utilities: analytic counts/FLOPs for per-layer merge vectors, evaluation helper, measured sensitivity tables (V1), an exact DP over the
FLOPs-constrained additive proxy, diverse candidate generation and local-refinement neighbours. No labels are used by the proxy.

Proxy (V1): L_hat(r) = sum_l D[l, rho_l], rho_l = r_l / (T_in,l - 1) (fraction of patch tokens merged at layer l, T_in realized),
D[l, rho] = mean_i KL(p_full || p_merge-only-at-layer-l-with-fraction-rho) measured on P5-CAL, linearly interpolated, monotone in rho.
The additive form ignores layer interactions; the verification step (true agreement on P5-CAL) is the safeguard (Phase 3 lesson).
"""

import time
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.phase4.engine import _attn_f, _mlp_f, fixed_flops, flops_from_counts, flops_pct, run_compressed

LAYERS = 12
RHO = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
BASE = flops_from_counts([197] * LAYERS, [197] * LAYERS)
FIXED_PCT = 100.0 * fixed_flops() / BASE
RES = 0.05                                    # DP FLOPs resolution in percentage points


def counts(rs: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Realized (entering, leaving) token counts per block for a per-layer merge vector (merge happens after attention, before the MLP)."""
    t, ent, lv = 197, [], []
    for r in rs:
        ent.append(t)
        t = t - min(int(r), (t - 1) // 2)
        lv.append(t)
    return ent, lv


def vec_flops_pct(rs: Sequence[int]) -> float:
    return flops_pct(*counts(rs))


def valid_vector(rs: Sequence[int]) -> bool:
    """True iff no layer requests more merges than the 50% cap allows (requested == effective everywhere)."""
    t = 197
    for r in rs:
        if r < 0 or r > (t - 1) // 2:
            return False
        t -= r
    return True


class Ledger:
    """Counts full evaluations (one pass over the tuning images for one candidate) and CPU seconds per method (equal-effort accounting)."""

    def __init__(self):
        self.n: Dict[str, int] = {}
        self.sec: Dict[str, float] = {}

    def add(self, method: str, seconds: float, k: int = 1):
        self.n[method] = self.n.get(method, 0) + k
        self.sec[method] = self.sec.get(method, 0.0) + seconds


def evaluate(model, X: torch.Tensor, make: Callable, bs: int = 25) -> Dict[str, object]:
    t0 = time.time()
    lgs, aux_f, aux_s, nb = [], 0.0, 0.0, 0
    info = None
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lg, info = run_compressed(model, X[i:i + bs], make())
            lgs.append(lg)
            aux_f += info["aux_flops"]
            aux_s += info["aux_seconds"]
            nb += 1
    lg = torch.cat(lgs)
    return {"logits": lg, "pred": lg.argmax(1).numpy(), "flops_pct": flops_pct(info["entering"], info["leaving"]), "leaving": info["leaving"],
            "aux_flops_per_image": aux_f / nb,                 # compress() adds a per-image figure once per batch, so average over batches (not over images)
            "aux_seconds_total": aux_s, "seconds": time.time() - t0}


def mean_kl(ref_logits: torch.Tensor, logits: torch.Tensor) -> float:
    lp = ref_logits.log_softmax(1)
    return float((lp.exp() * (lp - logits.log_softmax(1))).sum(1).mean())


def sensitivity_tables(model, X: torch.Tensor, ref_logits: torch.Tensor, make_ag, ledger: Optional[Ledger] = None, log=print) -> np.ndarray:
    """D[l, 0] = 0 and D[l, j+1] = mean KL when only layer l merges r = round(RHO[j] * 196) (capped at 98) tokens. 12 x 7."""
    D = np.zeros((LAYERS, len(RHO) + 1))
    for l in range(LAYERS):
        for j, rho in enumerate(RHO):
            r = min(int(round(rho * 196)), 98)
            rs = [0] * LAYERS
            rs[l] = r
            ev = evaluate(model, X, lambda rs=rs: make_ag(rs))
            D[l, j + 1] = mean_kl(ref_logits, ev["logits"])
            if ledger:
                ledger.add("V1", ev["seconds"])
        D[l] = np.maximum.accumulate(D[l])
        log(f"[tables] layer {l}: " + " ".join(f"{v:.4f}" for v in D[l]))
    return D


def proxy(D: np.ndarray, rs: Sequence[int]) -> float:
    ent, _ = counts(rs)
    x = np.array([0.0] + RHO)
    return float(sum(np.interp(r / (t - 1), x, D[l]) for l, (r, t) in enumerate(zip(rs, ent))))


@lru_cache(maxsize=None)
def _tables(rmax: int):
    """INC[T][r] (FLOPs bins), TOUT[T][r], RHOT[T][r] for T in 2..197 and 0 <= r <= min(rmax, (T-1)//2); -1 where invalid."""
    inc = np.full((198, rmax + 1), -1, np.int32)
    tout = np.full((198, rmax + 1), -1, np.int32)
    rho = np.zeros((198, rmax + 1))
    for T in range(2, 198):
        for r in range(0, min(rmax, (T - 1) // 2) + 1):
            to = T - r
            inc[T, r] = int(round((_attn_f(T) + _mlp_f(to)) / BASE * 100 / RES))
            tout[T, r] = to
            rho[T, r] = r / (T - 1)
    return inc, tout, rho


def dp_solve(D: np.ndarray, target: float, tol: float = 1.0, rmax: int = 45, top_n: int = 6) -> List[List[int]]:
    """Exact DP minimising the additive proxy over per-layer vectors whose (bin-rounded) FLOPs lie in [target - tol, target + tol]. Returns up to top_n vectors."""
    inc, tout, rho = _tables(rmax)
    x = np.array([0.0] + RHO)
    nb = int(np.ceil((target + tol - FIXED_PCT) / RES)) + 2
    dp = np.full((198, nb), np.inf, np.float32)
    dp[197, 0] = 0.0
    back_t, back_r = [], []
    for l in range(LAYERS):
        cost = np.interp(rho, x, D[l])                       # (198, rmax+1) proxy cost of (T, r) at layer l
        new = np.full_like(dp, np.inf)
        bt = np.zeros((198, nb), np.int16)
        br = np.zeros((198, nb), np.int8)
        for T in np.where(np.isfinite(dp).any(axis=1))[0]:
            row = dp[T]
            for r in range(0, min(rmax, (T - 1) // 2) + 1):
                ib = inc[T, r]
                if ib >= nb:
                    continue
                to = tout[T, r]
                cand = row[:nb - ib] + np.float32(cost[T, r])
                tgt = new[to, ib:]
                m = cand < tgt
                if m.any():
                    tgt[m] = cand[m]
                    bt[to, ib:][m] = T
                    br[to, ib:][m] = r
        dp = new
        back_t.append(bt)
        back_r.append(br)
    lo = int(np.ceil((target - tol - FIXED_PCT) / RES))
    hi = int(np.floor((target + tol - FIXED_PCT) / RES))
    lo, hi = max(lo, 0), min(hi, nb - 1)
    sub = dp[:, lo:hi + 1]
    order = np.argsort(sub, axis=None)[:top_n * 6]
    out, seen = [], set()
    for flat in order:
        T, k = divmod(int(flat), sub.shape[1])
        if not np.isfinite(sub[T, k]):
            break
        fb, rs = lo + k, []
        for l in range(LAYERS - 1, -1, -1):
            r, Tp = int(back_r[l][T, fb]), int(back_t[l][T, fb])
            rs.append(r)
            fb -= int(inc[Tp, r])
            T = Tp
        rs = rs[::-1]
        if tuple(rs) not in seen:
            seen.add(tuple(rs))
            out.append(rs)
        if len(out) >= top_n:
            break
    return out


def candidate_vectors(D: np.ndarray, target: float, tol: float = 1.0, m_keep: int = 24, k_solves: int = 16, sigma: float = 0.25, seed: int = 0) -> List[List[int]]:
    """Diverse near-optimal vectors: one unperturbed + k_solves solves under log-normal-perturbed tables; exact FLOPs window re-check; rank by the
    unperturbed proxy; greedy L-infinity diversity >= 2; at most m_keep returned."""
    rng = np.random.RandomState(seed)
    pool = {tuple(v) for v in dp_solve(D, target, tol)}
    for _ in range(k_solves):
        noise = np.exp(sigma * rng.randn(*D.shape))
        noise[:, 0] = 1.0
        Dn = np.maximum.accumulate(D * noise, axis=1)
        pool |= {tuple(v) for v in dp_solve(Dn, target, tol)}
    cands = [list(v) for v in pool if abs(vec_flops_pct(v) - target) <= tol + 1e-9 and valid_vector(v)]
    cands.sort(key=lambda v: (proxy(D, v), vec_flops_pct(v), v))
    keep: List[List[int]] = []
    for v in cands:
        if all(max(abs(a - b) for a, b in zip(v, u)) >= 2 for u in keep):
            keep.append(v)
        if len(keep) >= m_keep:
            break
    return keep


def neighbours(rs: Sequence[int], target: float, tol: float, k: int, seed: int) -> List[List[int]]:
    """Local-refinement moves: shift s in {1, 2} merge tokens from one layer to another; keep valid in-window vectors; seeded sample of k."""
    out = []
    for i in range(LAYERS):
        for j in range(LAYERS):
            if i == j:
                continue
            for s in (1, 2):
                v = list(rs)
                v[i] += s
                v[j] -= s
                if v[j] >= 0 and valid_vector(v) and abs(vec_flops_pct(v) - target) <= tol + 1e-9:
                    out.append(v)
    rng = np.random.RandomState(seed)
    rng.shuffle(out)
    uniq, seen = [], {tuple(rs)}
    for v in out:
        if tuple(v) not in seen:
            seen.add(tuple(v))
            uniq.append(v)
    return uniq[:k]
