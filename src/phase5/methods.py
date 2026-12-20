"""
Phase 5: turn a JSON-serialisable method spec into a runnable compressor and evaluate it. Specs:
  {"type": "tome",  "config": [r, inflection]}                    ToMe (r, inflection) (inflection 0 -> constant r)
  {"type": "ag",    "config": [r, inflection], "pi": p, "gamma": g}   attention-guided merging on a ToMe config
  {"type": "vec",   "vector": [r_1..r_12], "pi": p, "gamma": g}   per-layer merge vector (V1; V3 when pi/gamma non-zero)
  {"type": "geo",   "schedule": {"2": K1, "6": K2, "10": K3}, "flops_pct": f}   Phase 3 geometric prune-only reference (CLS-attention scorer)
Everything here is deterministic given the model, images and spec.
"""

import time
from typing import Any, Dict

import torch

from src.phase4.engine import run_compressed
from src.phase5.tome_ag import ToMeAG


def make_compressor(spec: Dict[str, Any]) -> ToMeAG:
    t = spec["type"]
    pi, gm = float(spec.get("pi", 0.0)), float(spec.get("gamma", 0.0))
    if t in ("tome", "ag"):
        r, infl = spec["config"]
        return ToMeAG(int(r) if float(infl) == 0 else (int(r), float(infl)), pi, gm)
    if t == "vec":
        return ToMeAG([int(v) for v in spec["vector"]], pi, gm)
    raise ValueError(t)


def spec_key(spec: Dict[str, Any]) -> str:
    t = spec["type"]
    if t in ("tome", "ag"):
        return f"{t}|{spec['config'][0]}|{spec['config'][1]}|{spec.get('pi', 0.0)}|{spec.get('gamma', 0.0)}"
    if t == "vec":
        return "vec|" + ",".join(map(str, spec["vector"])) + f"|{spec.get('pi', 0.0)}|{spec.get('gamma', 0.0)}"
    return "geo|" + ",".join(f"{k}:{v}" for k, v in sorted(spec["schedule"].items(), key=lambda kv: int(kv[0])))


def run_spec(model, wrapper, X: torch.Tensor, spec: Dict[str, Any], bs: int = 25) -> Dict[str, Any]:
    """Returns logits (n, 1000), analytic flops_pct (realized counts), final-layer token count, per-image auxiliary FLOPs, auxiliary seconds, wall seconds."""
    if spec["type"] == "geo":
        from src.compression.progressive import ProgressivePruner
        pr = ProgressivePruner(wrapper, {int(k): int(v) for k, v in spec["schedule"].items()}, scorer="cls_attention", seed=42)
        t0 = time.time()
        with torch.no_grad():
            lg = torch.cat([pr.forward(X[i:i + bs].to(wrapper.device)).logits.cpu() for i in range(0, len(X), bs)])
        return {"logits": lg, "flops_pct": float(spec["flops_pct"]), "leaving": None, "aux_flops_per_image": float("nan"), "aux_seconds_total": float("nan"),
                "seconds": time.time() - t0}
    from src.phase5.sensitivity import evaluate
    return evaluate(model, X, lambda: make_compressor(spec), bs)
