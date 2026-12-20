#!/usr/bin/env python3
"""
Phase 5 Gate 4: the SINGLE confirmatory inference run on P5-CONFIRM (500 images) with the frozen configurations. INFERENCE ONLY: per-image predictions,
top-5 and float16 logits are saved; statistics come afterwards from scripts/phase5_gate5_analysis.py.

    set PHASE5_CONFIRMATORY=1 && conda run --no-capture-output -n minor python -u scripts/phase5_gate4_confirm.py

--dry-run : identical code path on the first 50 P5-DEV images (never P5-CONFIRM), writes under gate4_dry_run/, no marker.
Safeguards: loader guard (env var + verified frozen_configs bytes and dependency hashes + protocol freeze + no marker); the marker
`confirmatory_run_done.marker` is written BEFORE inference ("started") and finalized "completed"/"failed", so a failed run cannot be silently re-run.
The P5-CONFIRM images exist only in memory (never cached on disk). No tuning, substitution or filtering: every spec comes from frozen_configs.json.
"""
import argparse
import json
import os
import platform
import sys
import time
import traceback

import numpy as np
import timm
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
P5 = os.path.join(ROOT, "results", "phase5_guided_merging")
ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
OUT = os.path.join(P5, "gate4_dry_run" if args.dry_run else "per_image_results")
MARK = os.path.join(P5, "confirmatory_run_done.marker")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get("P5_THREADS", "6")))

from src.models.vit_wrapper import ViTWrapper  # noqa: E402
from src.phase5.data import load_split  # noqa: E402
from src.phase5.methods import run_spec  # noqa: E402

fcfg = json.load(open(os.path.join(P5, "frozen_configs.json")))
if args.dry_run:
    d = load_split("dev")
    d = {k: (v[:50] if hasattr(v, "__len__") else v) for k, v in d.items()}
else:
    if os.path.exists(MARK):
        sys.exit("confirmatory marker exists; refusing a second run")
    d = load_split("confirm")                         # guarded: env var + frozen config/dependency hashes + protocol freeze + no marker
    json.dump({"status": "started", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen_configs_sha256": open(os.path.join(P5, "frozen_configs.sha256")).read().strip()},
              open(MARK, "w"))
X, y = d["images"], d["labels"].numpy()
n = len(X)
model = timm.create_model("deit_tiny_patch16_224", pretrained=True).eval()
wrapper = ViTWrapper("deit_tiny_patch16_224", True, None)
t_all = time.time()
status = "failed"
log, runs = [], []
try:
    with torch.no_grad():
        ref = torch.cat([model(X[i:i + 25]) for i in range(0, n, 25)])
    np.savez_compressed(os.path.join(OUT, "reference_unpruned.npz"), pred=ref.argmax(1).numpy().astype(np.int16), labels=y, ids=np.asarray(d["ids"]), logits=ref.half().numpy())
    print(f"reference_unpruned n={n} top1={(ref.argmax(1).numpy() == y).sum()} elapsed={time.time() - t_all:.0f}s", flush=True)
    done = {}
    for r in fcfg["run_specs"]:
        key = json.dumps(r["spec"], sort_keys=True)
        if key not in done:
            ev = run_spec(model, wrapper, X, r["spec"])
            done[key] = ev
        ev = done[key]
        np.savez_compressed(os.path.join(OUT, r["name"] + ".npz"), pred=ev["logits"].argmax(1).numpy().astype(np.int16), top5=ev["logits"].topk(5, 1).indices.numpy().astype(np.int16),
                            logits=ev["logits"].half().numpy(), flops_pct=ev["flops_pct"], aux_flops_per_image=ev["aux_flops_per_image"], aux_seconds_total=ev["aux_seconds_total"])
        runs.append({"name": r["name"], "method": r["method"], "budget": r["budget"], "file": r["name"] + ".npz"})
        log.append({"name": r["name"], "elapsed_s": round(time.time() - t_all, 1)})
        print(f"{r['name']} n={n} flops={ev['flops_pct']:.2f} elapsed={time.time() - t_all:.0f}s", flush=True)
    json.dump({"split": "confirm" if not args.dry_run else "dev-dry-run", "runs": runs, "advancing": fcfg["advancing"], "advancing_for_analysis_validation": fcfg["advancing"], "n": n},
              open(os.path.join(OUT, "run_manifest.json"), "w"), indent=1)
    status = "completed"
except BaseException:
    tb = traceback.format_exc()
    open(os.path.join(OUT, "FAILURE_RECORD.txt"), "w").write(tb)
    print(tb, flush=True)
    raise
finally:
    meta = {"status": status, "dry_run": args.dry_run, "n": n, "elapsed_seconds": round(time.time() - t_all, 1), "threads": torch.get_num_threads(), "torch": torch.__version__,
            "timm": timm.__version__, "python": platform.python_version(), "platform": platform.platform(), "log": log,
            "frozen_configs_sha256": open(os.path.join(P5, "frozen_configs.sha256")).read().strip()}
    json.dump(meta, open(os.path.join(P5, "confirmatory_environment.json") if not args.dry_run else os.path.join(OUT, "environment.json"), "w"), indent=1)
    if not args.dry_run:
        json.dump({"status": status, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(MARK, "w"))
print("DONE", status)
