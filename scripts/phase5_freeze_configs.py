#!/usr/bin/env python3
"""
Phase 5 Gate 3 close-out: freeze the confirmatory configurations. Builds frozen_configs.json from gate2/selection.json and gate3/dev_results.json (advance decisions),
records the run list, the checkpoint SHA-256 and the SHA-256 of every dependency (including the analysis script and the confirmatory runner), and writes
frozen_configs.sha256 (binary). Refuses to overwrite. `--verify` re-checks (same logic as the confirmatory loader guard).
"""
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
P5 = os.path.join(ROOT, "results", "phase5_guided_merging")
FJ, FS = os.path.join(P5, "frozen_configs.json"), os.path.join(P5, "frozen_configs.sha256")
CKPT = r"C:\Users\rohit\.cache\huggingface\hub\models--timm--deit_tiny_patch16_224.fb_in1k\snapshots\80e968688553f219e4a86f940ed945a23709c16f\model.safetensors"
DEPS = ["src/phase5/__init__.py", "src/phase5/data.py", "src/phase5/methods.py", "src/phase5/sensitivity.py", "src/phase5/stats.py", "src/phase5/tome_ag.py",
        "src/phase4/__init__.py", "src/phase4/engine.py", "src/phase4/tome.py", "src/compression/progressive.py", "src/models/vit_wrapper.py",
        "scripts/phase5_gate2_calibration.py", "scripts/phase5_gate3_dev.py", "scripts/phase5_gate4_confirm.py", "scripts/phase5_gate5_analysis.py",
        "scripts/phase5_freeze_protocol.py", "results/phase5_guided_merging/protocol_v1.md", "results/phase5_guided_merging/protocol_freeze.json",
        "results/phase5_guided_merging/gate2/selection.json", "results/phase5_guided_merging/gate3/dev_results.json",
        "results/phase5_guided_merging/splits/p5_confirm_manifest.csv", "results/phase5_guided_merging/parity/p5_parity_result.json",
        "results/phase3_budget_aware_allocation/frozen_schedules.json", "results/phase4_adaptive_method_benchmark/frozen_method_configs.json"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


if "--verify" in sys.argv:
    from src.phase5.data import verify_frozen_config
    verify_frozen_config()
    print("VERIFIED")
    sys.exit(0)
if os.path.exists(FJ):
    sys.exit("frozen_configs.json exists; refusing to overwrite")
sel = json.load(open(os.path.join(P5, "gate2", "selection.json")))
dev = json.load(open(os.path.join(P5, "gate3", "dev_results.json")))
adv = [m for m in ("V1", "V2", "V3") if dev["decision"].get(m, {}).get("advances")]
methods = ["V0", "V0b", "V0P4", "GEO"] + adv
runs = [{"name": f"{m}_B{B}", "method": m, "budget": B, "spec": dev["specs"][m][str(B)]} for m in methods for B in (40, 50, 60, 70) if str(B) in dev["specs"][m]]
rec = {"status": "frozen before the confirmatory run", "advancing": adv, "not_advancing": [m for m in ("V1", "V2", "V3") if m not in adv],
       "advance_decision": {m: {k: v for k, v in dev["decision"][m].items() if k != "cal_selection"} for m in dev["decision"]},
       "run_specs": runs, "checkpoint_sha256": sha(CKPT), "n_confirm": 500, "n_dev": dev["n_dev"],
       "protocol": "protocol_v1.md (hash in file_sha256)", "analysis": "scripts/phase5_gate5_analysis.py --split confirm (hash in file_sha256)",
       "file_sha256": {r: sha(os.path.join(ROOT, r)) for r in DEPS}}
raw = json.dumps(rec, indent=1).encode()
open(FJ, "wb").write(raw)
open(FS, "wb").write(hashlib.sha256(raw).hexdigest().encode())
print(json.dumps({k: rec[k] for k in ("advancing", "not_advancing")}), "frozen_configs sha256", hashlib.sha256(raw).hexdigest())
