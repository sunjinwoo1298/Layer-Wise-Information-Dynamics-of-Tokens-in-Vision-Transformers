#!/usr/bin/env python3
"""Phase 5: protocol freeze (hash the protocol, related work, power analysis, split manifests/summary, split builder). `--verify` re-checks. Writes in binary."""
import hashlib, json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P5 = os.path.join(ROOT, "results", "phase5_guided_merging")
FILES = ["results/phase5_guided_merging/protocol_v1.md", "results/phase5_guided_merging/related_work.md", "results/phase5_guided_merging/power_analysis.json",
         "results/phase5_guided_merging/splits/p5_cal_manifest.csv", "results/phase5_guided_merging/splits/p5_dev_manifest.csv",
         "results/phase5_guided_merging/splits/p5_confirm_manifest.csv", "results/phase5_guided_merging/splits/split_summary.json",
         "scripts/phase5_make_splits.py", "Features/phase5_guided_merging_plan.md"]
def sha(rel): return hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()
fz = os.path.join(P5, "protocol_freeze.json")
if "--verify" in sys.argv:
    cur = json.load(open(fz))["file_sha256"]
    bad = [r for r, h in cur.items() if sha(r) != h]
    print("VERIFIED" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
if os.path.exists(fz): sys.exit("freeze exists; refusing to overwrite")
rec = {"frozen_at": "2026-11-25 (Gate 0)", "file_sha256": {r: sha(r) for r in FILES}}
raw = json.dumps(rec, indent=1).encode()
open(fz, "wb").write(raw)
open(os.path.join(P5, "protocol_freeze.sha256"), "wb").write(hashlib.sha256(raw).hexdigest().encode())
print(json.dumps(rec, indent=1)); print("freeze sha256", hashlib.sha256(raw).hexdigest())
