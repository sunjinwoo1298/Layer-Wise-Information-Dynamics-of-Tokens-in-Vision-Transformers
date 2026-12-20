#!/usr/bin/env python3
"""Phase 5 pre-confirmatory preflight (no confirmatory data touched): frozen hashes, clean state, guard locked without the env var, manifest integrity/disjointness
(from manifests only), analysis validated on dev, dry run completed. Writes gate4_preflight.json; exit code 1 if any check fails."""
import hashlib
import json
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
P5 = os.path.join(ROOT, "results", "phase5_guided_merging")
chk = {}
r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "phase5_freeze_protocol.py"), "--verify"], capture_output=True, text=True)
chk["protocol_freeze_verified"] = r.stdout.strip() == "VERIFIED"
r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "phase5_freeze_configs.py"), "--verify"], capture_output=True, text=True)
chk["frozen_configs_verified"] = r.stdout.strip().endswith("VERIFIED")
chk["frozen_configs_sha256"] = open(os.path.join(P5, "frozen_configs.sha256")).read().strip()
chk["clean_state"] = {"no_marker": not os.path.exists(os.path.join(P5, "confirmatory_run_done.marker")), "no_confirm_arrays": not os.path.isdir(os.path.join(P5, "per_image_results")),
                      "no_confirm_analysis": not os.path.isdir(os.path.join(P5, "confirmatory_analysis")), "no_confirm_cache_on_disk": not os.path.exists(os.path.join(ROOT, "data", "p5_confirm_cache.pt"))}
g = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, r'%s'); from src.phase5.data import load_split; load_split('confirm')" % ROOT], capture_output=True, text=True,
                   env={k: v for k, v in os.environ.items() if k != "PHASE5_CONFIRMATORY"})
chk["loader_locked_without_env_var"] = "ConfirmatoryGuardError" in g.stderr
summ = json.load(open(os.path.join(P5, "splits", "split_summary.json")))
man = {s: pd.read_csv(os.path.join(P5, "splits", f"p5_{s}_manifest.csv")) for s in ("cal", "dev", "confirm")}
chk["manifest_hashes_match_summary"] = all(hashlib.sha256(open(os.path.join(P5, "splits", f"p5_{s}_manifest.csv"), "rb").read()).hexdigest() == summ["splits"][f"p5_{s}"]["manifest_file_sha256"] for s in man)
rows = [set(m.source_row) for m in man.values()]
earlier = set()
for nm in ("p4_dev", "p4_confirm"):
    earlier |= set(pd.read_csv(os.path.join(ROOT, "results", "phase4_adaptive_method_benchmark", "splits", f"{nm}_manifest.csv")).source_row)
chk["p5_splits_disjoint_from_each_other_and_from_phase4_splits"] = (not (rows[0] & rows[1]) and not (rows[0] & rows[2]) and not (rows[1] & rows[2]) and not (set().union(*rows) & earlier))
chk["split_sizes"] = {s: len(m) for s, m in man.items()}
chk["analysis_dev_crosscheck_pass"] = json.load(open(os.path.join(P5, "gate3", "analysis_crosscheck.json")))["pass"]
dry = os.path.join(P5, "gate4_dry_run", "environment.json")
chk["dry_run_completed"] = os.path.isfile(dry) and json.load(open(dry))["status"] == "completed"
chk["all_pass"] = all([chk["protocol_freeze_verified"], chk["frozen_configs_verified"], all(chk["clean_state"].values()), chk["loader_locked_without_env_var"],
                       chk["manifest_hashes_match_summary"], chk["p5_splits_disjoint_from_each_other_and_from_phase4_splits"], chk["analysis_dev_crosscheck_pass"], chk["dry_run_completed"]])
json.dump(chk, open(os.path.join(P5, "gate4_preflight.json"), "w"), indent=1)
print(json.dumps(chk, indent=1))
sys.exit(0 if chk["all_pass"] else 1)
