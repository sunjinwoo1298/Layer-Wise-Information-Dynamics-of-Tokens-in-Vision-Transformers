#!/usr/bin/env python3
"""Phase 5 Gate 1: compare OUR per-layer-list ToMe/ToMeAG(0,0) with the official ToMe outputs (isolated timm 0.4.12 env) on P5-CAL images only. Diagnostic."""
import json, os, sys
import timm, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.phase4.engine import run_compressed
from src.phase5.data import load_split
from src.phase5.tome_ag import ToMeAG
PAR = os.path.join(ROOT, "results", "phase5_guided_merging", "parity")
torch.set_num_threads(4)
X = load_split("cal")["images"][:50]
model = timm.create_model("deit_tiny_patch16_224", pretrained=True).eval()
vecs = json.load(open(os.path.join(PAR, "vectors.json")))
oc = json.load(open(os.path.join(PAR, "official_p5_token_counts.json")))
ol = torch.load(os.path.join(PAR, "official_p5_logits_first50.pt"), weights_only=False)
meta = json.load(open(os.path.join(PAR, "official_p5_meta.json")))
mism = []
for k, v in vecs.items():
    _, info = run_compressed(model, X[:1], ToMeAG(list(v), 0.0, 0.0))
    if info["entering"] != oc[k]["entering"] or info["leaving"] != oc[k]["leaving"]:
        mism.append(k)
with torch.no_grad():
    ours_ref = torch.cat([model(X[i:i + 25]) for i in range(0, 50, 25)])
res = {"our_timm": timm.__version__, "official": meta, "vectors_compared": len(vecs), "count_mismatches": mism,
       "unpruned_ours_vs_official_max_abs_logit_diff": float((ours_ref - ol["ref_unpatched"]).abs().max()), "logits": {}}
for k in [k for k in ol if k != "ref_unpatched"]:
    lg = torch.cat([run_compressed(model, X[i:i + 25], ToMeAG(list(vecs[k]), 0.0, 0.0))[0] for i in range(0, 50, 25)])
    res["logits"][k] = {"max_abs_logit_diff": float((lg - ol[k]).abs().max()), "pred_agree_with_official": int((lg.argmax(1) == ol[k].argmax(1)).sum()), "n": 50}
res["pass"] = (not mism) and all(v["pred_agree_with_official"] == 50 and v["max_abs_logit_diff"] < 1e-3 for v in res["logits"].values())
json.dump(res, open(os.path.join(PAR, "p5_parity_result.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
