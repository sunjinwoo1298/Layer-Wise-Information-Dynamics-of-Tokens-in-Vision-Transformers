"""
Phase 5 data: decodes the frozen P5 manifests (250 / 250 / 500 images, 1 per class) into tensors, verifying every encoded-image SHA-1 against the manifest.
CAL and DEV are cached on disk (small). P5-CONFIRM is GUARDED and is NEVER cached on disk: it can be loaded only if (a) PHASE5_CONFIRMATORY=1,
(b) frozen_configs.json exists and its bytes and every dependency hash verify, (c) the protocol freeze verifies, (d) no confirmatory marker exists.
Tests must monkeypatch `P5` to a temporary directory; no test may call load_split('confirm') against the real paths.
"""

import glob
import hashlib
import io
import json
import os
from typing import Dict

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P5 = os.path.join(ROOT, "results", "phase5_guided_merging")
CACHE = {"cal": os.path.join(ROOT, "data", "p5_cal_cache.pt"), "dev": os.path.join(ROOT, "data", "p5_dev_cache.pt")}


class ConfirmatoryGuardError(RuntimeError):
    pass


def _sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_protocol_freeze() -> None:
    fz = os.path.join(P5, "protocol_freeze.json")
    if not os.path.isfile(fz):
        raise ConfirmatoryGuardError("protocol_freeze.json missing")
    for rel, h in json.load(open(fz))["file_sha256"].items():
        if _sha(os.path.join(ROOT, rel)) != h:
            raise ConfirmatoryGuardError("protocol-frozen file changed: " + rel)


def verify_frozen_config() -> None:
    fj, fs = os.path.join(P5, "frozen_configs.json"), os.path.join(P5, "frozen_configs.sha256")
    if not os.path.isfile(fj) or not os.path.isfile(fs):
        raise ConfirmatoryGuardError("frozen_configs.json / .sha256 missing")
    if _sha(fj) != open(fs).read().strip():
        raise ConfirmatoryGuardError("frozen_configs.json does not match its recorded SHA-256")
    for rel, h in json.load(open(fj)).get("file_sha256", {}).items():
        if _sha(os.path.join(ROOT, rel)) != h:
            raise ConfirmatoryGuardError("frozen dependency changed after freeze: " + rel)


def guard_confirm() -> None:
    if os.environ.get("PHASE5_CONFIRMATORY") != "1":
        raise ConfirmatoryGuardError("P5-CONFIRM is locked: PHASE5_CONFIRMATORY=1 is required and is set only at Gate 4.")
    if os.path.isfile(os.path.join(P5, "confirmatory_run_done.marker")):
        raise ConfirmatoryGuardError("P5-CONFIRM was already evaluated once; a second run is refused.")
    verify_frozen_config()
    verify_protocol_freeze()


def _decode(rows: np.ndarray, expected_sha1) -> Dict[str, object]:
    import pyarrow.parquet as pq
    from PIL import Image
    from src.data.dataset import get_transforms
    tf = get_transforms(224)
    files = sorted(glob.glob(os.path.join(ROOT, "data", "imagenet_val_parquet", "**", "val-*.parquet"), recursive=True))
    want: Dict[int, list] = {}
    for pos, r in enumerate(rows):
        want.setdefault(int(r), []).append(pos)
    images = torch.empty(len(rows), 3, 224, 224)
    enc = [""] * len(rows)
    off = 0
    for f in files:
        pf = pq.ParquetFile(f)
        r0 = 0
        for g in range(pf.num_row_groups):
            n_g = pf.metadata.row_group(g).num_rows
            hit = [off + r0 + j for j in range(n_g) if (off + r0 + j) in want]
            if hit:
                imgs = pf.read_row_group(g, columns=["image"]).column("image").to_pylist()
                for gr in hit:
                    raw = imgs[gr - off - r0]["bytes"]
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    for pos in want[gr]:
                        images[pos] = tf(im)
                        enc[pos] = hashlib.sha1(raw).hexdigest()
            r0 += n_g
        off += pf.metadata.num_rows
    if enc != list(expected_sha1):
        raise RuntimeError("encoded image SHA-1 mismatch vs manifest")
    return {"images": images, "encoded_sha1": enc}


def load_split(name: str) -> Dict[str, object]:
    """name in {'cal','dev','confirm'} -> dict(images, labels, ids, source_rows). 'confirm' is guarded and never written to disk."""
    if name not in ("cal", "dev", "confirm"):
        raise ValueError(name)
    if name == "confirm":
        guard_confirm()
    man = pd.read_csv(os.path.join(P5, "splits", f"p5_{name}_manifest.csv"))
    rows = man.source_row.to_numpy()
    meta = {"labels": torch.tensor(man.label.to_numpy(), dtype=torch.long), "ids": man.image_id.tolist(), "source_rows": rows}
    if name != "confirm" and os.path.isfile(CACHE[name]):
        d = torch.load(CACHE[name], map_location="cpu", weights_only=False)
        if np.array_equal(np.asarray(d["source_rows"]), rows):
            return d
    d = {**_decode(rows, man.encoded_image_sha1.tolist()), **meta}
    if name != "confirm":
        torch.save(d, CACHE[name])
    return d
