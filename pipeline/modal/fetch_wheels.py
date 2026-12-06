# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Image-build step: install the GPU worker's CUDA wheels straight from Hugging Face, as pinned by
pipeline/wheels.lock.json, checksums verified. Runs inside the Modal image build with the ply-hf secret, so the
deploying machine needs neither the wheels (167 MB) nor a Hugging Face token."""
import hashlib
import json
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

lock = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name, meta in lock["files"].items():
    p = Path(hf_hub_download(lock["repo"], f"{lock['prefix']}/{name}", repo_type="dataset",
                             revision=lock["revision"], token=os.environ["HF_TOKEN"]))
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != meta["sha256"]:
        raise SystemExit(f"{name}: sha256 {got} does not match the lock ({meta['sha256']})")
    (out / name).write_bytes(p.read_bytes())
    print("wheel", name, meta["bytes"], "ok")
