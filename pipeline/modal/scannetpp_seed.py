"""ScanNet++ scenes from the user's Drive mirror (`gdrive:datasets/scannetpp`) onto the `ply-bench` Volume, for scoring
the pipeline against a laser reference. EVALUATION ONLY: ScanNet++ is non-commercial research data that may not be
passed on. Nothing from it goes into a twin, the public repo, the public site or Hugging Face.

    MODAL_PROFILE=riccogphoto modal run pipeline/modal/scannetpp_seed.py --step probe --tars data/classroom/classroom-048__a897272241.tar
    MODAL_PROFILE=riccogphoto modal run --detach pipeline/modal/scannetpp_seed.py --step fetch --tars <tar>[,<tar>...]

probe streams a tar once and lists its members (name, bytes) to scannetpp/_probe/<scene>.tsv. fetch streams it again and
keeps only what plypipe needs and what it is scored against (FETCH_KEEP), under scannetpp/<scene>/raw/.

The Drive login comes from the Modal secret `ply-gdrive` (rclone RCLONE_CONFIG_GDRIVE_* variables; the user's call,
6 Dec 2026). The data streams Drive -> container -> Volume and never touches the laptop.
"""
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

import modal

RCLONE = "https://downloads.rclone.org/v1.71.2/rclone-v1.71.2-linux-amd64.zip"
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("curl", "unzip", "ca-certificates", "ffmpeg")
         .run_commands(f"curl -fsSL {RCLONE} -o /tmp/r.zip && unzip -q /tmp/r.zip -d /tmp/r && cp /tmp/r/*/rclone /usr/local/bin/ && rclone version | head -1")
         .pip_install("numpy>=1.26", "scipy>=1.13", "plyfile>=1.0"))
app = modal.App("ply-scannetpp-seed")
vol = modal.Volume.from_name("ply-bench", create_if_missing=True)
gdrive = modal.Secret.from_name("ply-gdrive")
ROOT = Path("/vol/scannetpp")
DRIVE = "gdrive:datasets/scannetpp/"

# members kept by fetch, matched on the path below the scene folder
FETCH_KEEP = (
    "iphone/rgb.mkv", "iphone/rgb.mp4", "iphone/pose_intrinsic_imu.json", "iphone/colmap/", "iphone/exif.json",
    "iphone/nerfstudio/", "scans/mesh_aligned_0.05.ply", "scans/mesh_aligned_0.05_semantic.ply",
    "scans/segments_anno.json", "scans/segments.json", "scans/scan_alignment.json",
    "dslr/colmap/", "dslr/nerfstudio/", "dslr/train_test_lists.json", "dslr/resized_images/",
)


def _stream(tar_path: str):
    """A Popen whose stdout is the tar streamed from Drive."""
    return subprocess.Popen(["rclone", "cat", DRIVE + tar_path, "--drive-chunk-size", "64M", "--buffer-size", "64M"],
                            stdout=subprocess.PIPE, bufsize=1 << 20)


def _scene(tar_path: str) -> str:
    return Path(tar_path).name.removesuffix(".tar")


@app.function(image=image, cpu=2, memory=2048, timeout=1800, secrets=[gdrive], volumes={"/vol": vol})
def probe(tar_path: str) -> dict:
    started = time.time()
    p = _stream(tar_path)
    rows, dirs = [], {}
    with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
        for m in tf:
            rows.append(f"{m.name}\t{m.size}")
            parts = m.name.split("/")
            key = "/".join(parts[1:3]) if len(parts) > 2 else "/".join(parts[1:])
            n, b = dirs.get(key, (0, 0))
            dirs[key] = (n + 1, b + m.size)
    p.wait()
    out = ROOT / "_probe"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{_scene(tar_path)}.tsv").write_text("\n".join(rows) + "\n")
    vol.commit()
    summary = {k: {"files": n, "MB": round(b / 1e6, 1)} for k, (n, b) in sorted(dirs.items())}
    return {"scene": _scene(tar_path), "members": len(rows), "seconds": round(time.time() - started), "dirs": summary}


def _keep(name: str) -> bool:
    rel = name.split("/", 1)[1] if "/" in name else ""
    return any(rel == k or (k.endswith("/") and rel.startswith(k)) for k in FETCH_KEEP)


@app.function(image=image, cpu=2, memory=4096, timeout=3600, secrets=[gdrive], volumes={"/vol": vol})
def fetch(tar_path: str, force: bool = False) -> dict:
    started = time.time()
    scene = _scene(tar_path)
    dst = ROOT / scene / "raw"
    if (ROOT / scene / "fetch.json").exists() and not force:
        return json.loads((ROOT / scene / "fetch.json").read_text())
    dst.mkdir(parents=True, exist_ok=True)
    p = _stream(tar_path)
    kept = {}
    with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
        for m in tf:
            if m.isfile() and _keep(m.name):
                rel = m.name.split("/", 1)[1]
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as src, target.open("wb") as f:
                    while chunk := src.read(1 << 22):
                        f.write(chunk)
                kept[rel] = m.size
    p.wait()
    result = {"scene": scene, "tar": tar_path, "kept": len(kept), "MB": round(sum(kept.values()) / 1e6, 1),
              "seconds": round(time.time() - started), "files": sorted(k for k in kept if not k.startswith(("iphone/colmap", "dslr/colmap")))[:60]}
    (ROOT / scene / "fetch.json").write_text(json.dumps(result, indent=1))
    vol.commit()
    return result


@app.local_entrypoint()
def main(step: str = "probe", tars: str = "", force: bool = False):
    names = [t.strip() for t in tars.split(",") if t.strip()]
    if step not in ("probe", "fetch") or not names:
        raise SystemExit("--step probe|fetch --tars <path below datasets/scannetpp/>[,...]")
    results = probe.map(names, return_exceptions=True) if step == "probe" else fetch.map(names, kwargs={"force": force}, return_exceptions=True)
    for res in results:
        print(json.dumps(res, indent=1, default=str), flush=True)
