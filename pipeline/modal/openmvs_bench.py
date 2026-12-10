"""OpenMVS textured mesh (plypipe.openmvs, `ply openmvs`) for a bench job on the Volume, on CPU. EVALUATION ONLY when
the job is a dataset scene: results stay off the repo, the site and Hugging Face.

    MODAL_PROFILE=<account> modal run pipeline/modal/openmvs_bench.py --scene <scene> --variant <variant> [--level 1]

The binaries are the CI build (.github/workflows/openmvs.yml, artifact openmvs-linux-x86_64-cpu), passed in with
--tarball. OpenMVS (AGPL) runs unmodified as a separate program. Seam levelling stays off (blacks out charts on the
CPU build). Output: runs/<variant>/openmvs-L<level>/ (openmvs.glb + openmvs-report.json) and the log.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
TARBALL = os.environ.get("OPENMVS_TARBALL", "/var/tmp/echo-max/openmvs/cpu/openmvs-linux-x86_64-cpu.tar.gz")

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgomp1")
         .pip_install("numpy>=1.26", "trimesh>=4", "pillow>=10", "scipy>=1.11", "pycolmap==4.2.1")
         .add_local_file(TARBALL, "/opt/openmvs.tar.gz", copy=True)
         .run_commands("mkdir -p /opt/openmvs && tar xzf /opt/openmvs.tar.gz -C /opt/openmvs ./bin && rm /opt/openmvs.tar.gz",
                       "/opt/openmvs/bin/TextureMesh --help | head -3 || true")
         .add_local_dir(PIPE / "plypipe", "/root/pipeline/plypipe"))
app = modal.App("ply-openmvs-bench")
vol = modal.Volume.from_name("ply-bench")
ROOT = Path("/vol/scannetpp")


@app.function(image=image, cpu=16, memory=65536, timeout=3 * 3600, volumes={"/vol": vol})
def mesh(scene: str, variant: str, level: int = 1, threads: int = 0) -> dict:
    sys.path.insert(0, "/root/pipeline")
    src = ROOT / scene / "runs" / variant / "job"
    job = Path("/tmp/job")
    t0 = time.time()
    shutil.rmtree(job, ignore_errors=True)
    job.mkdir(parents=True)
    for rel in ("data/sparse/0", "dense/images", "dense/masks"):
        if (src / rel).is_dir():
            shutil.copytree(src / rel, job / rel)
    (job / "data").mkdir(exist_ok=True)
    if not (job / "data" / "images").exists():
        (job / "data" / "images").symlink_to(job / "dense" / "images", target_is_directory=True)
    copied = time.time() - t0
    out = Path("/tmp/out") / f"openmvs-L{level}"
    shutil.rmtree(out.parent, ignore_errors=True)
    out.parent.mkdir(parents=True)
    log = Path("/tmp/openmvs.log")
    cmd = [sys.executable, "-m", "plypipe", "openmvs", str(job), "--out", str(out), "--bin-dir", "/opt/openmvs/bin",
           "--resolution-level", str(level), "--max-threads", str(threads), "--seam-leveling", "off"]
    with log.open("w") as f:
        rc = subprocess.run(cmd, cwd="/root/pipeline", stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONPATH": "/root/pipeline"}).returncode
    dst = ROOT / scene / "runs" / variant / f"openmvs-L{level}"
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    shutil.copy(log, dst / "openmvs.log")
    report = {}
    if out.exists():
        for f in out.iterdir():
            shutil.copy(f, dst / f.name)
        if (out / "openmvs-report.json").exists():
            report = json.loads((out / "openmvs-report.json").read_text())
    res = {"scene": scene, "variant": variant, "level": level, "rc": rc, "minutes": round((time.time() - t0) / 60, 1),
           "copySeconds": round(copied, 1), "report": report, "logTail": log.read_text()[-1500:]}
    (dst / "result.json").write_text(json.dumps(res, indent=1))
    vol.commit()
    return res


@app.local_entrypoint()
def main(scene: str = "", variant: str = "", level: int = 1, threads: int = 0):
    if not scene or not variant:
        raise SystemExit("--scene <scene> --variant <variant>")
    print(json.dumps(mesh.remote(scene, variant, level, threads), indent=1)[:6000])
