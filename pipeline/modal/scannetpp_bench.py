"""R3 bench on ScanNet++ (results are kept out of the repo, with the data): the production pipeline on a scene's iPhone video, scored against its laser
scan, with and without the wall/ceiling fill, optionally with the input broken on purpose. EVALUATION ONLY.

    MODAL_PROFILE=riccogphoto modal run pipeline/modal/scannetpp_bench.py --step prep --scenes classroom-047__8283161f1b
    MODAL_PROFILE=riccogphoto modal run --detach pipeline/modal/scannetpp_bench.py --step run --scenes <scene> --variant base
    MODAL_PROFILE=riccogphoto modal run pipeline/modal/scannetpp_bench.py --step rescore --scenes <scene> --variant base
    MODAL_PROFILE=riccogphoto modal run pipeline/modal/scannetpp_bench.py --step collect

A variant is a name in VARIANTS: plypipe arguments plus an optional degradation applied to the frames before the solve.
Every run writes scannetpp/<scene>/runs/<variant>/{bench.json, job/} on the `ply-bench` Volume; a rerun resumes from
the saved job (plypipe skips finished stages). The function timeout is the stop-loss.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PIPE = HERE.parent

if modal.is_local():
    from ply_modal import image as worker_image  # noqa: E402
else:
    worker_image = modal.Image.debian_slim()

image = worker_image  # plypipe is mounted by the worker image; plyfile is in it
cpu_image = (modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg")
             .pip_install("numpy>=1.26", "scipy>=1.13", "plyfile>=1.0", "opencv-python-headless>=4.9")
             .add_local_dir(PIPE / "plypipe", "/root/pipeline/plypipe"))
app = modal.App("ply-scannetpp-bench")
vol = modal.Volume.from_name("ply-bench")
hf = modal.Secret.from_name("ply-hf")
ROOT = Path("/vol/scannetpp")
WORK = Path("/tmp/bench")
ENV = {"PYTHONPATH": "/root/pipeline", "MPLBACKEND": "Agg", "PLY_CACHE_DIR": "/tmp/ply-cache"}
RUN_TIMEOUT_S = 150 * 60
BASE_ARGS = ["--no-labels", "--no-people-mask"]  # not scored, and ScanNet++ is anonymised already

# name -> (plypipe args, degradation or None). Degradations: docs/R3-BENCH.md
VARIANTS: dict[str, tuple[list[str], dict | None]] = {
    "base": ([], None),
    "base2": ([], None),                                  # the same again: the noise floor
    "d1-wall": ([], {"kind": "drop-wall"}),               # every frame that sees one chosen wall removed
    "d1v-wall": ([], {"kind": "black-wall"}),             # the same, blacked out in the VIDEO: refill cannot bring it back
    "d2v-gap": ([], {"kind": "black-cut", "seconds": 15}),  # 15 s blacked out mid-video
    "d2-gap": ([], {"kind": "cut", "seconds": 15}),       # a 15 s stretch cut from the middle
    "d3-fast": ([], {"kind": "thin", "keep": 3, "share": 0.3}),  # every 3rd frame kept over 30% of the walk
    "f2-seed": (["--plane-seed"], None),                  # F2, trained again on base's solve
    "f5-depth": (["--depth-loss"], None),                 # haze: depth at the solve's track points, on base's solve
    "f6-opreg": (["--opacity-reg", "0.05"], None),        # haze: 5x the MCMC opacity regulariser, on base's solve
    "dslr-base": (["--camera-model", "OPENCV_FISHEYE"], None),   # the DSLR fisheye photos: the stand-in for the DJI's wide lens
    "d1-wall-seed": (["--plane-seed"], {"kind": "drop-wall"}),  # F2 on d1's solve
}
# variants that start from another variant's solve and only train + export again
CARVE = False   # free-space carving scores (parked 6 Dec: 2-3 points of fog)
REUSE = {"f2-seed": "base", "d1-wall-seed": "d1-wall", "f5-depth": "base", "f6-opreg": "base"}


def _run(cmd: list[str], deadline: float, log: Path) -> str | None:
    print("$", " ".join(cmd), flush=True)
    with log.open("a") as f:
        proc = subprocess.Popen(cmd, env={**os.environ, **ENV}, start_new_session=True, stdout=f, stderr=subprocess.STDOUT)
        try:
            code = proc.wait(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return "stop-loss: still running at the deadline"
    return None if code == 0 else f"plypipe exited with {code}"


def _fps(video: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout.strip()
    a, b = (out.split("/") + ["1"])[:2]
    return float(a) / float(b or 1)


@app.function(image=cpu_image, cpu=4, memory=16384, timeout=1800, volumes={"/vol": vol})
def prep(scene: str) -> dict:
    sys.path.insert(0, "/root/pipeline")
    from plypipe import scannetpp
    import numpy as np
    raw, ref = ROOT / scene / "raw", ROOT / scene / "reference"
    meta, pts, cls = scannetpp.build_reference(raw)
    meta["fps"] = _fps(raw / "iphone" / "rgb.mkv")
    meta["videoSeconds"] = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                                 str(raw / "iphone" / "rgb.mkv")], capture_output=True, text=True).stdout.strip() or 0)
    ref.mkdir(parents=True, exist_ok=True)
    np.save(ref / "ref_points.npy", pts)
    np.save(ref / "ref_classes.npy", cls)
    (ref / "meta.json").write_text(json.dumps(meta))
    vol.commit()
    return {"scene": scene, **{k: meta[k] for k in ("classSource", "points", "classes", "fps", "videoSeconds", "bounds")},
            "gtFrames": len(meta["gtFrames"])}


def degrade(job: Path, spec: dict, ref: dict, fps: float) -> dict:
    """Remove frames from <job>/frames (and frames_index.json) before the solve, as the variant says."""
    import numpy as np
    index = json.loads((job / "frames_index.json").read_text())
    frames_dir = job / "frames"
    t = np.array([float(e.get("t") or 0) for e in index])
    drop = np.zeros(len(index), bool)
    kind = spec["kind"]
    if kind == "cut":
        mid = (t.min() + t.max()) / 2
        drop = np.abs(t - mid) < spec["seconds"] / 2
    elif kind == "thin":
        span = (t.max() - t.min()) * spec["share"]
        lo = t.min() + (t.max() - t.min() - span) / 2
        inside = (t >= lo) & (t <= lo + span)
        k = np.flatnonzero(inside)
        drop[k[np.arange(len(k)) % spec["keep"] != 0]] = True
    elif kind == "drop-wall":
        # the biggest wall plane (2 cm offset x 5 deg yaw bins over the wall points), and every frame whose dataset camera
        # looks at its middle (within 40 deg of the view axis, nearer than 7 m): that wall is then never filmed head-on
        from plypipe import scannetpp
        pts, cls = ref["points"], ref["classes"]
        wall = pts[cls == scannetpp.CLASSES.index("wall")]
        gi, gc, gf = ref["gtFrames"], ref["gtCentres"], ref["gtForwards"]
        if len(wall) < 100 or not len(gf):
            return {"kind": kind, "error": "no wall points or no camera directions"}
        best = None
        for ax in (0, 1):
            for v in np.unique(np.round(wall[:, ax] / 0.05)):
                m = np.abs(wall[:, ax] - v * 0.05) < 0.05
                if best is None or m.sum() > best[0]:
                    best = (int(m.sum()), ax, v * 0.05)
        _, ax, off = best
        on = wall[np.abs(wall[:, ax] - off) < 0.05]
        target = np.median(on, axis=0)
        k = np.clip(np.searchsorted(gi, t * fps), 0, len(gi) - 1)
        vec = target[None, :] - gc[k]
        dist = np.linalg.norm(vec, axis=1)
        cosang = (vec * gf[k]).sum(1) / (dist + 1e-9)
        drop = (cosang > np.cos(np.radians(40))) & (dist < 7.0)
        spec = {**spec, "axis": ax, "offset": round(float(off), 3), "wallPoints": int(len(on)), "target": np.round(target, 2).tolist()}
    names = [e["frame"] for e in index]
    for n, d in zip(names, drop):
        if d and (frames_dir / n).exists():
            (frames_dir / n).unlink()
    (job / "frames_index.json").write_text(json.dumps([e for e, d in zip(index, drop) if not d]))
    return {**spec, "dropped": int(drop.sum()), "kept": int((~drop).sum())}


def black_intervals(spec: dict, ref: dict, fps: float, video_s: float) -> tuple[list[tuple[float, float]], dict]:
    """Time ranges of the video to black out. black-wall: every moment the dataset camera sees at least 10 % of one
    wall (the wall with the most laser points; its points tested against a 70 x 55 deg view, nearer than 8 m, facing
    the camera). black-cut: `seconds` from the middle."""
    import numpy as np
    from plypipe import scannetpp
    if spec["kind"] == "black-cut":
        mid = video_s / 2
        return [(mid - spec["seconds"] / 2, mid + spec["seconds"] / 2)], {}
    pts, cls = ref["points"], ref["classes"]
    wall = pts[cls == scannetpp.CLASSES.index("wall")]
    gi, gc, gf = ref["gtFrames"], ref["gtCentres"], ref["gtForwards"]
    best = None
    for ax in (0, 1):
        for v in np.unique(np.round(wall[:, ax] / 0.05)):
            m = np.abs(wall[:, ax] - v * 0.05) < 0.05
            if best is None or m.sum() > best[0]:
                best = (int(m.sum()), ax, v * 0.05)
    _, ax, off = best
    on = wall[np.abs(wall[:, ax] - off) < 0.05]
    on = on[np.random.default_rng(0).choice(len(on), min(3000, len(on)), replace=False)]
    nrm = np.zeros(3)
    nrm[ax] = 1.0
    seen = np.zeros(len(gi), bool)
    for k in range(len(gi)):
        f = gf[k] / (np.linalg.norm(gf[k]) + 1e-9)
        R = scannetpp._look_rotation(f, 0, 0, 2)     # level camera along the view: right, down, forward
        v = (on - gc[k]) @ R
        z = v[:, 2]
        ok = (z > 0.2) & (z < 8.0) & (np.abs(v[:, 0]) < z * np.tan(np.radians(35))) & (np.abs(v[:, 1]) < z * np.tan(np.radians(27.5)))
        seen[k] = ok.mean() > 0.10
    t = np.asarray(gi, float) / fps
    ivs = []
    for k in np.flatnonzero(seen):
        a, b = t[k] - 0.2, t[k] + 0.2
        if ivs and a <= ivs[-1][1]:
            ivs[-1] = (ivs[-1][0], b)
        else:
            ivs.append((a, b))
    return ivs, {"axis": ax, "offset": round(float(off), 3), "wallPoints": int(best[0]), "framesSeeing": int(seen.sum()), "framesAll": int(len(gi))}


def black_out(src: Path, dst: Path, ivs: list[tuple[float, float]]) -> None:
    expr = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in ivs) or "0"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an", "-vf", f"drawbox=enable='{expr}':x=0:y=0:w=iw:h=ih:color=black:t=fill",
                    "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", str(dst)], check=True)


def _score(job: Path, scene: str, out: dict) -> dict:
    sys.path.insert(0, "/root/pipeline")
    from plypipe import scannetpp, wallfill, colmap_txt
    ref = scannetpp.load_reference(ROOT / scene / "reference")
    fps = ref["meta"]["fps"]
    res = {}
    try:
        res["plain"] = scannetpp.score_job(job, ref, fps)
    except Exception as e:  # noqa: BLE001
        res["plain"] = {"error": f"{type(e).__name__}: {e}"}
    ply = job / "scene_clean.ply" if (job / "scene_clean.ply").exists() else job / "scene.ply"
    if ply.exists():
        try:
            model = colmap_txt.read_model(job / "data" / "sparse" / "0")
            cams, _, _ = model.cameras()
            scene_json = json.loads((job / "scene.json").read_text()) if (job / "scene.json").exists() else {}
            floors = [float(L["floorY"]) for L in scene_json.get("levels") or []] or [0.0]
            t0 = time.time()
            rep = wallfill.fill_surfaces(ply, job / "scene_wallfill.ply", cams, floors, synth=True)
            res["fillReport"] = {**rep, "seconds": round(time.time() - t0, 1)}
            if rep["added"]:
                res["filled"] = scannetpp.score_job(job, ref, fps, ply=job / "scene_wallfill.ply")
                res["filledOnly"] = _added_scores(job / "scene_wallfill.ply", rep["addedFrom"], job, ref, fps)
            for tag, kw in (("ceilOnly", {"walls": False, "synth": True}), ("wallsOnly", {"walls": True, "ceiling": False, "synth": False})):
                dest = job / f"scene_{tag}.ply"
                r2 = wallfill.fill_surfaces(ply, dest, cams, floors, **kw)
                res[tag] = {"added": r2["added"], **(scannetpp.score_job(job, ref, fps, ply=dest) if r2["added"] else {})}
        except Exception as e:  # noqa: BLE001
            res["fillError"] = f"{type(e).__name__}: {e}"
        try:  # F4b: free-space carving (camera-path carving and ICP were parked on 6 Dec: they moved nothing)
            if not CARVE:
                raise RuntimeError("skipped")
            from plypipe import clean
            res["carved"] = {}
            for m in (0.15,):
                cp = job / f"scene_free_{int(m * 100)}.ply"
                rep = clean.carve_free_space(ply, cp, model, margin=m)
                res["carved"][f"free{m}"] = {**rep, **scannetpp.score_job(job, ref, fps, ply=cp, icp=False)}
        except Exception as e:  # noqa: BLE001
            res["carveError"] = f"{type(e).__name__}: {e}"
    return res


def _added_scores(ply: Path, start: int, job: Path, ref: dict, fps: float) -> dict:
    """How many of the splats the fill added lie on the laser surface (fill precision)."""
    import numpy as np
    from plypipe import scannetpp, mushroom, topview, geometry
    sim, _ = scannetpp.fit(job, ref, fps)
    s = topview.read_ply(ply)
    pts = np.stack([s.x[start:], s.y[start:], s.z[start:]], 1).astype(np.float64)
    if not len(pts):
        return {}
    pts = mushroom.twin_to_reference(sim, pts)
    d = geometry.nn_distance(pts, ref["points"].astype(np.float64))
    return {"added": int(len(pts)), "within5cm": round(float((d < 0.05).mean()), 4), "within10cm": round(float((d < 0.10).mean()), 4),
            "medianCm": round(float(np.median(d)) * 100, 1)}


def _save(job: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(job, tmp, symlinks=True, ignore=shutil.ignore_patterns("database.db", "sparse_all", "sparse_inc", "frames_raw",
                                                                           "*.spz", "snapshots", "restore", "ckpts"))
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    vol.commit()


@app.function(image=image, gpu=["L4", "L40S"], cpu=8, memory=32768, timeout=RUN_TIMEOUT_S, volumes={"/vol": vol}, secrets=[hf])
def run(scene: str, variant: str) -> dict:
    sys.path.insert(0, "/root/pipeline")
    from plypipe import scannetpp
    started = time.time()
    deadline = started + RUN_TIMEOUT_S - 240
    args, spec = VARIANTS[variant]
    src = ROOT / scene
    dst = src / "runs" / variant
    job, inp = WORK / "job", WORK / "in"
    shutil.rmtree(WORK, ignore_errors=True)
    inp.mkdir(parents=True)
    if variant.startswith("dslr"):
        for f in sorted((src / "raw" / "dslr" / "resized_images").iterdir()):
            shutil.copy(f, inp / f.name)
    else:
        shutil.copy(src / "raw" / "iphone" / "rgb.mkv", inp / "rgb.mkv")
    if (dst / "job").exists():
        shutil.copytree(dst / "job", job, symlinks=True)
    elif variant in REUSE and (src / "runs" / REUSE[variant] / "job" / ".done" / "occupancy.json").exists():
        shutil.copytree(src / "runs" / REUSE[variant] / "job", job, symlinks=True)
        args = [*args, "--force", "train"]
    log = WORK / "pipeline.log"
    out: dict = {"scene": scene, "variant": variant, "args": BASE_ARGS + args, "degrade": spec}
    cmd = [sys.executable, "-m", "plypipe", "run", str(inp), "--out", str(job), *BASE_ARGS, *args]
    error = None
    if spec and spec["kind"].startswith("black"):
        ref = scannetpp.load_reference(src / "reference")
        vid = inp / "rgb.mkv"
        ivs, info = black_intervals(spec, ref, ref["meta"]["fps"], float(ref["meta"].get("videoSeconds") or 0))
        black_out(src / "raw" / "iphone" / "rgb.mkv", WORK / "black.mkv", ivs)
        shutil.move(WORK / "black.mkv", vid)
        out["degraded"] = {**spec, **info, "blackSeconds": round(sum(b - a for a, b in ivs), 1), "intervals": len(ivs)}
        spec = None
    if spec and not (job / ".done" / "sfm.json").exists():
        error = _run(cmd + ["--until", "frames"], deadline, log)
        if not error and not (job / ".degraded.json").exists():
            ref = scannetpp.load_reference(src / "reference")
            d = degrade(job, spec, ref, ref["meta"]["fps"])
            (job / ".degraded.json").write_text(json.dumps(d))
        out["degraded"] = json.loads((job / ".degraded.json").read_text()) if (job / ".degraded.json").exists() else None
    if not error:
        error = _run(cmd, deadline, log)
    out["error"] = error
    out["minutes"] = round((time.time() - started) / 60, 1)
    rep = json.loads((job / "report.json").read_text()) if (job / "report.json").exists() else {}
    out["report"] = {k: rep.get(k) for k in ("frames", "sfm", "align", "train", "export", "quality", "timings", "stages") if k in rep}
    shutil.copy(log, job / "bench-pipeline.log") if log.exists() and job.exists() else None
    if job.exists():
        _save(job, dst / "job")
    if not error:
        out["scores"] = _score(dst / "job", scene, out)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "bench.json").write_text(json.dumps(out, indent=1, default=str))
    vol.commit()
    print("[bench]", json.dumps({k: out[k] for k in ("scene", "variant", "error", "minutes")}), flush=True)
    return out


@app.function(image=image, gpu=["L4", "L40S"], cpu=8, memory=32768, timeout=1800, volumes={"/vol": vol})
def calibrate(scene: str) -> dict:
    """Score the scorer: laser-made control twins (scannetpp.control_ply) with an identity fit."""
    import sys
    sys.path.insert(0, "/root/pipeline")
    from plypipe import scannetpp
    ref = scannetpp.load_reference(ROOT / scene / "reference")
    out = {}
    for mode in ("laser", "gap", "haze", "fog"):
        p = Path(f"/tmp/control_{mode}.ply")
        info = scannetpp.control_ply(ref, p, mode)
        seen = scannetpp.render_scores(p, scannetpp.identity_sim(), ref, views=20)
        out[mode] = {"info": {k: v for k, v in info.items() if k != "centres"},
                     "walk": seen["walk"].get("all"), "walkWall": seen["walk"].get("wall"), "up45": seen["up45"].get("all")}
    (ROOT / scene / "calibration.json").write_text(json.dumps(out, indent=1))
    vol.commit()
    return out


@app.function(image=image, gpu=["L4", "L40S"], cpu=8, memory=32768, timeout=1800, volumes={"/vol": vol})
def rescore(scene: str, variant: str) -> dict:
    """Score a saved run again (after a change to the scorer or the fill), on CPU."""
    dst = ROOT / scene / "runs" / variant
    out = json.loads((dst / "bench.json").read_text())
    out["scores"] = _score(dst / "job", scene, out)
    (dst / "bench.json").write_text(json.dumps(out, indent=1, default=str))
    vol.commit()
    return out


@app.function(image=cpu_image, timeout=300, volumes={"/vol": vol})
def collect() -> list[dict]:
    rows = []
    for b in sorted(ROOT.glob("*/runs/*/bench.json")):
        rows.append(json.loads(b.read_text()))
    return rows


@app.local_entrypoint()
def main(step: str = "prep", scenes: str = "", variant: str = "base"):
    names = [s.strip() for s in scenes.split(",") if s.strip()]
    if step == "collect":
        print(json.dumps(collect.remote(), indent=1, default=str))
        return
    if not names:
        raise SystemExit("--scenes <scene>[,...]")
    if step == "prep":
        for r in prep.map(names, return_exceptions=True):
            print(json.dumps(r, indent=1, default=str), flush=True)
    elif step == "run":
        for s in names:
            call = run.spawn(s, variant)
            print(f"[bench] run {s} {variant}: {call.object_id}; `modal app logs ply-scannetpp-bench` follows it", flush=True)
    elif step == "rescore":
        for s in names:
            print(json.dumps(rescore.remote(s, variant), indent=1, default=str)[:6000], flush=True)
    elif step == "calibrate":
        for r in calibrate.map(names, return_exceptions=True):
            print(json.dumps(r, indent=1, default=str), flush=True)
    else:
        raise SystemExit("--step prep|run|rescore|calibrate|collect")
