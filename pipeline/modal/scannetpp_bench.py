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
    # what makes Echo-3 look real (study of 6 Dec): opaque flat splats x SH0, every arm trained on x-base's solve with
    # the same exposure model (SH0 cannot absorb exposure drift), scored on the DSLR photos off the video's path
    # the whole chain on the first 40 s of the video, every new option on: catches errors before the long runs
    "x-smoke": (["--preset", "quick", "--iterations", "3000", "--exposure-affine", "--surfel", "--sh-degree", "0"],
                {"kind": "trim", "seconds": 40}),
    "x-base": (["--preset", "high", "--exposure-affine"], None),
    "x-base2": (["--preset", "high", "--exposure-affine"], None),             # the same again: training noise alone
    "x-surf": (["--preset", "high", "--exposure-affine", "--surfel"], None),
    "x-sh0": (["--preset", "high", "--exposure-affine", "--sh-degree", "0"], None),
    "x-surf-sh0": (["--preset", "high", "--exposure-affine", "--surfel", "--sh-degree", "0"], None),
    "x-d1v": (["--preset", "high", "--exposure-affine"], {"kind": "black-wall"}),  # the generative-fill test (genfill_bench.py)
    # the max-quality run: full 1920 px frames (the video's own size), surfels (no loss in the A/B), SH3,
    # cap 2.6M (~12k/m² of this room's 209 m², 1.5x the high preset's) and 70k steps, all explicit
    # the original pipeline's own defaults (no appearance model, so growth rounds run and the colours are the photos')
    "x-og": (["--preset", "high"], None),
    # the sharp DSLR photos (undistorted, the dataset's train split, every 2nd) through the original defaults: what the
    # pipeline makes from good input; scored on the 16 held-out test photos
    "dslr-x": (["--preset", "high", "--long-side", "1752"], None),
    "dslr-x2": (["--preset", "high", "--long-side", "1752"], None),  # dslr-x again with the photo-walk solve fix (fresh job)
    "dslr-x3": (["--preset", "high", "--long-side", "1752"], None),  # dslr-x2 again on another Modal account
    # dslr-x3's solve was wrong (look-alike pairs glued stretches on metres off). The walk is solved
    # again in shooting order on the laptop (CPU, checked against the dataset's poses) and uploaded as
    # runs/dslr-x4-solve/job; these two only train it: a 7k-step smoke run first, then the full run
    "dslr-x4-smoke": (["--preset", "high", "--long-side", "1752", "--iterations", "7000", "--no-growth"], None),
    "dslr-x4": (["--preset", "high", "--long-side", "1752"], None),
    "dslr-x4-30k": (["--preset", "high", "--long-side", "1752", "--iterations", "30000", "--no-growth"], None),
    "x-max": (["--preset", "high", "--exposure-affine", "--surfel", "--long-side", "1920", "--cap-max", "2600000",
               "--iterations", "70000"], None),
}
# variants that start from another variant's solve and only train + export again
CARVE = False   # free-space carving scores (parked 6 Dec: 2-3 points of fog)
REUSE = {"f2-seed": "base", "d1-wall-seed": "d1-wall", "f5-depth": "base", "f6-opreg": "base",
         **{v: "x-base" for v in ("x-base2", "x-surf", "x-sh0", "x-surf-sh0", "x-og")},
         **{v: "dslr-x4-solve" for v in ("dslr-x4-smoke", "dslr-x4", "dslr-x4-30k")}}
POSE_GATE_M, POSE_GATE_DEG = 0.10, 2.0  # a DSLR solve trains only within these p95 errors against the dataset's poses
POSE_GATE_MAX_M = 1.0  # ... and with no view further off: a few views metres off can pass the p95 test
NO_FILL_SCORES = ("x-", "dslr-x4")  # variant prefixes scored without the wall/ceiling fill variants (they test training, not fill)


class LossGuard:
    """Stops training that has turned away from the fit, before it spends the rest of its GPU time: a run on a
    wrong solve reaches its best loss early, then climbs and spends the rest of its steps on haze.
    The median of the last 8 reported losses staying above RATIO x its best for PERSIST reports in a row (after ARM_STEP,
    and above FLOOR) stops it, and so does a NaN or infinite loss. Replayed on logged runs: healthy
    ones peak near 2.2x and are never stopped; the diverged one is stopped early."""
    WINDOW, FROM_STEP, ARM_STEP, RATIO, FLOOR, PERSIST = 8, 1000, 4000, 3.0, 0.15, 5

    def __init__(self):
        self.losses: list[float] = []
        self.best: float | None = None
        self.run = 0

    def feed(self, line: str) -> str | None:
        if '"loss"' not in line:
            return None
        try:
            t = json.loads(line).get("train") or {}
        except (ValueError, AttributeError):
            return None
        if "loss" not in t or t.get("round") not in (None, 0):
            return None
        import math
        step, loss = int(t.get("step") or 0), t["loss"]
        if not isinstance(loss, (int, float)) or not math.isfinite(loss):
            return f"loss is {loss} at step {step}"
        self.losses.append(float(loss))
        if len(self.losses) < self.WINDOW:
            return None
        med = sorted(self.losses[-self.WINDOW:])[self.WINDOW // 2]
        if step >= self.FROM_STEP:
            self.best = med if self.best is None else min(self.best, med)
        if step >= self.ARM_STEP and self.best:
            self.run = self.run + 1 if (med > self.RATIO * self.best and med > self.FLOOR) else 0
            if self.run >= self.PERSIST:
                return f"loss median {med:.3f} at step {step}, {med / self.best:.1f}x its best {self.best:.3f}"
        return None


def _run(cmd: list[str], deadline: float, log: Path) -> str | None:
    print("$", " ".join(cmd), flush=True)
    import threading
    with log.open("a") as f:
        proc = subprocess.Popen(cmd, env={**os.environ, **ENV}, start_new_session=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")

        guard, diverged = LossGuard(), []

        def pump():  # the log file plus the app logs, so a dead container still shows how far it got (COLMAP's own lines thinned)
            n = 0
            for line in proc.stdout:
                f.write(line)
                f.flush()
                why = None if diverged else guard.feed(line)
                if why:
                    diverged.append(why)
                    print(f"[bench] training diverged ({why}): stopped", flush=True)
                    os.killpg(proc.pid, signal.SIGKILL)
                noisy = line[:1] in "IWE" and line[1:5].isdigit()
                n += noisy
                if not noisy or n % 200 == 0 or "num_reg_frames" in line:
                    print(line, end="", flush=True)

        t = threading.Thread(target=pump, daemon=True)
        t.start()
        try:
            code = proc.wait(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            t.join(10)
            return "stop-loss: still running at the deadline"
        t.join(10)
    if diverged:
        return f"training diverged: {diverged[0]}"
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


def _offpath(job: Path, scene: str, dst: Path) -> dict:
    """The twin against the dataset's DSLR test photos (taken apart from the video), plus its splat statistics."""
    sys.path.insert(0, "/root/pipeline")
    from plypipe import scannetpp, clean
    import numpy as np
    ref = scannetpp.load_reference(ROOT / scene / "reference")
    ply = job / "scene_clean.ply" if (job / "scene_clean.ply").exists() else job / "scene.ply"
    out: dict = {"ply": ply.name}
    try:
        _, c = clean.read_ply(ply)
        sc = np.sort(np.exp(np.stack([c[f"scale_{i}"] for i in range(3)], 1)), 1)
        o = 1 / (1 + np.exp(-c["opacity"]))
        out["splats"] = {"n": int(len(o)), "flat": round(float((sc[:, 0] < 0.1 * np.maximum(sc[:, 1], 1e-12)).mean()), 4),
                         "opacityMedian": round(float(np.median(o)), 4), "opaque": round(float((o > 0.9).mean()), 4),
                         "faint": round(float((o < 0.2).mean()), 4), "largestAxisMedian": round(float(np.median(sc[:, 2])), 5)}
        sim, _ = scannetpp.fit(job, ref, ref["meta"]["fps"])
        for split in ("test", "train"):  # train: the DSLR photos the dataset trains on, also never seen by a video twin
            views = scannetpp.dslr_test_views(ROOT / scene / "raw", split)
            if split == "train":
                if (job / "dslr_names.json").exists():  # a DSLR twin: only the train photos it skipped are unseen
                    seen = set(json.loads((job / "dslr_names.json").read_text()))
                    views = [v for v in views if Path(v["name"]).stem not in seen]
                views = views[:: max(1, len(views) // 40)]
            out[split] = scannetpp.offpath_scores(ply, sim, views, dst / "offpath" / split)
    except Exception as e:  # noqa: BLE001
        import traceback
        out["error"] = f"{type(e).__name__}: {e}"
        out["trace"] = traceback.format_exc()[-1500:]
    return out


def _score(job: Path, scene: str, out: dict, fills: bool = True) -> dict:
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
    if ply.exists() and fills:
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
    limit_s = int(os.environ.get("BENCH_TIMEOUT_S") or RUN_TIMEOUT_S)  # set with the container timeout by main --minutes
    deadline = started + limit_s - 480  # room to save the job and score it
    args, spec = VARIANTS[variant]
    src = ROOT / scene
    dst = src / "runs" / variant
    job, inp = WORK / "job", WORK / "in"
    shutil.rmtree(WORK, ignore_errors=True)
    inp.mkdir(parents=True)
    dslr_names = None
    if variant.startswith("dslr-x"):  # train split only, so the test photos stay unseen
        lists = json.loads((src / "raw" / "dslr" / "train_test_lists.json").read_text())
        keep = sorted(lists["train"])[::2]
        for n in keep:
            shutil.copy(src / "raw" / "dslr" / "resized_undistorted_images" / n, inp / n)
        dslr_names = [Path(n).stem for n in keep]  # plypipe numbers the photos in this order
    elif variant.startswith("dslr"):
        for f in sorted((src / "raw" / "dslr" / "resized_images").iterdir()):
            shutil.copy(f, inp / f.name)
    else:
        shutil.copy(src / "raw" / "iphone" / "rgb.mkv", inp / "rgb.mkv")
    if (dst / "job").exists():
        shutil.copytree(dst / "job", job, symlinks=True)
    elif variant in REUSE and (src / "runs" / REUSE[variant] / "job" / ".done" / "occupancy.json").exists():
        # frames/ is the solve's input (minutes to copy off the volume); train counts the views from data/images without it
        shutil.copytree(src / "runs" / REUSE[variant] / "job", job, symlinks=True, ignore=shutil.ignore_patterns("frames"))
        args = [*args, "--force", "train"]
    elif variant in REUSE:
        raise RuntimeError(f"{variant} trains runs/{REUSE[variant]}/job, which is missing or has no finished occupancy stage")
    link, target = job / "data" / "images", job / "dense" / "images"
    if target.is_dir() and not link.exists():  # align made it a symlink; a job uploaded with `modal volume put` loses it
        if link.is_symlink():
            link.unlink()
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(target, link.parent), link)
    log = WORK / "pipeline.log"
    gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    out: dict = {"scene": scene, "variant": variant, "args": BASE_ARGS + args, "degrade": spec, "gpu": gpu_name, "limitMinutes": round(limit_s / 60)}
    cmd = [sys.executable, "-m", "plypipe", "run", str(inp), "--out", str(job), *BASE_ARGS, *args]
    error = None
    if spec and spec["kind"] == "trim":  # the first N seconds only (a smoke run)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src / "raw" / "iphone" / "rgb.mkv"), "-t", str(spec["seconds"]),
                        "-c", "copy", str(WORK / "trim.mkv")], check=True)
        shutil.move(WORK / "trim.mkv", inp / "rgb.mkv")
        out["degraded"] = dict(spec)
        spec = None
    if spec and spec["kind"].startswith("black"):
        ref = scannetpp.load_reference(src / "reference")
        vid = inp / "rgb.mkv"
        ivs, info = black_intervals(spec, ref, ref["meta"]["fps"], float(ref["meta"].get("videoSeconds") or 0))
        black_out(src / "raw" / "iphone" / "rgb.mkv", WORK / "black.mkv", ivs)
        shutil.move(WORK / "black.mkv", vid)
        out["degraded"] = {**spec, **info, "blackSeconds": round(sum(b - a for a, b in ivs), 1), "intervals": len(ivs),
                           "ivs": [[round(a, 3), round(b, 3)] for a, b in ivs]}
        spec = None
    if spec and not (job / ".done" / "sfm.json").exists():
        error = _run(cmd + ["--until", "frames"], deadline, log)
        if not error and not (job / ".degraded.json").exists():
            ref = scannetpp.load_reference(src / "reference")
            d = degrade(job, spec, ref, ref["meta"]["fps"])
            (job / ".degraded.json").write_text(json.dumps(d))
        out["degraded"] = json.loads((job / ".degraded.json").read_text()) if (job / ".degraded.json").exists() else None
    if not error and variant.startswith("dslr-x") and not (job / ".done" / "sfm.json").exists():
        error = _run(cmd + ["--until", "sfm"], deadline, log)  # the long DSLR solve, saved before training so a stop-loss keeps it
        if not error and (job / ".done" / "sfm.json").exists():
            _save(job, dst / "job")
            print("[bench] camera solve saved", flush=True)
    if not error and dslr_names and (job / ".done" / "sfm.json").exists():
        # no GPU minute on a wrong solve: a solve can read sub-pixel and still sit metres off
        try:
            pc = scannetpp.dslr_pose_check(job / "colmap" / "sparse" / "0", src / "raw", dslr_names)
        except Exception as e:  # noqa: BLE001
            pc = {"error": f"{type(e).__name__}: {e}"}
        out["poseCheck"] = pc
        print("[bench] pose check", json.dumps({k: v for k, v in pc.items() if k != "worst"}), flush=True)
        if ("error" in pc or pc["positionM"]["p95"] > POSE_GATE_M or pc["rotationDeg"]["p95"] > POSE_GATE_DEG
                or pc["positionM"]["max"] > POSE_GATE_MAX_M):
            error = (f"camera solve does not match the dataset's poses ({pc.get('error') or 'p95 %.3f m, %.2f deg, worst %.2f m' % (pc['positionM']['p95'], pc['rotationDeg']['p95'], pc['positionM']['max'])}): "
                     "not trained")
    if not error:
        error = _run(cmd, deadline, log)
    out["error"] = error
    out["minutes"] = round((time.time() - started) / 60, 1)
    rep = json.loads((job / "report.json").read_text()) if (job / "report.json").exists() else {}
    out["report"] = {k: rep.get(k) for k in ("frames", "sfm", "align", "train", "export", "quality", "timings", "stages") if k in rep}
    shutil.copy(log, job / "bench-pipeline.log") if log.exists() and job.exists() else None
    if job.exists() and error and error.startswith("training diverged"):  # nothing worth minutes of copying: the logs only
        (dst / "diverged").mkdir(parents=True, exist_ok=True)
        for f in ("bench-pipeline.log", "report.json", "log.jsonl"):
            if (job / f).exists():
                shutil.copy(job / f, dst / "diverged" / f)
        vol.commit()
    elif job.exists():
        if dslr_names:
            (job / "dslr_names.json").write_text(json.dumps(dslr_names))
        _save(job, dst / "job")
    # a smoke run is read from its training eval only, but the DSLR one is scored too (no fills): the scorer has never
    # seen a correctly solved DSLR twin (a collapsed solve scores near nothing), and a bug there costs cents now
    if not error and (not variant.endswith("-smoke") or variant.startswith("dslr-")):
        out["scores"] = _score(dst / "job", scene, out,
                               fills=not variant.startswith(NO_FILL_SCORES) and not variant.endswith("-smoke"))
        out["offpath"] = _offpath(dst / "job", scene, dst)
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


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=1800, volumes={"/vol": vol})
def rescore(scene: str, variant: str) -> dict:
    """Score a saved run again (after a change to the scorer or the fill): the dataset scores and the DSLR photos."""
    dst = ROOT / scene / "runs" / variant
    out = json.loads((dst / "bench.json").read_text())
    out["scores"] = _score(dst / "job", scene, out, fills=not variant.startswith(NO_FILL_SCORES))
    out["offpath"] = _offpath(dst / "job", scene, dst)
    out["rescored"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (dst / "bench.json").write_text(json.dumps(out, indent=1, default=str))
    vol.commit()
    return out


@app.function(image=image, gpu=["L4", "L40S"], cpu=8, memory=32768, timeout=1800, volumes={"/vol": vol})
def offpath(scene: str, variant: str) -> dict:
    """Score a saved run on the DSLR photos again (after a change to the off-path scorer)."""
    dst = ROOT / scene / "runs" / variant
    out = json.loads((dst / "bench.json").read_text())
    out["offpath"] = _offpath(dst / "job", scene, dst)
    (dst / "bench.json").write_text(json.dumps(out, indent=1, default=str))
    vol.commit()
    return {k: ({kk: vv for kk, vv in v.items() if kk != "perView"} if isinstance(v, dict) else v) for k, v in out["offpath"].items()}


@app.function(image=cpu_image, timeout=300, volumes={"/vol": vol})
def collect() -> list[dict]:
    rows = []
    for b in sorted(ROOT.glob("*/runs/*/bench.json")):
        rows.append(json.loads(b.read_text()))
    return rows


@app.local_entrypoint()
def main(step: str = "prep", scenes: str = "", variant: str = "base", gpu: str = "", minutes: int = 0):
    """--gpu pins one GPU type (every arm of a comparison must train on the same card: the planner's splat cap reads the
    device). --minutes sets the run's container timeout (default RUN_TIMEOUT_S)."""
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
            for v in variant.split(","):  # several arms at once: each its own container
                opts = {**({"gpu": gpu} if gpu else {}),
                        **({"timeout": minutes * 60, "env": {"BENCH_TIMEOUT_S": str(minutes * 60)}} if minutes else {})}
                call = (run.with_options(**opts) if opts else run).spawn(s, v)
                print(f"[bench] run {s} {v}: {call.object_id}; `modal app logs ply-scannetpp-bench` follows it", flush=True)
    elif step == "offpath":
        for s in names:
            for v in variant.split(","):
                print(json.dumps(offpath.remote(s, v), indent=1, default=str)[:4000], flush=True)
    elif step == "rescore":
        calls = [(s, v, rescore.spawn(s, v)) for s in names for v in variant.split(",")]
        for s, v, c in calls:
            r = c.get()
            print(json.dumps({"variant": v, "plain": {k: r["scores"].get("plain", {}).get(k) for k in ("poses", "surface")},
                              "offpath": {k: ({kk: vv for kk, vv in x.items() if kk != "perView"} if isinstance(x, dict) else x)
                                          for k, x in r["offpath"].items()}}, indent=1, default=str)[:5000], flush=True)
    elif step == "debug":
        print(json.dumps(debug_render.remote(names[0], variant), indent=1))
    elif step == "calibrate":
        for r in calibrate.map(names, return_exceptions=True):
            print(json.dumps(r, indent=1, default=str), flush=True)
    else:
        raise SystemExit("--step prep|run|rescore|offpath|calibrate|collect")


@app.function(image=image, gpu="L4", cpu=4, memory=32768, timeout=900, volumes={"/vol": vol})
def debug_render(scene: str, variant: str) -> dict:
    """One DSLR test view and one dataset video frame rendered through the off-path code, plus the same DSLR view
    cropped to a 60-degree window, saved under runs/<variant>/debug/."""
    sys.path.insert(0, "/root/pipeline")
    import cv2
    import numpy as np
    import torch
    from gsplat import rasterization
    from plypipe import scannetpp, colmap_txt, geometry
    src = ROOT / scene
    job = src / "runs" / variant / "job"
    out = src / "runs" / variant / "debug"
    out.mkdir(parents=True, exist_ok=True)
    ref = scannetpp.load_reference(src / "reference")
    sim, _ = scannetpp.fit(job, ref, ref["meta"]["fps"])
    res = {}
    # the laser itself as small opaque Gaussians, mapped into the twin frame, through the same view and rasterizer
    v = scannetpp.dslr_test_views(src / "raw", "test")[5]
    photo = cv2.imread(str(v["image"]))
    h, w = photo.shape[:2]
    view = scannetpp.laser_view_to_twin(sim, v["Rwc"], v["centre"])
    Lt = geometry.apply(sim.inverse(), ref["points"].astype(np.float64))
    pal = np.array([[0.9, 0.25, 0.25], [0.25, 0.8, 0.25], [0.25, 0.25, 0.9], [0.95, 0.85, 0.0], [0.8, 0.8, 0.8]])
    tt = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cuda")  # noqa: E731
    n = len(Lt)
    with torch.no_grad():
        img, _, _ = rasterization(tt(Lt), tt(np.tile([1.0, 0, 0, 0], (n, 1))), tt(np.full((n, 3), 0.012)), tt(np.ones(n)),
                                  tt(pal[ref["classes"]]), tt(view)[None], tt(v["K"])[None], w, h, rasterize_mode="antialiased")
    r = (img[0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    cv2.imwrite(str(out / "laser_dslr_full.jpg"), np.concatenate([(0.5 * r + 0.5 * photo).astype(np.uint8), photo], 1)[::2, ::2])
    for name in ("scene_clean.ply",):
        s = scannetpp.read_splats_sh(job / name)
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cuda")  # noqa: E731
        args = [t(s["means"]), t(s["quats"]), t(s["scales"]), t(s["opacities"]), t(s["sh"])]
        v = scannetpp.dslr_test_views(src / "raw", "test")[5]
        photo = cv2.imread(str(v["image"]))
        h, w = photo.shape[:2]
        view = scannetpp.laser_view_to_twin(sim, v["Rwc"], v["centre"])
        for tag, K, W, H in (("full", np.array(v["K"], float), w, h),
                             ("crop", np.array([[v["K"][0][0], 0, 400], [0, v["K"][1][1], 300], [0, 0, 1]], float), 800, 600),
                             ("narrow", np.array([[v["K"][0][0] * 2.2, 0, 400], [0, v["K"][1][1] * 2.2, 300], [0, 0, 1]], float), 800, 600)):
            with torch.no_grad():
                img, _, _ = rasterization(*args, t(view)[None], t(K)[None], W, H, sh_degree=s["degree"], rasterize_mode="antialiased")
            r = (img[0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
            cy0, cx0 = int(v["K"][1][2]), int(v["K"][0][2])
            ph = photo if tag == "full" else photo[cy0 - 300:cy0 + 300, cx0 - 400:cx0 + 400]
            if tag == "narrow":  # the same 2.2x zoom of the photo: its centre 364x273 crop scaled up
                ph = cv2.resize(photo[cy0 - 136:cy0 + 137, cx0 - 182:cx0 + 182], (800, 600))
            cv2.imwrite(str(out / f"{name[:-4]}_dslr_{tag}.jpg"), np.concatenate([r, ph], 1)[::2, ::2])
        # a video frame the twin was trained near
        gm = colmap_txt.read_model(src / "raw" / "iphone" / "colmap")
        im = sorted(gm.images, key=lambda i: i.name)[len(gm.images) // 2]
        cams = {int(ln.split()[0]): ln.split() for ln in gm.cameras_lines if ln and not ln.startswith("#")}
        c = cams[im.camera_id]
        W0, H0, fx, fy, cx, cy = int(c[2]), int(c[3]), *map(float, c[4:8])
        R = geometry.quat_to_mat(im.qvec)
        vw = scannetpp.laser_view_to_twin(sim, R.T, -R.T @ np.asarray(im.tvec, float))
        sc = 640 / W0
        K = np.array([[fx * sc, 0, cx * sc], [0, fy * sc, cy * sc], [0, 0, 1]])
        with torch.no_grad():
            img, _, _ = rasterization(*args, t(vw)[None], t(K)[None], 640, int(H0 * sc), sh_degree=s["degree"], rasterize_mode="antialiased")
        r = (img[0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
        idx = int("".join(ch for ch in Path(im.name).stem if ch.isdigit()))
        fr = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src / "raw" / "iphone" / "rgb.mkv"), "-vf", f"select='eq(n\\,{idx})',scale=640:-2",
                             "-vframes", "1", "-f", "image2", "-c:v", "png", "-"], capture_output=True).stdout
        ph = cv2.imdecode(np.frombuffer(fr, np.uint8), cv2.IMREAD_COLOR)
        if ph is not None and ph.shape[0] == r.shape[0]:
            r = np.concatenate([r, ph], 1)
        cv2.imwrite(str(out / f"{name[:-4]}_video_{idx}.jpg"), r)
        res[name] = {"splats": int(len(s["means"])), "meansMin": s["means"].min(0).round(2).tolist(), "meansMax": s["means"].max(0).round(2).tolist(),
                     "degree": s["degree"], "camera": c[1]}
        del args
        torch.cuda.empty_cache()
    vol.commit()
    return res
