# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""No camera solve is thrown away: the features and matches survive a crash, and so does the mapping.

The sfm stage is the long CPU part of a run (the chapel: 15 min matching, 102 min mapping). Before this, a crash, a
stage timeout or a stop at frame 590 of 600 lost all of it: the next run deleted colmap/ and started from frame 0.

Two things are kept now:

  * the database (features + matches). `signature()` names the settings it was made with, written to
    colmap/signature.json before extraction starts. A rerun with the same signature keeps the database: COLMAP skips
    images that already have features and pairs that already have matches, so an interrupted extraction or matching
    carries on where it stopped. matching.json is written only when matching has finished.
  * the mapping. `solve_incremental()` is pycolmap.incremental_mapping with a snapshot: every PLY_SFM_SNAPSHOT_S
    seconds (default 60) the largest model so far is written to colmap/progress/<tag>/model (temp dir, then rename,
    so a kill mid-write leaves the previous one). The next run of the same solve starts from the snapshot and only
    registers the frames still missing. A stop signal (SIGTERM/SIGINT/SIGHUP: the worker stopping, a PC's window
    closing) saves a snapshot at the next registered frame and leaves with Paused.

The global and hierarchical mappers have no point to save part-way (one global positioning, one merge). Their matches
are kept, and the incremental fallback they hand over to is snapshotted like any other incremental solve.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import threading
import time
from pathlib import Path

PROGRESS = "progress"
SIGNATURE = "signature.json"


# ---- the database -------------------------------------------------------------------------------------------------

def signature(ctx, requested: str, cam_params: str | None, masks: bool) -> dict:
    """Settings that decide what is in the database. The frames stage's report stands in for the frames themselves
    (a re-run of frames rewrites it, and its frames reuse the same names with different pixels)."""
    try:
        frames_rep = (ctx.out / ".done" / "frames.json").read_bytes()
    except OSError:
        frames_rep = b""
    return {"features": requested, "matcher": ctx.opt("matcher", "auto"), "exhaustiveMax": ctx.opt("exhaustive_max", 250),
            "loopDetection": not ctx.opt("no_loop_detection"), "loopPeriod": ctx.opt("loop_period", 10),
            "loopImages": ctx.opt("loop_images", 50), "cameraModel": ctx.opt("camera_model", "SIMPLE_RADIAL"),
            "cameraPrior": cam_params, "masks": masks, "frames": hashlib.sha256(frames_rep).hexdigest()[:16],
            "pairing": 2}  # 2: large photo folders paired in shooting order first (sfm.photo_walk_share), not by look-alikes


def kept_database(cdir: Path, sig: dict) -> str | None:
    """'matched' when colmap/ holds a finished database made with these settings, 'partial' when extraction or
    matching stopped part-way, None when it must be rebuilt."""
    db = cdir / "database.db"
    try:
        old = json.loads((cdir / SIGNATURE).read_text())
    except (OSError, ValueError):
        return None
    if old != sig or not db.is_file() or db.stat().st_size == 0:
        return None
    return "matched" if (cdir / "matching.json").is_file() else "partial"


def write_signature(cdir: Path, sig: dict) -> None:
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / SIGNATURE).write_text(json.dumps(sig, indent=1))


# ---- the mapping --------------------------------------------------------------------------------------------------

class _Stop:
    """A stop signal seen while mapping. Only the main thread can take signals, and the mapper calls back on it."""

    def __init__(self):
        self.signal: str | None = None
        self.old: dict = {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGTERM", "SIGINT", "SIGHUP"):
                if hasattr(signal, name):
                    sig = getattr(signal, name)
                    self.old[sig] = signal.signal(sig, self._on)
        return self

    def _on(self, signum, _frame):
        if self.signal is not None:  # a second signal: leave now (the last snapshot is on disk)
            os._exit(75)
        self.signal = signal.Signals(signum).name

    def __exit__(self, *exc):
        for sig, h in self.old.items():
            signal.signal(sig, h)
        return False


def snapshot_state(snap: Path) -> dict | None:
    try:
        st = json.loads((snap / "state.json").read_text())
    except (OSError, ValueError):
        return None
    return st if (snap / "model").is_dir() else None


def _largest(mgr):
    best = None
    for i in range(mgr.size()):
        r = mgr.get(i)
        if best is None or r.num_reg_images() > best.num_reg_images():
            best = r
    return best


def _write_snapshot(snap: Path, rec, tag: str, complete: bool, n_images: int | None) -> None:
    tmp = snap / "model.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    rec.write(str(tmp))
    old = snap / "model.old"
    shutil.rmtree(old, ignore_errors=True)
    if (snap / "model").exists():
        (snap / "model").rename(old)
    tmp.rename(snap / "model")
    shutil.rmtree(old, ignore_errors=True)
    state = {"tag": tag, "registered": rec.num_reg_images(), "images": n_images, "complete": complete, "time": time.time()}
    (snap / "state.json.tmp").write_text(json.dumps(state))
    (snap / "state.json.tmp").replace(snap / "state.json")


def solve_incremental(pycolmap, db: Path, images: Path, out_dir: Path, opts, *, cdir: Path, tag: str,
                      input_path: Path | str | None = None, log=None, n_images: int | None = None,
                      every_s: float | None = None) -> dict:
    """pycolmap.incremental_mapping(db, images, out_dir, opts, input_path) that survives being stopped.

    An unfinished snapshot of the same `tag` wins over `input_path` (it began there and got further). Returns the
    models as {index: Reconstruction}, also written under out_dir/<index> like incremental_mapping does."""
    from plypipe.util import Paused
    if not hasattr(pycolmap, "IncrementalPipeline"):  # a pycolmap without the pipeline class: no snapshots, as before
        extra = {"input_path": str(input_path)} if input_path else {}
        return pycolmap.incremental_mapping(db, images, out_dir, opts, **extra)
    every_s = float(os.environ.get("PLY_SFM_SNAPSHOT_S", 60) if every_s is None else every_s)
    snap = cdir / PROGRESS / tag
    snap.mkdir(parents=True, exist_ok=True)
    say = log or (lambda *a, **k: None)
    mgr = pycolmap.ReconstructionManager()
    st = snapshot_state(snap)
    resumed = 0
    if st and st.get("complete") and not os.environ.get("PLY_SFM_FRESH"):
        # finished in an earlier run that then stopped further on (a refill round, undistortion): same matches, same
        # settings, same answer, so it is not solved again
        say(f"this camera solve finished in an earlier run ({st.get('registered')} frames): kept", registered=st.get("registered"))
        rec = pycolmap.Reconstruction(str(snap / "model"))
        (Path(out_dir) / "0").mkdir(parents=True, exist_ok=True)
        rec.write(str(Path(out_dir) / "0"))
        return {0: rec}
    if st and not st.get("complete"):
        mgr.read(str(snap / "model"))
        resumed = int(st.get("registered") or 0)
        say(f"carrying on the camera solve from its last save: {resumed}"
            + (f" of {n_images}" if n_images else "") + " frames were already solved", resumed=resumed)
    elif input_path:
        mgr.read(str(input_path))
    opts.image_path = str(images)
    database = pycolmap.Database.open(str(db))
    try:
        pipe = pycolmap.IncrementalPipeline(opts, database, mgr)
        last = {"t": time.time(), "n": resumed}

        with _Stop() as stop:
            def on_frame():
                now = time.time()
                if stop.signal is None and now - last["t"] < every_s:
                    return
                rec = _largest(mgr)
                if rec is not None and (rec.num_reg_images() != last["n"] or stop.signal):
                    _write_snapshot(snap, rec, tag, False, n_images)
                    last["n"] = rec.num_reg_images()
                last["t"] = now
                if stop.signal:
                    raise Paused(f"{stop.signal}: camera solve saved at {last['n']} frames")

            pipe.add_callback(pycolmap.IncrementalPipelineCallback.NEXT_IMAGE_REG_CALLBACK, on_frame)
            pipe.run()
            if stop.signal:  # the signal came after the last registration: save the finished model all the same
                rec = _largest(mgr)
                if rec is not None:
                    _write_snapshot(snap, rec, tag, False, n_images)
                raise Paused(f"{stop.signal}: camera solve saved")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        models = {}
        for i in range(mgr.size()):
            (out_dir / str(i)).mkdir(parents=True, exist_ok=True)
            mgr.get(i).write(str(out_dir / str(i)))
            models[i] = pycolmap.Reconstruction(str(out_dir / str(i)))  # owned here, not by the manager
        rec = _largest(mgr)
        # a run cut off by its own time limit is not finished: the next run carries on from here
        if rec is not None:
            _write_snapshot(snap, rec, tag, not pipe.check_reached_max_runtime(), n_images)
        return models
    finally:
        database.close()


def kept_model(pycolmap, cdir: Path, tag: str):
    """A one-shot solve (global, hierarchical) finished in an earlier run, or None."""
    st = snapshot_state(cdir / PROGRESS / tag)
    if not st or not st.get("complete") or os.environ.get("PLY_SFM_FRESH"):
        return None
    return pycolmap.Reconstruction(str(cdir / PROGRESS / tag / "model"))


def keep_model(cdir: Path, tag: str, rec, n_images: int | None = None) -> None:
    """Save a one-shot solve's model so a crash after it (the incremental fallback, undistortion) does not redo it."""
    if rec is not None and hasattr(rec, "write"):
        snap = cdir / PROGRESS / tag
        snap.mkdir(parents=True, exist_ok=True)
        _write_snapshot(snap, rec, tag, True, n_images)


def clear(cdir: Path, tag: str | None = None) -> None:
    """Forget saved solves (all of them, or one tag): a solve with new matches cannot carry on an old one."""
    shutil.rmtree(cdir / PROGRESS / tag if tag else cdir / PROGRESS, ignore_errors=True)
