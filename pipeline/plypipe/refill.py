# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Refill: go back to the video where the camera solve lost frames, cut more of it, and solve those frames into the
model that already exists.

A run of frames the solve could not register is usually a fast turn or a blur: at the kept rate (2-3 frames a
second) two neighbours share too little of the room. The same seconds of video hold 10x more frames. So after the
first solve, for every run of unregistered frames inside a clip:

  1. the window between the registered frame before it and the registered frame after it is cut again from the clip,
     at 2x the kept rate in round 1, 4x in round 2, 8x in round 3 (never above the clip's own rate), through the
     frames stage's own filters (size, rotation, tone mapping), sharpest frame per small window;
  2. the new frames get people masks and features, and are matched with their neighbours by name (an explicit pair
     list: re-running sequential matching would query loop closure for the whole capture again);
  3. the incremental mapper starts from the model already solved and registers what it can: new frames and the old
     ones that failed. Nothing solved before is redone, and the solve is saved as it goes (plypipe.sfm_resume).

New frames are named after the original frame they follow plus milliseconds, 000123_000250.jpg, so name order is still
time order ('.' sorts before '_'). Those that still do not register are deleted again; those that do are added to
frames_index.json with their clip and second. A clip that never joined the model is left alone: more frames of it
cannot join it either, that needs overlap at capture time (SOP).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROUND_MULT = (2, 4, 8)  # rate multiplier per round, on the kept rate
OVERSAMPLE = 3  # candidates per kept refill frame: the sharpest of each three
NEIGHBOURS = 12  # each new frame is matched with this many frames either side of it (same clip)


def is_refill(name: str) -> bool:
    return "_" in Path(name).stem


def refill_name(prev: str, dt: float) -> str:
    """Name for a frame `dt` seconds after the original frame `prev` (same clip)."""
    return f"{Path(prev).stem}_{max(0, min(999999, int(round(dt * 1000)))):06d}.jpg"


def gaps(names: list[str], registered: set[str], index: dict[str, dict]) -> list[dict]:
    """Runs of unregistered frames inside a clip that has registered frames: [{clip, t0, t1, missing, before, after}].

    t0/t1 bound the window to cut again: the registered frame before the run and the one after it (or the run's own
    first/last frame at a clip edge). A clip with no registered frame at all is skipped."""
    by_clip: dict[str, list[str]] = {}
    for n in sorted(names):
        e = index.get(n)
        if e is None or e.get("t") is None:
            continue
        by_clip.setdefault(e["clip"], []).append(n)
    out = []
    for clip, frames in by_clip.items():
        if not any(f in registered for f in frames):
            continue
        i = 0
        while i < len(frames):
            if frames[i] in registered:
                i += 1
                continue
            j = i
            while j < len(frames) and frames[j] not in registered:
                j += 1
            before = frames[i - 1] if i > 0 else None
            after = frames[j] if j < len(frames) else None
            out.append({"clip": clip, "missing": frames[i:j], "before": before, "after": after,
                        "t0": float(index[before or frames[i]]["t"]), "t1": float(index[after or frames[j - 1]]["t"])})
            i = j
    return out


def plan_times(gap: dict, rate: float, have: list[float], skip: list[tuple[float, float]] = ()) -> list[float]:
    """Seconds to cut in a gap's window at `rate` frames a second: inside (t0, t1), not within half a step of a frame
    the clip already has, not in a span the capture marked to skip."""
    t0, t1 = gap["t0"], gap["t1"]
    if t1 <= t0 or rate <= 0:
        return []
    step = 1.0 / rate
    times, t = [], t0 + step
    while t < t1 - step / 2:
        if all(abs(t - h) > step / 2 for h in have) and not any(a <= t <= b for a, b in skip):
            times.append(round(t, 3))
        t += step
    return times


def _prev_original(clip_frames: list[tuple[float, str]], t: float) -> tuple[str, float] | None:
    """The original frame of the clip at or before second t (refill names hang off originals only)."""
    best = None
    for ft, n in clip_frames:
        if ft <= t and not is_refill(n):
            best = (n, ft)
    return best


def cut(ctx, clip_path: Path, gap: dict, rate: float, index: dict[str, dict], frames_dir: Path, shape) -> list[dict]:
    """Cut the gap's window from the clip at `rate`, keep the sharpest of every OVERSAMPLE candidates, write them into
    frames_dir; returns their index entries ({frame, clip, t, refill: True})."""
    import cv2
    from plypipe.stages import frames as fr
    from plypipe.util import run

    clip_frames = sorted((float(e["t"]), n) for n, e in index.items() if e.get("clip") == gap["clip"] and e.get("t") is not None)
    skip = fr._exclusions(ctx).get(gap["clip"], [])
    wanted = plan_times(gap, rate, [t for t, _ in clip_frames], skip)
    if not wanted:
        return []
    from plypipe import plan
    long_side = int(ctx.opt("long_side") or (plan.read(ctx.out).get("input") or {}).get("longSideUsed") or max(shape))
    tm = None if ctx.opt("no_tonemap") else fr.tonemap_filter(fr.probe_video(clip_path)["color"])
    cand_rate = rate * OVERSAMPLE
    # decode only the seconds that can give a wanted frame, one cut per run of them: a gap that spans a skipped part of
    # the walk (capture.json exclude) would otherwise decode all of it at the candidate rate and throw it away
    runs, cur = [], [wanted[0]]
    for t in wanted[1:]:
        if t - cur[-1] > 2.5 / rate:
            runs.append(cur)
            cur = []
        cur.append(t)
    runs.append(cur)
    with tempfile.TemporaryDirectory(dir=ctx.out) as tmp:
        cands = []
        for r, ts in enumerate(runs):
            lo = max(0.0, gap["t0"], ts[0] - 1.0 / rate)
            hi = min(gap["t1"], ts[-1] + 1.0 / rate)
            raw = Path(tmp) / f"run{r}"
            raw.mkdir()
            # -ss before -i seeks to the keyframe and decodes from there: frame k of the output is at lo + k / cand_rate
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{lo:.3f}", "-i", str(clip_path),
                 "-t", f"{hi - lo:.3f}",
                 "-vf", f"fps={cand_rate:.4f},{fr._scale_filter(long_side)}" + (f",{tm}" if tm else ""), "-q:v", "2",
                 str(raw / "%06d.jpg")], ctx, "sfm")
            cands += [(lo + k / cand_rate, f) for k, f in enumerate(sorted(raw.glob("*.jpg")))]
        out = []
        for t in wanted:
            near = [(ct, f) for ct, f in cands if abs(ct - t) <= 0.5 / rate]
            if not near:
                continue
            scored = []
            for ct, f in near:
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is not None and img.shape[:2] == tuple(shape[:2]):
                    scored.append((fr.sharpness(img), ct, f))
            if not scored:
                continue
            _, ct, f = max(scored)
            prev = _prev_original(clip_frames, ct)
            if prev is None:
                continue
            name = refill_name(prev[0], ct - prev[1])
            if (frames_dir / name).exists() or name in index:
                continue
            shutil.copy2(f, frames_dir / name)
            out.append({"frame": name, "clip": gap["clip"], "t": round(ct, 3), "refill": True})
        return out


def write_pairs(path: Path, new: list[str], all_names: list[str], clip_of: dict[str, str], k: int = NEIGHBOURS) -> int:
    """Pairs for the new frames: each with the k frames either side of it in name order, in the same clip."""
    order = sorted(all_names)
    pos = {n: i for i, n in enumerate(order)}
    pairs = set()
    for n in new:
        i = pos[n]
        for j in range(max(0, i - k), min(len(order), i + k + 1)):
            m = order[j]
            if m != n and clip_of.get(m) == clip_of.get(n):
                pairs.add(tuple(sorted((n, m))))
    path.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))
    return len(pairs)


def update_index(out: Path, add: list[dict], remove: set[str]) -> None:
    f = out / "frames_index.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    rows = [r for r in rows if r.get("frame") not in remove] + [r for r in add if r["frame"] not in remove]
    rows.sort(key=lambda r: r["frame"])
    f.write_text(json.dumps(rows))


def clip_path(ctx, clip: str) -> Path | None:
    """The source clip on this machine, or None (a resumed run or a CPU solve box may not have the clips)."""
    src = ctx.opt("_input")
    if not src:
        return None
    src = Path(src)
    p = src if src.is_file() and src.name == clip else src / clip
    return p if p.is_file() else None


def ffmpeg_ok() -> bool:
    try:
        return subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False
