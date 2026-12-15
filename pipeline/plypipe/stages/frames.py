# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""frames: video (or a folder of photos) -> sharp, evenly spaced, resized JPEGs in <out>/frames.

Video path: ffmpeg oversamples at `fps * oversample` (auto-rotated, long side capped), then
for every window of `oversample` consecutive frames the sharpest one (variance of the
Laplacian) is kept. Frames far blurrier than their neighbours are dropped as long as that
does not open a gap of more than `max_gap` windows (gaps break SfM more than blur does).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import cv2
import numpy as np

from plypipe import lens, plan
from plypipe.util import Ctx, need, run

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
# transfer functions of HDR video (phones record HLG by default in HDR mode): written as plain 8-bit frames they come
# out washed out and green, so they are tone mapped to BT.709 on the way (tonemap_filter)
HDR_TRANSFERS = {"arib-std-b67": "HLG", "smpte2084": "PQ"}
# linear light at the HLG/PQ reference white (203 nits, ITU-R BT.2408), BT.2020 -> BT.709, then mobius: mid-tones kept
# as shot and only highlights rolled off. Chosen on the office iPhone clips (Dolby Vision 8.4 / HLG): hable came out a
# stop darker, the untouched frames washed out and green
TONEMAP = ("zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=mobius:desat=0:param=0.3,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
_ZSCALE: list[bool] = []


def tonemap_filter(color: dict | None) -> str | None:
    """The filter chain that brings an HDR clip to SDR, or None (SDR, or an ffmpeg without zscale)."""
    if not (color or {}).get("hdr"):
        return None
    if not _ZSCALE:
        try:
            out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.TimeoutExpired):
            out = ""
        _ZSCALE.append(" zscale " in out and " tonemap " in out)
    return TONEMAP if _ZSCALE[0] else None


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian on a 640-px greyscale copy (resolution independent enough
    to compare frames of one video)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    s = 640.0 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def select_sharpest(scores: list[float], window: int, rel_min: float = 0.35, max_gap: int = 2,
                    skip=None) -> list[int]:
    """Indices to keep: the sharpest per window, minus outliers that are much blurrier than
    the median of kept frames, never dropping more than `max_gap` windows in a row.
    skip(i) -> True: frame i is in a span the user left out. Those windows are dropped before the median, so a bright
    stretch that is not used cannot make the footage that is (a dim room) look blurry."""
    if window < 1:
        raise ValueError("window must be >= 1")
    picks = []
    for start in range(0, len(scores), window):
        seg = scores[start:start + window]
        picks.append(start + int(np.argmax(seg)))
    if skip is not None:
        picks = [i for i in picks if not skip(i)]
    if not picks:
        return []
    med = float(np.median([scores[i] for i in picks]))
    keep, gap = [], 0
    for i in picks:
        if scores[i] < rel_min * med and gap < max_gap:
            gap += 1
            continue
        keep.append(i)
        gap = 0
    return keep


def probe_duration(video: Path) -> float | None:
    if not shutil.which("ffprobe"):
        return None
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
                             capture_output=True, text=True, check=True).stdout
        return float(json.loads(out)["format"]["duration"])
    except Exception:
        return None


def _color_of(st: dict) -> dict:
    """How a clip says its colours are encoded. Tags the file leaves out stay None (ffprobe may also say 'unknown')."""
    pix, raw = st.get("pix_fmt"), str(st.get("bits_per_raw_sample") or "")
    deep = re.search(r"p(\d\d)(?:le|be)$", pix or "")
    depth = int(raw) if raw.isdigit() else int(deep.group(1)) if deep else 8 if re.match(r"^(yuvj?4\d\dp|nv12|nv21)$", pix or "") else None
    return {"transfer": st.get("color_transfer"), "primaries": st.get("color_primaries"), "space": st.get("color_space"),
            "pixFmt": pix, "bitDepth": depth, "hdr": HDR_TRANSFERS.get(st.get("color_transfer") or "")}


def color_summary(clips: list[dict]) -> dict:
    """colorTransfers: clips per transfer tag ('unknown' when untagged); hdrClips: the clips tagged HLG or PQ."""
    counts: dict[str, int] = {}
    for c in clips:
        t = (c.get("color") or {}).get("transfer") or "unknown"
        counts[t] = counts.get(t, 0) + 1
    return {"colorTransfers": counts, "hdrClips": [c["file"] for c in clips if (c.get("color") or {}).get("hdr")]}


def probe_video(video: Path) -> dict:
    """Duration, pixel size and colour tags of a clip, for the plan (the stage itself only needs the duration)."""
    none = {"durationSec": None, "width": None, "height": None, "longSide": None, "color": _color_of({})}
    if not shutil.which("ffprobe"):
        return none
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height,pix_fmt,bits_per_raw_sample,color_transfer,color_primaries,color_space:format=duration",
                              "-of", "json", str(video)],
                             capture_output=True, text=True, check=True).stdout
        j = json.loads(out)
        st = (j.get("streams") or [{}])[0]
        w, h = st.get("width"), st.get("height")
        dur = j.get("format", {}).get("duration")
        return {"durationSec": float(dur) if dur else None, "width": w, "height": h,
                "longSide": max(w, h) if w and h else None, "color": _color_of(st)}
    except Exception:
        return none


def _capture(src: Path, ctx: Ctx) -> dict | None:
    """capture.json as the app wrote it: the phone's own quality and motion samples."""
    for f in ((src / "capture.json") if src.is_dir() else Path("/nonexistent"), ctx.out / "capture.json"):
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            continue
    return None


def _scale_filter(long_side: int) -> str:
    # never upscale; keep even dimensions
    return (f"scale='if(gte(iw,ih),min({long_side},iw),-2)':'if(gte(iw,ih),-2,min({long_side},ih))'"
            ":flags=lanczos")


def run_stage(ctx: Ctx, src: Path) -> dict:
    # defaults until the plan has looked at the clips (a folder of photos skips the plan entirely)
    fps = float(ctx.opt("fps", 2.5))
    long_side = int(ctx.opt("long_side", (plan.read(ctx.out).get("device") or {}).get("maxLongSide") or 1600))
    oversample = int(ctx.opt("oversample", 4))
    max_frames = ctx.opt("max_frames")
    out = ctx.frames_dir
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    lidar = _lidar_scans(ctx, src)
    if lidar:
        return _lidar_frames(ctx, src, lidar, out, oversample, max_frames)

    if src.is_dir() and not any(p.suffix.lower() in VIDEO_EXT or p.suffix.lower() == ".tar" for p in src.iterdir()):
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT)
        if not files:
            raise ValueError(f"no images in {src}")
        kept = 0
        scores = []
        for i, p in enumerate(files):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                ctx.log.emit("frames", "warn", f"unreadable image skipped: {p.name}")
                continue
            h, w = img.shape[:2]
            s = long_side / max(h, w)
            if s < 1:
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            scores.append(sharpness(img))
            cv2.imwrite(str(out / f"{kept:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept += 1
        return {"source": "images", "input": len(files), "kept": kept, "dropped": len(files) - kept,
                "sharpnessMedian": float(np.median(scores)) if scores else 0.0}

    tars = sorted(p for p in src.iterdir() if p.suffix.lower() == ".tar") if src.is_dir() else []
    videos = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT) if src.is_dir() else [src]
    # what this capture needs, from the clips themselves: a fast hand-held walk wants more frames per
    # second than a slow tripod pass, and a 4k clip has the pixels for a bigger working resolution
    probes = [probe_video(v) for v in videos]
    duration = sum(p["durationSec"] or 0 for p in probes)
    source_long = max((p["longSide"] or 0 for p in probes), default=0) or 1920
    dev = plan.read(ctx.out).get("device") or {}  # plypipe.device, written by the cli for this machine
    planned = plan.input_plan(duration, len(videos), source_long, _capture(src, ctx), max_side=dev.get("maxLongSide"))
    fps = float(ctx.opt("fps", planned["keptFps"]))
    long_side = int(ctx.opt("long_side", planned["longSide"]))
    planned.update(fpsUsed=fps, longSideUsed=long_side)
    plan.write(ctx.out, "input", planned)
    ctx.log.emit("frames", "progress", f"plan: {planned['why']}")
    hdr = [f"{v.name} ({p['color']['hdr']})" for v, p in zip(videos, probes) if p["color"]["hdr"]]
    if hdr and not ctx.opt("no_tonemap"):
        if tonemap_filter(probes[[p["color"]["hdr"] is not None for p in probes].index(True)]["color"]):
            ctx.log.emit("frames", "progress", f"HDR clips tone mapped to SDR: {', '.join(hdr)}")
        else:
            ctx.log.emit("frames", "warn", f"HDR clips: {', '.join(hdr)}. This ffmpeg has no zscale, so they are not tone "
                         "mapped and will look washed out in the twin")
    if tars:
        return _ar_frames(ctx, src, tars, videos, out, fps, oversample, long_side, max_frames, probes)
    if not videos:
        raise ValueError(f"no videos in {src}")
    # which lens model the solve starts from: OPENCV for a wide action camera (DJI, GoPro), read off the clips' tags
    cam = lens.detect(videos)
    ctx.log.emit("frames", "progress", f"lens: {cam['model']}, {cam['why']}")
    if cam.get("mixed"):
        ctx.log.emit("frames", "warn", f"clips from different cameras: {', '.join(cam['mixed'])} not from the action camera "
                     "the other clips came from. Clips with the same frame size share one camera in the solve, so film a "
                     "capture with one camera")
    # the capture app ships capture.json (quality + sensor log, spans to skip) next to the clips; keep it with the job
    if src.is_dir() and (src / "capture.json").exists():
        shutil.copy2(src / "capture.json", ctx.out / "capture.json")
    (ctx.out / "frames_index.json").unlink(missing_ok=True)
    clips, kept = [], 0
    for v, pr in zip(videos, probes):
        tm = None if ctx.opt("no_tonemap") else tonemap_filter(pr["color"])
        st = _video_frames(ctx, v, out, kept, fps, oversample, long_side, max_frames / len(videos) if max_frames else None, tm)
        clips.append({"file": v.name, "firstFrame": kept, **st, "color": {**pr["color"], "toneMapped": bool(tm)}})
        kept += st["kept"]
    if len(clips) == 1:
        return {"source": "video", **{k: v for k, v in clips[0].items() if k not in ("file", "firstFrame")}, **color_summary(clips),
                "lens": cam}
    soft = blurry_clips(clips)
    if soft:
        ctx.log.emit("frames", "warn", "much blurrier than the sharpest clip (kept, since dropping them would open gaps in "
                     "the solve; reshoot slower if those areas look soft): "
                     + ", ".join(f"{c['file']} ({c['ratio']:.0%})" for c in soft))
    return {"source": "videos", "clips": clips, "kept": kept, "dropped": sum(c["dropped"] for c in clips),
            "sharpnessMedian": float(np.median([c["sharpnessMedian"] for c in clips])), "blurryClips": soft,
            **color_summary(clips), "lens": cam}


def blurry_clips(clips: list[dict], ratio: float = 0.3) -> list[dict]:
    """Clips whose median sharpness is under `ratio` of the sharpest clip's. Darkness lowers the measure too (the
    chapel's dim 0064 sat at 37% while looking sharp), so the bar is low enough to name only clips soft throughout.

    Blurry frames are only dropped against their own clip's median, so a clip that is soft throughout keeps nearly
    every frame: the chapel's 0053 sat at 27% of the sharpest clip and lost 3 of 240. Frames that are the only view of
    a place still beat a gap, so this reports the clip instead of cutting it."""
    best = max((c.get("sharpnessMedian") or 0.0 for c in clips), default=0.0)
    if best <= 0:
        return []
    return [{"file": c["file"], "ratio": round(c["sharpnessMedian"] / best, 2)} for c in clips
            if c.get("sharpnessMedian") is not None and c["sharpnessMedian"] < ratio * best]


def _exclusions(ctx: Ctx) -> dict[str, list[tuple[float, float]]]:
    """Spans the user marked for replacing in the app (capture.json clips[].exclude, seconds), per clip file."""
    try:
        cj = json.loads((ctx.out / "capture.json").read_text())
    except (OSError, ValueError):
        return {}
    return {c["file"]: [tuple(x) for x in c.get("exclude") or []] for c in cj.get("clips", []) if c.get("file")}


def _note_frames(ctx: Ctx, entries: list[dict]) -> None:
    """frames_index.json: which clip and second each frame came from (the coverage preview maps gaps back to the video)."""
    f = ctx.out / "frames_index.json"
    cur = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps(cur + entries))


_HWDEC: dict[str, list[str]] = {}


def decode_args(src: Path) -> list[str]:
    """`-hwaccel cuda` where NVDEC can decode this kind of clip, else nothing (software decoding).

    The frames stage decodes every source frame to keep the sharpest of each window. On the chapel's 4K 10-bit HEVC
    that was 9 of the run's 119 min on the CPU while the GPU was billed; NVDEC did a 30 s clip in 4.8 s instead of
    25.7 s, with pixel-identical frames. Probed once per codec on one frame, so a box without NVDEC (Kaggle CPU, a
    laptop) or an unsupported codec just keeps the old path. PLY_NO_HWDEC=1 turns it off."""
    if os.environ.get("PLY_NO_HWDEC") == "1" or not shutil.which("nvidia-smi"):
        return []
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                            "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip()
    if codec not in _HWDEC:
        try:
            ok = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(src),
                                 "-frames:v", "1", "-f", "null", "-"], capture_output=True, timeout=120).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        _HWDEC[codec] = ["-hwaccel", "cuda"] if ok else []
    return _HWDEC[codec]


def _video_frames(ctx: Ctx, src: Path, out: Path, start: int, fps: float, oversample: int, long_side: int,
                  max_frames: float | None, tonemap: str | None = None) -> dict:
    """Sharpest frame per window of one video, written to out/ numbered from `start`."""
    need("ffmpeg", "Install ffmpeg (apt install ffmpeg) or put a static build on PATH.")
    duration = probe_duration(src)
    if max_frames and duration:
        capped = min(fps, float(max_frames) / duration)
        if capped < fps - 0.05:
            ctx.log.emit("frames", "warn", f"{src.name}: frame cap {int(max_frames)} lowers the kept rate from {fps:.2f} to {capped:.2f}/s")
        fps = capped
    raw = ctx.out / "frames_raw"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    hw = decode_args(src)
    extract = lambda pre: run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *pre, "-i", str(src),
                               "-vf", f"fps={fps * oversample:.4f},{_scale_filter(long_side)}" + (f",{tonemap}" if tonemap else ""), "-q:v", "2",
                               str(raw / "%06d.jpg")], ctx, "frames")
    try:
        extract(hw)
    except RuntimeError:
        if not hw:
            raise
        ctx.log.emit("frames", "warn", f"{src.name}: GPU decoding failed part-way; decoding on the CPU instead")
        shutil.rmtree(raw)
        raw.mkdir(parents=True)
        hw = []
        extract(hw)
    files = sorted(raw.glob("*.jpg"))
    if not files:
        raise RuntimeError("ffmpeg produced no frames (is the input a video?)")
    scores = []
    for i, p in enumerate(files):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        scores.append(sharpness(img))
        if i % 200 == 0:
            ctx.log.emit("frames", "progress", f"{src.name}: scored {i}/{len(files)}", done=i, total=len(files))
    rate = fps * oversample  # frame i of the extraction sits at i / rate seconds
    skip = _exclusions(ctx).get(src.name, [])
    left_out = lambda i: any(a <= i / rate <= b for a, b in skip)
    keep = select_sharpest(scores, oversample, skip=left_out if skip else None)
    excluded = [s0 + int(np.argmax(scores[s0:s0 + oversample])) for s0 in range(0, len(scores), oversample)]
    excluded = [i for i in excluded if left_out(i)] if skip else []
    excluded_sec = sum(max(0.0, min(b, duration or b) - max(a, 0.0)) for a, b in skip) if skip else 0.0
    for n, i in enumerate(keep):
        shutil.move(str(files[i]), out / f"{start + n:06d}.jpg")
    _note_frames(ctx, [{"frame": f"{start + n:06d}.jpg", "clip": src.name, "t": round(i / rate, 2)} for n, i in enumerate(keep)])
    shutil.rmtree(raw)
    return {"source": "video", "durationSec": duration, "fps": fps, "oversample": oversample,
            "keptPerSecond": round(len(keep) / (duration - excluded_sec), 3) if duration and duration > excluded_sec else None,
            "excludedSec": round(excluded_sec, 1),
            "decoder": "nvdec" if hw else "cpu", "extracted": len(files), "windows": -(-len(files) // oversample), "kept": len(keep),
            "dropped": -(-len(files) // oversample) - len(keep), "excluded": len(excluded),
            "sharpnessMedian": float(np.median([scores[i] for i in keep])) if keep else 0.0}


def _ar_frames(ctx: Ctx, src: Path, tars: list[Path], videos: list[Path], out: Path, fps: float, oversample: int,
               long_side: int, max_frames, probes: list[dict]) -> dict:
    """AR scans from the capture app: tars of keyframes (already chosen on the phone for motion and spacing) plus
    poses.json (camera-to-world in ARCore's 'local-floor' space: metres, +y up, floor at y = 0). Frames are copied
    in order, the softest few percent dropped; poses go to ar_poses.json for align (real scale, level floor)."""
    if (src / "capture.json").exists():
        shutil.copy2(src / "capture.json", ctx.out / "capture.json")
    (ctx.out / "frames_index.json").unlink(missing_ok=True)
    kept, segments, dropped, scores_all = 0, [], 0, []
    skips = _exclusions(ctx)
    for seg, tp in enumerate(tars):
        # two passes: score every keyframe from a small greyscale decode, then fully decode only the ones kept
        # (an AR video records 4 frames/s; decoding them all at 886x1920 at once would run out of memory)
        with tarfile.open(tp) as tf:
            meta = json.loads(tf.extractfile("poses.json").read())
            scored = []
            for kf in meta["keyframes"]:
                try:
                    data = tf.extractfile(kf["file"]).read()
                except (KeyError, AttributeError):
                    continue
                small = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
                if small is not None:
                    scored.append((kf, sharpness(small)))
            if not scored:
                ctx.log.emit("frames", "warn", f"{tp.name}: no readable keyframes")
                continue
            sh = np.array([f[1] for f in scored])
            floor = np.percentile(sh, float(ctx.opt("ar_drop_pct", 5)))  # the phone already skips fast motion
            # many frames (video mode): keep the sharpest of each run of neighbours, up to the cap
            cap = int((max_frames or int(ctx.opt("ar_max_frames", 450))) / len(tars))
            step = max(1, int(np.ceil(len(scored) / cap)))
            keep = {i for w0 in range(0, len(scored), step) for i in [max(range(w0, min(w0 + step, len(scored))), key=lambda k: scored[k][1])]}
            seg_frames = []
            for i, (kf, sc) in enumerate(scored):
                t = (kf.get("t") or 0) / 1000
                if i not in keep or (step == 1 and sc < floor) or any(a <= t <= b for a, b in skips.get(tp.name, [])):
                    dropped += 1
                    continue
                img = cv2.imdecode(np.frombuffer(tf.extractfile(kf["file"]).read(), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    dropped += 1
                    continue
                h, w = img.shape[:2]
                s = long_side / max(h, w)
                if s < 1:
                    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                name = f"{kept:06d}.jpg"
                cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                seg_frames.append({"frame": name, "m": kf["m"], "t": kf.get("t"), "fx": kf["fx"] * min(1, s), "fy": kf["fy"] * min(1, s),
                                   "cx": kf["cx"] * min(1, s), "cy": kf["cy"] * min(1, s), "w": img.shape[1], "h": img.shape[0],
                                   **({"src": kf["src"]} if kf.get("src") else {})})
                scores_all.append(sc)
                _note_frames(ctx, [{"frame": name, "clip": tp.name, "t": round(t, 2)}])
                kept += 1
        segments.append({"file": tp.name, "keyframes": len(scored), "kept": len(seg_frames), "frames": seg_frames,
                         "coverage": meta.get("coverage"), "device": meta.get("device"), "space": meta.get("space", "local-floor")})
    if not kept:
        raise ValueError("the AR scans held no usable frames")
    (ctx.out / "ar_poses.json").write_text(json.dumps({"space": "local-floor", "segments": segments}))
    extra = []
    for v, pr in zip(videos, probes):  # uploaded videos next to AR scans: frames appended after the scans (no poses)
        st = _video_frames(ctx, v, out, kept, fps, oversample, long_side, None)
        extra.append({"file": v.name, "firstFrame": kept, **st, "color": pr["color"]})
        kept += st["kept"]
    return {"source": "ar", "segments": [{k: v for k, v in sg.items() if k != "frames"} for sg in segments], "videos": extra,
            "kept": kept, "dropped": dropped, "sharpnessMedian": float(np.median(scores_all)) if scores_all else 0.0,
            **color_summary(extra)}


def _lidar_scans(ctx: Ctx, src: Path) -> list[Path]:
    """iPhone LiDAR scans (Stray Scanner) among the inputs: zips are unpacked under the job, folders used as they are."""
    from plypipe import stray
    if not src.is_dir():
        return stray.find_scans(src.parent) if src.name == "odometry.csv" else []
    zips = sorted(p for p in src.iterdir() if p.suffix.lower() == ".zip")
    unpacked = ctx.out / "_lidar_in"
    if zips and unpacked.exists():
        shutil.rmtree(unpacked)
    for z in zips:
        stray.unzip(z, unpacked / z.stem)
    scans = stray.find_scans(src) + (stray.find_scans(unpacked) if zips else [])
    if zips and not scans:
        raise ValueError("the uploaded zip holds no Stray Scanner scan (a folder with odometry.csv and rgb.mp4)")
    return scans


def _lidar_frames(ctx: Ctx, src: Path, scans: list[Path], out: Path, oversample: int, max_frames) -> dict:
    """iPhone LiDAR scans -> the AR path: candidate keyframes with ARKit poses, then the usual sharpest-of-window pick.
    The kept frames' depth and confidence maps are copied to lidar/ with lidar.json (frame -> maps)."""
    from plypipe import stray
    rows = [stray.read_odometry(d) for d in scans]
    duration = sum(((r[-1]["t"] or 0) - (r[0]["t"] or 0)) for r in rows)
    probes = [probe_video(next(d / v for v in stray.VIDEO_NAMES if (d / v).is_file())) for d in scans]
    source_long = max((p["longSide"] or 0 for p in probes), default=0) or 1920
    planned = plan.input_plan(duration, len(scans), source_long, _capture(src, ctx))
    fps = float(ctx.opt("fps", planned["keptFps"]))
    long_side = int(ctx.opt("long_side", planned["longSide"]))
    planned.update(fpsUsed=fps, longSideUsed=long_side, source="iphone-lidar")
    plan.write(ctx.out, "input", planned)
    ctx.log.emit("frames", "progress", f"plan: {planned['why']} (iPhone LiDAR, {len(scans)} scan{'s' if len(scans) > 1 else ''})")
    tars_dir = ctx.out / "_lidar_tars"
    if tars_dir.exists():
        shutil.rmtree(tars_dir)
    tars_dir.mkdir(parents=True)
    summaries, tars = [], []
    for i, d in enumerate(scans):
        tp = tars_dir / f"lidar-{i + 1:02d}.tar"
        summaries.append(stray.to_ar_tar(d, tp, fps * oversample, long_side, tars_dir))
        tars.append(tp)
        ctx.log.emit("frames", "progress", f"{d.name}: {summaries[-1]['candidates']} candidate frames, "
                                           f"{summaries[-1]['depthFrames']} depth maps, walked {summaries[-1]['walkedM']} m")
    cap = int(max_frames) if max_frames else max(60, int(round(fps * duration)))
    res = _ar_frames(ctx, src, tars, [], out, fps, oversample, long_side, cap, [])
    # depth for the frames kept: copied next to the job (small: 256 x 192 x 2 bytes each), the unpacked scan is dropped
    poses = json.loads((ctx.out / "ar_poses.json").read_text())
    lid = ctx.out / "lidar"
    if lid.exists():
        shutil.rmtree(lid)
    lid.mkdir()
    index = {}
    for seg, d in zip(poses["segments"], scans):
        for fr, maps in stray.depth_index(d, seg["frames"]).items():
            dst = {"depth": f"{Path(fr).stem}{Path(maps['depth']).suffix}"}
            shutil.copy2(maps["depth"], lid / dst["depth"])
            if maps["confidence"]:
                dst["confidence"] = f"{Path(fr).stem}.conf.png"
                shutil.copy2(maps["confidence"], lid / dst["confidence"])
            index[fr] = dst
    (ctx.out / "lidar.json").write_text(json.dumps({"source": "stray", "units": "mm", "space": "arkit", "frames": index}))
    shutil.rmtree(tars_dir, ignore_errors=True)
    shutil.rmtree(ctx.out / "_lidar_in", ignore_errors=True)
    res.update(source="iphone-lidar", scans=summaries, depthMaps=len(index))
    return res
