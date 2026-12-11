# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""lens: the lens model the camera solve starts from, read off the clips themselves.

A phone's main camera is close to a pinhole: one radial term (SIMPLE_RADIAL) fits it, and with so few parameters the
focal length stays put on a capture with little rotation. A wide action camera (DJI Osmo Action, GoPro) bends straight
lines near the edges of the picture far more than one term can undo, so its clips get OPENCV (two radial and two
tangential terms, focal x and y apart). OPENCV also fits a phone lens, so a capture with any action-camera clip in it
gets OPENCV throughout. The chapel, filmed on a DJI Osmo Action 5 Pro and solved with OPENCV, placed 1,223 of 1,236
frames.

The frames stage reads each clip's tags: the container's encoder ("DJI OsmoAction5 Pro"), its streams' handler names
and codec tags (DJI's "djmd" metadata track, GoPro's "gpmd"), and last the file name, matched anywhere in it because
the capture app adds a `clip-NN-` prefix. The choice goes into .done/frames.json, which travels with the job folder to
a CPU solver, a resumed run and a solve bench replay. An explicit --camera-model beats it.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

DEFAULT = "SIMPLE_RADIAL"
WIDE = "OPENCV"
NARROW = ("SIMPLE_RADIAL", "RADIAL")  # too few terms for an action camera's lens
_DJI_NAME = re.compile(r"(?:^|[^a-z0-9])dji_\d{8}", re.I)                    # DJI_20261128142819_0086_D.MP4
_GOPRO_NAME = re.compile(r"(?:^|[^a-z0-9])(?:g[hx]\d{6}|gopr\d{4})\.", re.I)  # GX010042.MP4, GOPR0042.MP4


def tags_of(probe: dict) -> dict:
    """The parts of ffprobe's JSON that say which camera made a clip."""
    streams = probe.get("streams") or []
    return {"encoder": ((probe.get("format") or {}).get("tags") or {}).get("encoder"),
            "handlers": [h for s in streams if (h := (s.get("tags") or {}).get("handler_name"))],
            "codecTags": [c for s in streams if (c := s.get("codec_tag_string"))]}


def probe(video: Path) -> dict:
    """A clip's camera tags (header only, so it is quick on a 4K file). No ffprobe, or a file it cannot read: no tags."""
    if not shutil.which("ffprobe"):
        return tags_of({})
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                              "format_tags=encoder:stream=codec_tag_string:stream_tags=handler_name", "-of", "json", str(video)],
                             capture_output=True, text=True, check=True, timeout=120).stdout
        return tags_of(json.loads(out))
    except (OSError, ValueError, subprocess.SubprocessError):
        return tags_of({})


def camera_of(name: str, tags: dict) -> dict:
    """What made one clip, as far as its tags and name tell: {'camera', 'wide', 'by'}. A clip nothing identifies is
    {'camera': None, 'wide': False, 'by': None}, which the solve treats as a phone."""
    enc = (tags.get("encoder") or "").strip()
    handlers = [h.strip().upper() for h in tags.get("handlers") or []]
    codecs = [c.strip().lower() for c in tags.get("codecTags") or []]
    if enc.upper().startswith("DJI"):
        return {"camera": enc, "wide": True, "by": "encoder tag"}
    if "djmd" in codecs or any(h.startswith("DJI") for h in handlers):
        return {"camera": "DJI", "wide": True, "by": "DJI metadata track"}
    if "gpmd" in codecs or any("GOPRO" in h for h in handlers):
        return {"camera": "GoPro", "wide": True, "by": "GoPro metadata track"}
    if _DJI_NAME.search(name):
        return {"camera": "DJI", "wide": True, "by": "file name"}
    if _GOPRO_NAME.search(name):
        return {"camera": "GoPro", "wide": True, "by": "file name"}
    return {"camera": None, "wide": False, "by": None}


def choose(cams: dict[str, dict]) -> dict:
    """The lens model for the whole capture from each clip's camera_of(). `mixed` lists the clips that are not from
    an action camera when some others are."""
    wide = {f: c for f, c in cams.items() if c["wide"]}
    if not wide:
        return {"model": DEFAULT, "why": "no clip is from a wide action camera", "clips": cams}
    names = ", ".join(sorted({c["camera"] for c in wide.values()}))
    by = " and ".join(sorted({c["by"] for c in wide.values()}))
    rec = {"model": WIDE, "why": f"{len(wide)} of {len(cams)} clips from a wide action camera ({names}, by its {by})",
           "clips": cams}
    if len(wide) < len(cams):
        rec["mixed"] = sorted(f for f in cams if f not in wide)
    return rec


def detect(videos: list[Path]) -> dict:
    return choose({v.name: camera_of(v.name, probe(v)) for v in videos})


def recorded(out: Path) -> dict | None:
    """The frames stage's choice for this job, or None (photos, an AR scan, or a job framed before it was recorded)."""
    try:
        rec = json.loads((Path(out) / ".done" / "frames.json").read_text()).get("lens")
    except (OSError, ValueError, AttributeError):
        return None
    return rec if isinstance(rec, dict) and rec.get("model") else None


def resolve(ctx) -> tuple[str, str]:
    """(model, why) for the solve: --camera-model, else what the frames stage read off the clips, else SIMPLE_RADIAL.
    Every place that makes or checks a COLMAP camera asks this, so the database and its resume signature agree."""
    explicit, rec = ctx.opt("camera_model"), recorded(ctx.out)
    if explicit:
        if rec and rec["model"] != explicit:
            return explicit, f"--camera-model (the clips suggest {rec['model']}: {rec['why']})"
        return explicit, "--camera-model"
    if rec:
        return rec["model"], rec["why"]
    return DEFAULT, "default (no lens was read off the input)"


def camera_model(ctx) -> str:
    return resolve(ctx)[0]


def overruled(ctx) -> bool:
    """An explicit model with too few terms for the action camera the clips came from."""
    rec = recorded(ctx.out)
    return bool(ctx.opt("camera_model") in NARROW and rec and rec["model"] == WIDE)
