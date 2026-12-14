# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""The app's route test on real twins needs a twin's walking grid and where its frames were taken: write them as a fixture.

    python scripts/route_fixture.py <twin folder> app/test/fixtures/classroom-6efa --source <url of the twin>

Reads occupancy.json / occupancy.png and live-sparse.json (the position of every frame, in capture order, with its clip)
and places.json when there is one, and writes <stem>.json and <stem>.bin.gz. The .bin.gz is the grid exactly as the
viewer reads it, gzipped: one byte a cell, 255 free, 0 blocked, 127 unknown, row-major, row = +z, column = +x, top-left
cell at the meta's origin. The .json carries the meta, the frames' (x, z) and clips, the places' (x, z), and the
SHA-256 of the uncompressed bytes (scripts/lidar/grid_fixture.py writes the same for a scan twin, uncompressed).

    node --experimental-strip-types app/test/routes-real.test.mts     # routes over it
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def fixture(folder: Path, out_stem: Path, source: str = "") -> dict:
    meta = json.loads((folder / "occupancy.json").read_text())
    grid = cv2.imread(str(folder / meta.get("image", "occupancy.png")), cv2.IMREAD_GRAYSCALE)
    if grid is None or grid.shape != (meta["height"], meta["width"]):
        raise SystemExit(f"{folder}: no grid of {meta['height']} x {meta['width']}")
    bad = set(np.unique(grid).tolist()) - {0, 127, 255}
    if bad:
        raise SystemExit(f"{folder}: the image holds values outside 0/127/255: {sorted(bad)}")
    live = json.loads((folder / "live-sparse.json").read_text())
    frames = [f for f in live["frames"] if f.get("registered", True) and f.get("c")]
    clips = sorted({f["clip"] for f in frames})
    places = []
    if (folder / "places.json").exists():
        places = [[round(p["p"][0], 3), round(p["p"][2], 3)] for p in json.loads((folder / "places.json").read_text()).get("places", []) if p.get("p")]
    raw = grid.tobytes()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out_stem}.bin.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    doc = {"scene": out_stem.name, "source": source, "written": datetime.date.today().isoformat(),
           "gridSource": meta.get("source"), "cell": meta["cellSize"], "origin": meta["origin"], "width": meta["width"],
           "height": meta["height"], "values": meta["values"], "counts": meta["stats"], "walk": meta.get("walk"),
           "frames": [[round(f["c"][0], 3), round(f["c"][2], 3)] for f in frames],
           "clip": [clips.index(f["clip"]) for f in frames], "places": places,
           "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    Path(f"{out_stem}.json").write_text(json.dumps(doc, separators=(",", ":")))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", default="")
    a = ap.parse_args(argv)
    doc = fixture(a.folder, a.out, a.source)
    print(json.dumps({k: doc[k] for k in ("cell", "width", "height", "counts", "sha256", "bytes")} | {"frames": len(doc["frames"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
