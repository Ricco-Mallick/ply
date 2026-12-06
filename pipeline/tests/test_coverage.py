"""Coverage map: a wall nobody faced is a gap, the walls that were filmed are not, and a table does not hide a wall."""
import json

import numpy as np

from plypipe import colmap_txt, coverage, geometry

CELL = 0.1


def _room(n: int = 60, table: bool = False) -> tuple[np.ndarray, dict, np.ndarray]:
    """A 6 x 6 m room: free inside, a blocked ring of walls; wall points from 0 to 2.6 m (for the sight grid)."""
    g = np.full((n + 4, n + 4), coverage.UNKNOWN, np.uint8)
    g[1:-1, 1:-1] = coverage.BLOCKED
    g[2:-2, 2:-2] = coverage.FREE
    pts = []
    for r in range(1, n + 3):
        for c in range(1, n + 3):
            if g[r, c] == coverage.BLOCKED:
                for y in np.linspace(0.1, 2.5, 12):
                    pts.append([(c + 0.5) * CELL, y, (r + 0.5) * CELL])
    if table:  # a 2 x 1 m table, 0.75 m high, in the middle: blocked on the grid, no points at eye height
        g[28:38, 22:42] = coverage.BLOCKED
        for r in range(28, 38):
            for c in range(22, 42):
                pts.append([(c + 0.5) * CELL, 0.75, (r + 0.5) * CELL])
    meta = {"cellSize": CELL, "origin": [0.0, 0.0]}
    return g, meta, np.array(pts)


def _look(c: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP cam_from_world (qvec, tvec) for a level camera at c looking at target (world y up, camera y down)."""
    f = target - c
    f[1] = 0.0
    f /= np.linalg.norm(f)
    down = np.array([0.0, -1.0, 0.0])
    right = np.cross(down, f)
    R = np.stack([right, down, f])  # rows: camera axes in world
    return geometry.mat_to_quat(R), -R @ c


def _model(views: list[tuple[np.ndarray, np.ndarray]], pts: np.ndarray) -> colmap_txt.Model:
    ims = []
    for i, (c, tgt) in enumerate(views):
        q, t = _look(np.asarray(c, float), np.asarray(tgt, float))
        ims.append(colmap_txt.Image(i + 1, q, t, 1, f"{i:06d}.jpg", ""))
    n = len(pts)
    return colmap_txt.Model(["1 PINHOLE 1280 960 900 900 640 480"], ims, np.arange(n), pts, np.zeros((n, 3), np.uint8),
                            np.zeros(n), np.full(n, 3, np.int32), [""] * n)


def _walk(targets: list[np.ndarray]) -> list:
    """Cameras on a small loop in the middle of the room, each turned to one of the targets in turn."""
    out = []
    for k in range(48):
        a = 2 * np.pi * k / 48
        c = np.array([3.2 + 0.6 * np.cos(a), 1.45, 3.2 + 0.6 * np.sin(a)])
        out.append((c, targets[k % len(targets)]))
    return out


def test_unfilmed_wall_is_the_only_gap(tmp_path):
    g, meta, pts = _room()
    west, east, north = np.array([0.0, 1.2, 3.2]), np.array([6.4, 1.2, 3.2]), np.array([3.2, 1.2, 0.0])
    model = _model(_walk([west, east, north]), pts)  # the south wall (z = 6.3) is never faced
    s = coverage.run(g, meta, model, tmp_path)
    assert s["gaps"], s
    big = s["gaps"][0]
    assert big["lengthM"] > 3.0 and big["centre"][1] > 5.5, big   # on the south wall
    assert all(x["centre"][1] > 5.0 for x in s["gaps"] if x["lengthM"] > 1.0), s["gaps"]
    assert big["standAt"][1] < big["centre"][1] and abs(big["faceYawDeg"]) < 45, big  # stand north of it, face +z
    assert (tmp_path / "coverage.png").exists() and json.loads((tmp_path / "coverage.json").read_text())["gaps"]


def test_all_walls_filmed_no_gaps():
    g, meta, pts = _room()
    targets = [np.array(t) for t in ([0.0, 1.2, 3.2], [6.4, 1.2, 3.2], [3.2, 1.2, 0.0], [3.2, 1.2, 6.4])]
    s = coverage.run(g, meta, _model(_walk(targets), pts))
    assert not [x for x in s["gaps"] if x["lengthM"] > 1.0], s["gaps"]
    assert s["wallSeenShare"] > 0.7, s


def test_table_does_not_hide_the_wall_behind_it():
    g, meta, pts = _room(table=True)
    targets = [np.array(t) for t in ([0.0, 1.2, 3.2], [6.4, 1.2, 3.2], [3.2, 1.2, 0.0], [3.2, 1.2, 6.4])]
    views = [(np.array([3.2 + dx, 1.45, 1.6]), targets[3]) for dx in np.linspace(-2.0, 2.0, 12)]  # north of the table, facing south over it
    views += [(np.array([3.2 + dx, 1.45, 4.8]), targets[2]) for dx in np.linspace(-2.0, 2.0, 12)]
    views += [(np.array([1.0, 1.45, 3.2 + dz]), targets[0]) for dz in np.linspace(-2.0, 2.0, 12)]
    views += [(np.array([5.4, 1.45, 3.2 + dz]), targets[1]) for dz in np.linspace(-2.0, 2.0, 12)]
    s = coverage.run(g, meta, _model(views, pts))
    south = [x for x in s["gaps"] if x["centre"][1] > 5.5 and x["lengthM"] > 1.0]
    assert not south, s["gaps"]
