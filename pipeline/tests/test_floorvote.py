# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""plypipe.floorvote on a synthetic room: floor the frames see frees unknown cells; a table, a wall and a mask that
spills onto them free nothing; blocked cells never change."""
from functools import lru_cache

import cv2
import numpy as np
import pytest

from plypipe import floorvote
from plypipe.stages.occupancy import BLOCKED, FREE, UNKNOWN

CELL = 0.1
LO = np.array([0.0, 0.0])
SHAPE = (60, 70)                     # z 0..6, x 0..7
TABLE = (2.0, 3.0, 2.0, 3.0, 0.75)   # x0, x1, z0, z1, top
WALL_X = 5.0
K = np.array([[80.0, 0, 80], [0, 80, 60], [0, 0, 1]])   # 4 cm a pixel at 3 m
WH = (160, 120)


def _look(C, yaw, pitch):
    """scene -> camera rotation for a camera at C turned `yaw` from +z and tipped `pitch` down."""
    f = np.array([np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f])


def _cast(R, C):
    """First surface of every pixel: (z-depth, what: 0 floor, 1 table top, 2 wall, -1 nothing, its height)."""
    W, H = WH
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = (R.T @ np.linalg.solve(K, np.stack([u.ravel(), v.ravel(), np.ones(u.size)]))).T
    best, what = np.full(len(d), np.inf), np.full(len(d), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, (axis, val) in enumerate([(1, 0.0), (1, TABLE[4]), (0, WALL_X)]):
            t = (val - C[axis]) / d[:, axis]
            P = C + t[:, None] * d
            ok = t > 0
            if k == 1:
                ok &= (P[:, 0] >= TABLE[0]) & (P[:, 0] <= TABLE[1]) & (P[:, 2] >= TABLE[2]) & (P[:, 2] <= TABLE[3])
            if k == 2:
                ok &= (P[:, 1] >= 0) & (P[:, 1] <= 2.5)
            if k == 0:
                ok &= P[:, 0] <= WALL_X
            hit = ok & (t < best)
            best[hit], what[hit] = t[hit], k
    return best.reshape(H, W), what.reshape(H, W), (C[1] + best * d[:, 1]).reshape(H, W)


def _poses():
    out = []
    for walk in ([(x, 0.8) for x in np.arange(0.6, 4.6, 0.5)], [(0.8, z) for z in np.arange(0.6, 5.6, 0.5)]):
        for x, z in walk:
            for yaw in (0.3, 0.9, 1.5, -0.3):
                C = np.array([x, 1.45, z])
                out.append((C, _look(C, yaw, 0.55)))
    return out


@lru_cache(maxsize=None)
def _rendered():
    return [(C, R, *_cast(R, C)[:2]) for C, R in _poses()]


def _views(spill=False, with_depth=False):
    out = []
    for C, R, depth, what in _rendered():
        mask = what == 0
        if spill:                          # a bad mask: the table top and the wall read as floor too
            mask = mask | (what == 1) | (what == 2)
        out.append(floorvote.FloorView(mask, K, R, C, depth if with_depth else None))
    return out


def _scene_points():
    rng = np.random.default_rng(0)
    top = np.c_[rng.uniform(TABLE[0], TABLE[1], 3000), np.full(3000, TABLE[4]), rng.uniform(TABLE[2], TABLE[3], 3000)]
    wall = np.c_[np.full(60000, WALL_X), rng.uniform(0, 2.5, 60000), rng.uniform(-3, 9, 60000)]
    return np.vstack([top, wall])


def _grid():
    g = np.full(SHAPE, UNKNOWN, np.uint8)
    g[:, int(WALL_X / CELL):int(WALL_X / CELL) + 1] = BLOCKED        # the wall, seen by the solve
    g[int(5.2 / CELL):int(5.6 / CELL), int(4.0 / CELL):int(4.4 / CELL)] = BLOCKED   # a cupboard the solve saw
    return g


def _cams():
    return np.array([[x, 1.45, 0.8] for x in np.arange(0.6, 4.6, 0.25)] + [[0.8, 1.45, z] for z in np.arange(0.6, 5.6, 0.25)])


@pytest.mark.parametrize("spill, with_depth", [(False, False), (True, False), (True, True)])
def test_seen_floor_frees_unknown_floor_and_nothing_else(spill, with_depth):
    pts = _scene_points()
    obstacles = None if with_depth else floorvote.Obstacles(pts)
    votes = floorvote.cast(_views(spill, with_depth), LO, CELL, SHAPE, obstacles, step=2)
    column = floorvote.column_evidence(pts, LO, CELL, SHAPE)
    g0 = _grid()
    meta = {"cellSize": CELL, "origin": LO.tolist(), "walkedRadius": 0.3}
    g, rec = floorvote.apply(g0, meta, votes, column, _cams())
    at = lambda x, z: g[int(z / CELL), int(x / CELL)]
    # open floor the walks looked at, away from where anyone stood, is free now
    assert at(3.5, 4.0) == FREE and at(1.5, 3.5) == FREE and at(4.2, 2.0) == FREE
    # under the table: floor plainly visible under its edge, kept by the table top above it
    tx = np.arange(int(TABLE[0] / CELL), int(TABLE[1] / CELL))
    tz = np.arange(int(TABLE[2] / CELL), int(TABLE[3] / CELL))
    assert (g[np.ix_(tz, tx)] == UNKNOWN).all()
    assert rec["keptByColumn"] > 0
    # behind the wall: nothing
    assert (g[:, int(WALL_X / CELL) + 1:] == UNKNOWN).all()
    # blocked stays blocked
    assert (g[g0 == BLOCKED] == BLOCKED).all()
    assert rec["freed"] > 300


@pytest.mark.parametrize("with_depth", [False, True])
def test_a_spilled_mask_is_stopped_by_the_first_surface_test(with_depth):
    """Pixels of the table top and the wall that a bad mask calls floor: their rays land on floor the table top and the
    wall hide. Neither the depth nor the points let them through; the floor itself gets through."""
    obstacles = None if with_depth else floorvote.Obstacles(_scene_points())
    took = np.zeros((3, 2))
    for C, R in _poses()[::3]:
        depth, what, height = _cast(R, C)
        for k in range(3):
            # the wall's bottom 10 cm is within the depth test's 5 % of the floor behind it: those votes land a few cm
            # behind the wall, in cells the walk cannot reach (apply's rule takes them back)
            v = floorvote.FloorView((what == k) & ((k != 2) | (height > 0.1)), K, R, C, depth if with_depth else None)
            P, z, rr, cc = floorvote.floor_hits(v, step=2)
            took[k] += floorvote.first_surface(v, P, z, rr, cc, obstacles).sum(), len(P)
    share = took[:, 0] / took[:, 1]
    assert took[:, 1].min() > 1000
    assert share[0] > 0.95 and share[1] < 0.02 and share[2] < 0.02


def test_depth_that_cannot_be_used_falls_back_to_the_points():
    C, R, depth, what = _rendered()[5]
    assert (what == 1).sum() > 100
    holed = np.where(np.arange(depth.shape[1])[None, :] < depth.shape[1] // 2, 0.0, depth)  # no depth on the left half
    for k, want in ((0, True), (1, False)):
        v = floorvote.FloorView(what == k, K, R, C, holed)
        P, z, rr, cc = floorvote.floor_hits(v, step=1)
        left = cc < depth.shape[1] // 2
        ok = floorvote.first_surface(v, P, z, rr, cc, floorvote.Obstacles(_scene_points()))
        none = floorvote.first_surface(v, P, z, rr, cc, None)
        if left.any():
            assert (ok[left].mean() > 0.9) == want and not none[left].any()


def test_without_depth_or_points_nothing_is_voted():
    votes = floorvote.cast(_views()[:5], LO, CELL, SHAPE, None)
    assert votes["kept"] == 0 and votes["votes"].sum() == 0


def test_a_floor_ray_lands_where_the_pixel_looks():
    C = np.array([1.0, 1.5, 1.0])
    R = _look(C, 0.0, np.arctan2(1.5, 2.0))      # the optical axis meets the floor 2 m ahead
    m = np.zeros((120, 160), bool)
    m[59:61, 79:81] = True
    P, z, rr, cc = floorvote.floor_hits(floorvote.FloorView(m, K, R, C), step=1)
    assert np.allclose(P.mean(0), [1.0, 0.0, 3.0], atol=0.02) and np.allclose(z, 2.5, atol=0.03)


# ------------------------------------------------------------------ inside a job: the two rooms of test_nav

def _footage(ctx, every):
    """data/images for the views the pass reads: the floor white, everything else grey, as a stand-in for the photos
    and for SAM 3 (the masker reads the white)."""
    from plypipe import dense
    from synth import cast_depth, nav_boxes
    img = ctx.data_dir / "images"
    img.mkdir(parents=True, exist_ok=True)
    for v in dense.training_views(ctx.data_dir, 30, every, 0.5):         # the size the pass reads them at
        depth, _ = cast_depth(nav_boxes(), v.K, v.R, v.t, v.width, v.height)
        u, w = np.meshgrid(np.arange(v.width) + 0.5, np.arange(v.height) + 0.5)
        d = np.stack([(u - v.K[0, 2]) / v.K[0, 0], (w - v.K[1, 2]) / v.K[1, 1], np.ones_like(u)], -1) @ v.R
        y = v.center[1] + np.where(np.isfinite(depth), depth, 0) * d[..., 1]
        floor = np.isfinite(depth) & (np.abs(y) < 0.02)
        cv2.imwrite(str(img / v.name), np.where(floor, 255, 90).astype(np.uint8)[..., None].repeat(3, -1))


@pytest.mark.parametrize("rendered", [True, False])
def test_the_pass_frees_the_rooms_floor_and_keeps_the_partition_and_the_table(tmp_path, monkeypatch, rendered):
    """The sparse grid of a plain floor is the walked corridor (test_nav). With floor masks the rooms' floor is free;
    the plain partition (no point on it) stays shut with the rendered depth, and the table either way."""
    import json
    from plypipe import dense
    from test_nav import NAV_TABLE, job, ray_cast, standable_in, standable_in_partition
    ctx = job(tmp_path, floor_points=200)
    every = 3
    _footage(ctx, every)
    before = cv2.imread(str(tmp_path / "occupancy.png"), cv2.IMREAD_GRAYSCALE)
    meta0 = json.loads((tmp_path / "occupancy.json").read_text())
    monkeypatch.setattr(dense, "render_views", ray_cast if rendered else (lambda *a, **k: None))
    rec = floorvote.run(ctx, tmp_path / "scene_clean.ply", every=every, masker=lambda rgb: rgb.mean(-1) > 200)
    grid = cv2.imread(str(tmp_path / "occupancy.png"), cv2.IMREAD_GRAYSCALE)
    meta = json.loads((tmp_path / "occupancy.json").read_text())
    assert rec["used"] and meta["floorVote"]["firstSurfaceBy"] == ("depth" if rendered else "points")
    assert (grid[before == BLOCKED] == BLOCKED).all() and (grid[before == FREE] == FREE).all()
    assert meta["walk"]["cameras"] == 1.0 and meta["walk"]["standableM2"] > meta0["walk"]["standableM2"] + 2
    x0, z0, x1, z1, _ = NAV_TABLE
    assert standable_in(grid, meta, x0, z0, x1, z1) == 0
    if rendered:
        assert standable_in_partition(grid, meta) == 0 and rec["keptByDepth"] > 0
