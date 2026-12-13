# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""floorvote: free floor the footage saw, for the walking grid's unknown cells.

A cell the solve found no points on and the depth decided nothing about is unknown, and the viewer blocks it: an aisle
between benches that nobody walked down stays shut although every frame shows its floor. The floor is a plane at y = 0
fitted to within a centimetre (the align stage), so a pixel that shows floor lands on one spot of it with no depth
model at all: the ray through the pixel meets y = 0. What is missing is which pixels show floor. SAM 3, prompted
"floor", says that (plypipe.people's model and detector, so no second copy of the weights is loaded); any other mask
source works the same way (`masks`).

Per view, a floor pixel becomes a vote for the cell its ray lands in when

    looking down      the ray meets y = 0 within `max_range` m (on the floor plan) of the camera
    first surface     nothing stands in front of that floor point along the ray: with the splat's rendered depth for
                      the view, the depth there is not nearer than the floor point (by 5 % or 5 cm); without usable depth, no obstacle
                      point (stands of furniture, walls, anything 5 cm above the floor) lies in a 5 cm voxel the ray
                      crosses before it. A mask that spills onto a table top fails this: the table top is nearer.

A view votes once per cell. A cell is seen floor with `min_views` votes from at least `min_dirs` of 8 directions round
it, so one view's mask spilling over an edge frees nothing.

Seen floor only ever turns UNKNOWN into FREE: a blocked cell stays blocked whatever the masks say. And it needs an empty
column: a cell with any obstacle evidence between 0.2 m and 1.8 m above it (`column`, the points that block cells, at
any count; or a surface in that band in the rendered depth of 2 views: a plain wall the solve has no point on, whose
cells the floor at its foot lands in) stays as it was. That is the trap this rule closes: the floor under a bench is plainly visible from a
camera at 1.45 m (from 3 m away, a ray passes under a 0.45 m seat edge over the floor 0.9 m beyond it) and is the first
surface along that ray, from many views, so neither the depth test nor view diversity stops it; the seat above it does.
Free space the walk cannot reach goes back to unknown (the occupancy stage's rule), and so does floor seen through a
window or a door onto ground outside.

    votes = cast(views, lo, cell, shape)                       # views: FloorView(mask, K, R, C, depth=None)
    grid, rec = apply(grid, meta, votes, column, cams)         # rec goes into occupancy.json as "floorVote"

`run` does the whole pass inside a job (export, behind --floor-vote): SAM 3 on every `every`-th training view at
`scale` of the photo, the rendered depth when a GPU renders it (plypipe.dense), else the confirmed points
(dense_points.npz) or the sparse points for the first-surface test.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from plypipe.stages.occupancy import BLOCKED, FREE, UNKNOWN, _cells, _forget_unreached, fill_holes, walked_corridor

BAND = (0.2, 1.8)
MIN_VIEWS = 3
MIN_DIRS = 2
MAX_RANGE = 8.0
VOXEL = 0.05


@dataclass
class FloorView:
    """One view: floor mask (H x W bool), intrinsics K at the mask's size, R scene->camera (x right, y down, z forward),
    camera centre C in the scene frame, and the rendered z-depth (H x W) when there is one."""
    mask: np.ndarray
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray
    depth: np.ndarray | None = None
    name: str = ""


def floor_hits(v: FloorView, step: int = 4, max_range: float = MAX_RANGE):
    """(floor points (N x 3), their camera z-depth, pixel rows, pixel cols) of the mask's pixels whose ray meets y = 0
    within `max_range` m of the camera on the floor plan, every `step`-th pixel."""
    H, W = v.mask.shape
    rr, cc = np.nonzero(v.mask[::step, ::step])
    rr, cc = rr * step, cc * step
    if not len(rr):
        return np.zeros((0, 3)), np.zeros(0), rr, cc
    pix = np.stack([cc + 0.5, rr + 0.5, np.ones(len(rr))])
    d_cam = np.linalg.solve(v.K, pix)                      # z = 1 in the camera
    d = (v.R.T @ d_cam).T                                  # scene-frame direction, |z_cam| = 1
    C = np.asarray(v.C, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -C[1] / d[:, 1]
    P = C + t[:, None] * d
    ok = (d[:, 1] < -1e-6) & (t > 0) & (np.hypot(P[:, 0] - C[0], P[:, 2] - C[2]) <= max_range)
    return P[ok], t[ok], rr[ok], cc[ok]                   # t is the camera z-depth (d has z_cam = 1)


class Obstacles:
    """5 cm voxels holding any point 5 cm or more above the floor: what a floor ray must not cross before it lands."""

    def __init__(self, points: np.ndarray, voxel: float = VOXEL, above: float = 0.05):
        p = np.asarray(points, float).reshape(-1, 3)
        p = p[p[:, 1] >= above]
        self.voxel = voxel
        self.keys = np.unique(self._key(np.floor(p / voxel).astype(np.int64))) if len(p) else np.zeros(0, np.int64)

    @staticmethod
    def _key(ijk):
        ijk = ijk + (1 << 20)
        return (ijk[..., 0] << 42) | (ijk[..., 1] << 21) | ijk[..., 2]

    def blocked(self, C: np.ndarray, P: np.ndarray, stop: float = 0.1, chunk: int = 20000) -> np.ndarray:
        """For each floor point P, whether a voxel with an obstacle lies on the segment from C to `stop` m before P."""
        out = np.zeros(len(P), bool)
        if not len(self.keys) or not len(P):
            return out
        C = np.asarray(C, float)
        for s in range(0, len(P), chunk):
            q = P[s:s + chunk]
            L = np.linalg.norm(q - C, axis=1)
            n = int(np.ceil(L.max() / (self.voxel * 0.5))) + 1
            f = np.linspace(0, 1, n)[None, :, None]
            end = np.clip((L - stop) / np.maximum(L, 1e-9), 0, 1)[:, None, None]
            pts = C + (q - C)[:, None, :] * f * end           # samples from the camera to `stop` short of the floor
            k = self._key(np.floor(pts / self.voxel).astype(np.int64))
            i = np.searchsorted(self.keys, k).clip(0, len(self.keys) - 1)
            out[s:s + chunk] = (self.keys[i] == k).any(axis=1)
        return out


def first_surface(v: FloorView, P: np.ndarray, z: np.ndarray, rr: np.ndarray, cc: np.ndarray,
                  obstacles: Obstacles | None, rel: float = 0.05, abs_m: float = 0.05) -> np.ndarray:
    """Whether each floor point is the first surface on its ray: the rendered depth there is not nearer than the floor
    point, or, where there is no usable depth (none rendered, or 0: thin alpha, a silhouette), no obstacle voxel lies in
    front of it. With neither, nothing is accepted."""
    ok = np.zeros(len(P), bool)
    known = np.zeros(len(P), bool)
    if v.depth is not None:
        dz = np.asarray(v.depth, float)[rr, cc]
        known = np.isfinite(dz) & (dz > 0)
        ok[known] = dz[known] >= z[known] - np.maximum(rel * z[known], abs_m)
    rest = ~known
    if obstacles is not None and rest.any():
        ok[rest] = ~obstacles.blocked(v.C, P[rest])
    return ok


def cast(views, lo: np.ndarray, cell: float, shape: tuple[int, int], obstacles: Obstacles | None = None, step: int = 4,
         max_range: float = MAX_RANGE) -> dict:
    """Per cell, how many views saw floor there (once per view) and in how many of 8 directions round the cell."""
    H, W = shape
    votes = np.zeros(H * W, np.int32)
    band = np.zeros(H * W, np.int32)                      # views whose depth put a surface 0.2-1.8 m above the cell
    dirs = np.zeros(H * W, np.uint8)                      # bit k: a view from direction k voted
    n_views = n_hits = n_kept = 0
    for v in views:
        n_views += 1
        if v.depth is not None:
            B = depth_band(v, step, max_range)
            if len(B):
                r, c, _ = _cells(B, lo, cell, shape)
                band[np.unique(r * W + c)] += 1
        P, z, rr, cc = floor_hits(v, step, max_range)
        n_hits += len(P)
        if not len(P):
            continue
        ok = first_surface(v, P, z, rr, cc, obstacles)
        P = P[ok]
        n_kept += len(P)
        r, c, _ = _cells(P, lo, cell, shape)
        flat = np.unique(r * W + c)
        votes[flat] += 1
        cx, cz = lo[0] + (flat % W + 0.5) * cell, lo[1] + (flat // W + 0.5) * cell
        k = (np.floor((np.arctan2(v.C[2] - cz, v.C[0] - cx) + np.pi) / (np.pi / 4)).astype(int)) % 8
        dirs[flat] |= (1 << k).astype(np.uint8)
    n_dirs = np.unpackbits(dirs[:, None], axis=1).sum(axis=1)
    return {"votes": votes.reshape(H, W), "dirs": n_dirs.reshape(H, W), "band": band.reshape(H, W), "views": n_views,
            "hits": n_hits, "kept": n_kept}


def depth_band(v: FloorView, step: int = 4, max_range: float = MAX_RANGE, band=BAND) -> np.ndarray:
    """The points of the view's usable depth (> 0) that lie between band[0] and band[1] above the floor, within
    `max_range` m on the floor plan: a wall the solve has no point on is in the depth, and its cells must not be freed
    by the floor at its foot."""
    D = np.asarray(v.depth, float)[::step, ::step]
    rr, cc = np.nonzero(np.isfinite(D) & (D > 0))
    if not len(rr):
        return np.zeros((0, 3))
    pix = np.stack([cc * step + 0.5, rr * step + 0.5, np.ones(len(rr))])
    P = np.asarray(v.C, float) + D[rr, cc][:, None] * (v.R.T @ np.linalg.solve(v.K, pix)).T
    ok = (P[:, 1] >= band[0]) & (P[:, 1] <= band[1]) & (np.hypot(P[:, 0] - v.C[0], P[:, 2] - v.C[2]) <= max_range)
    return P[ok]


def column_evidence(points: np.ndarray, lo: np.ndarray, cell: float, shape: tuple[int, int], band=BAND) -> np.ndarray:
    """Per cell, how many points lie between band[0] and band[1] above it."""
    p = np.asarray(points, float).reshape(-1, 3)
    p = p[(p[:, 1] >= band[0]) & (p[:, 1] <= band[1])]
    out = np.zeros(shape, np.int32)
    if len(p):
        r, c, _ = _cells(p, lo, cell, shape)
        np.add.at(out, (r, c), 1)
    return out


def apply(grid: np.ndarray, meta: dict, votes: dict, column: np.ndarray, cams: np.ndarray | None = None,
          min_views: int = MIN_VIEWS, min_dirs: int = MIN_DIRS, min_band: int = 2, hole_m2: float = 0.25) -> tuple[np.ndarray, dict]:
    """The grid with seen floor added (module docstring) and the record of what changed."""
    g = grid.copy()
    seen = (votes["votes"] >= min_views) & (votes["dirs"] >= min_dirs)
    veto = (column > 0) | (votes.get("band", 0) >= min_band)
    take = seen & (g == UNKNOWN) & ~veto
    g[take] = FREE
    cell = float(meta["cellSize"])
    lo = np.asarray(meta["origin"], float)
    if cams is not None and len(cams):
        walked, _ = walked_corridor(np.asarray(cams, float), lo, cell, g.shape, float(meta.get("walkedRadius", 0.3)))
        before = int((g == FREE).sum())
        _forget_unreached(g, walked)
        unreached = before - int((g == FREE).sum())
    else:
        unreached = 0
    filled = fill_holes(g, max(1, int(hole_m2 / (cell * cell))), veto=veto)
    rec = {"views": votes["views"], "floorPixels": int(votes["hits"]), "firstSurface": int(votes["kept"]),
           "minViews": min_views, "minDirs": min_dirs, "seenCells": int(seen.sum()),
           "freed": int(((g == FREE) & (grid == UNKNOWN)).sum()), "keptByColumn": int((seen & (grid == UNKNOWN) & veto).sum()),
           "keptByDepth": int((seen & (grid == UNKNOWN) & (column == 0) & veto).sum()),
           "seenOnBlocked": int((seen & (grid == BLOCKED)).sum()), "unreached": unreached, "holesFilled": filled}
    return g, rec


# ---------------------------------------------------------------- inside a job (GPU)

def sam3_floor(model=None, proc=None, torch=None, threshold: float = 0.4, prompts: tuple[str, ...] = ("floor",)):
    """rgb (H x W x 3) -> floor mask, from SAM 3 with the text prompt "floor" (plypipe.people's loader and detector).
    Pass an already loaded (model, proc, torch) to share it with another pass."""
    from plypipe import people
    if model is None:
        model, proc, torch = people.load_sam3()
    return people.sam3_detector(model, proc, torch, threshold=threshold, prompts=prompts)


def run(ctx, ply: Path | None = None, every: int = 3, scale: float = 0.5, masker=None) -> dict:
    """The floor vote over the job's grid (occupancy.png / .json in ctx.out), written back in place. `masker`: rgb ->
    floor mask (default SAM 3). Depth from the splat in `ply` when a GPU renders it; else the confirmed points or the
    sparse points stand in front of floor rays."""
    from plypipe import colmap_txt, dense, walkcheck
    t0 = time.time()
    meta = json.loads((ctx.out / "occupancy.json").read_text())
    grid = cv2.imread(str(ctx.out / meta.get("image", "occupancy.png")), cv2.IMREAD_GRAYSCALE)
    lo, cell = np.asarray(meta["origin"], float), float(meta["cellSize"])
    views = dense.training_views(ctx.data_dir, 30, every, scale)
    if not views:
        return {"used": False, "why": "no PINHOLE training views"}
    masker = masker or sam3_floor()                        # raises without a GPU: nothing is changed
    model = colmap_txt.read_model(ctx.data_dir / "sparse" / "0")
    good = (model.track_len >= 3) & (model.error < 2.0)
    pts = model.xyz[good]
    dp = ctx.out / dense.FILE
    if dp.exists():
        pts = np.vstack([pts, np.load(dp)["points"].astype(float)])
    column = column_evidence(pts, lo, cell, grid.shape)
    rendered = dense.render_views(ply, views) if ply is not None else None
    obstacles = Obstacles(pts)                             # where the rendered depth is not usable, or there is none
    images = ctx.data_dir / "images"

    def floor_views():
        for v in (rendered if rendered is not None else views):
            bgr = cv2.imread(str(images / v.name))
            if bgr is None:
                continue
            rgb = cv2.resize(bgr, (v.width, v.height), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
            m = np.asarray(masker(rgb), bool)
            depth = None if v.depth is None else dense._np(dense.usable_depth(v))
            yield FloorView(m, v.K, v.R, -v.R.T @ v.t, depth, v.name)

    votes = cast(floor_views(), lo, cell, grid.shape, obstacles)
    centers, _, _ = model.cameras()
    new, rec = apply(grid, meta, votes, column, centers)
    scene = json.loads((ctx.out / "scene.json").read_text()) if (ctx.out / "scene.json").exists() else {}
    sp = (scene.get("spawn") or {}).get("position") or centers[0]
    walk = walkcheck.check(new, meta, (sp[0], sp[2]), centers[:, [0, 2]])
    rec.update(firstSurfaceBy="depth" if rendered is not None else "points", every=every, scale=scale, seconds=round(time.time() - t0, 1))
    if (walk["cameras"] or 0) < (meta.get("walk", {}).get("cameras") or 0):
        rec.update(used=False, why=f"fewer capture positions walkable: {walk['cameras']}")
        return rec
    cv2.imwrite(str(ctx.out / meta.get("image", "occupancy.png")), new)
    meta.update(floorVote=rec, walk=walk, stats={"free": int((new == FREE).sum()), "blocked": int((new == BLOCKED).sum()),
                                                  "unknown": int((new == UNKNOWN).sum())})
    (ctx.out / "occupancy.json").write_text(json.dumps(meta, indent=2))
    return {**rec, "used": True, "walk": walk}
