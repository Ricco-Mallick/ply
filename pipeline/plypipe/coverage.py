"""Coverage map: which walls did the camera never see head-on?

Runs on CPU after the solve and the occupancy grid, before training, so a gap can be re-filmed while the operator is
still on site. Training cannot invent a wall nobody filmed, and hole-patching cannot tell a large unfilmed wall from a
doorway (laser-scored bench): the fix is to film it, and this says where.

    edge cell   a blocked or unknown cell of the occupancy grid next to a free one: the face of a wall, a piece of
                furniture, or the open edge of what was walked (unknown)
    view        a solved camera that has the cell's face in its picture at 0.6, 1.2 or 1.8 m, from within
                MAX_RANGE_M, at most MAX_INCIDENCE_DEG off the face's normal, with no blocked cell between them
    seen        VIEWS_SEEN views or more; thin: fewer; unseen: none

Unseen and thin edge cells are grouped into gaps (8-connected runs at least MIN_GAP_M long). Each gap carries where
to stand and which way to face to film it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from plypipe import colmap_txt, geometry

FREE, BLOCKED, UNKNOWN = 255, 0, 127
HEIGHTS_M = (0.6, 1.2, 1.8)
MAX_RANGE_M = 5.0
MAX_INCIDENCE_DEG = 65.0
VIEWS_SEEN = 3
MIN_GAP_M = 0.6
FOV_MARGIN = 0.9          # a point at the very edge of the picture is not seen well
STAND_BACK_M = 1.5
SIGHT_BAND_M = (1.3, 2.2)   # above tables and chair backs, below most ceilings
SIGHT_MIN_PTS = 2


def edge_cells(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, cols, normals) of the non-free cells with a free 4-neighbour; normals point into the free side (x, z)."""
    H, W = grid.shape
    free = grid == FREE
    n = np.zeros((H, W, 2))
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = np.zeros_like(free)
        rs, re = max(dr, 0), H + min(dr, 0)
        cs, ce = max(dc, 0), W + min(dc, 0)
        nb[rs - dr:re - dr, cs - dc:ce - dc] = free[rs:re, cs:ce]  # nb[r, c] = free[r + dr, c + dc]
        n[nb, 0] += dc
        n[nb, 1] += dr
    edge = ~free & (np.abs(n).sum(-1) > 0)
    r, c = np.nonzero(edge)
    nv = n[r, c]
    nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-9)
    return r, c, nv


def _blocked_between(grid: np.ndarray, lo: np.ndarray, cell: float, cam_xz: np.ndarray, pts_xz: np.ndarray) -> np.ndarray:
    """For one camera and many points: does the floor-plan line from the camera stop at a blocked cell before the point?
    The last 0.15 m before the point is not tested (the point's own cell is blocked)."""
    H, W = grid.shape
    d = pts_xz - cam_xz
    L = np.linalg.norm(d, axis=1)
    n = int(np.ceil(L.max() / (cell * 0.5))) + 1 if len(L) else 1
    s = np.linspace(0.0, 1.0, n)[None, :]
    stop = np.clip(1.0 - 0.15 / np.maximum(L, 1e-6), 0.0, 1.0)[:, None]
    p = cam_xz[None, None, :] + (s * stop)[..., None] * d[:, None, :]
    c = np.clip(((p[..., 0] - lo[0]) / cell).astype(int), 0, W - 1)
    r = np.clip(((p[..., 1] - lo[1]) / cell).astype(int), 0, H - 1)
    return (grid[r, c] == BLOCKED).any(axis=1)


def sight_grid(model: colmap_txt.Model, meta: dict, shape: tuple[int, int], floor_y: float = 0.0) -> np.ndarray:
    """What blocks a sight line at eye height: cells with SIGHT_MIN_PTS solve points between SIGHT_BAND_M above the
    floor, isolated cells dropped. Not the occupancy grid: its blocked band starts at 0.2 m, and a camera at 1.45 m
    sees over a table to the wall behind it (bench: with the occupancy grid, about half of a classroom's walls had < 3 views;
    without any sight test, 9 %)."""
    import cv2
    cell = float(meta["cellSize"])
    lo = np.asarray(meta["origin"], float)
    H, W = shape
    y = model.xyz[:, 1] - floor_y
    p = model.xyz[(y > SIGHT_BAND_M[0]) & (y < SIGHT_BAND_M[1])]
    n = np.zeros((H, W), np.int32)
    c = ((p[:, 0] - lo[0]) / cell).astype(int)
    r = ((p[:, 2] - lo[1]) / cell).astype(int)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    np.add.at(n, (r[ok], c[ok]), 1)
    solid = (n >= SIGHT_MIN_PTS).astype(np.uint8)
    nb = cv2.filter2D(solid, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - solid
    solid[nb == 0] = 0
    return np.where(solid > 0, BLOCKED, FREE).astype(np.uint8)


def count_views(grid: np.ndarray, meta: dict, model: colmap_txt.Model, floor_y: float = 0.0) -> tuple[np.ndarray, ...]:
    """(rows, cols, normals, views) for every edge cell (module docstring)."""
    cell = float(meta["cellSize"])
    lo = np.asarray(meta["origin"], float)
    sight = sight_grid(model, meta, grid.shape, floor_y)
    r, c, nv = edge_cells(grid)
    xz = np.stack([lo[0] + (c + 0.5) * cell, lo[1] + (r + 0.5) * cell], 1)
    cam = [ln.split() for ln in model.cameras_lines if ln and not ln.startswith("#")][0]
    w, h, f = float(cam[2]), float(cam[3]), float(cam[4])
    fy = float(cam[5]) if cam[1] in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE") else f
    tx, ty = FOV_MARGIN * w / 2 / f, FOV_MARGIN * h / 2 / fy
    views = np.zeros(len(r), np.int32)
    cos_max = np.cos(np.radians(MAX_INCIDENCE_DEG))
    for im in model.images:
        R = geometry.quat_to_mat(np.asarray(im.qvec))
        t = np.asarray(im.tvec)
        C = -R.T @ t
        to_cam = C[[0, 2]] - xz
        dist = np.linalg.norm(to_cam, axis=1)
        cand = (dist < MAX_RANGE_M) & (dist > 0.3) & ((to_cam * nv).sum(1) > cos_max * dist)
        if not cand.any():
            continue
        idx = np.flatnonzero(cand)
        inview = np.zeros(len(idx), bool)
        for y in HEIGHTS_M:
            P = np.c_[xz[idx, 0], np.full(len(idx), floor_y + y), xz[idx, 1]]
            X = P @ R.T + t
            z = X[:, 2]
            inview |= (z > 0.3) & (np.abs(X[:, 0]) < tx * z) & (np.abs(X[:, 1]) < ty * z)
        idx = idx[inview]
        if not len(idx):
            continue
        clear = ~_blocked_between(sight, lo, cell, C[[0, 2]], xz[idx])
        views[idx[clear]] += 1
    return r, c, nv, views


def gaps(grid: np.ndarray, meta: dict, r: np.ndarray, c: np.ndarray, nv: np.ndarray, views: np.ndarray) -> list[dict]:
    """Runs of edge cells with fewer than VIEWS_SEEN views, one wall face each, longest first. Length is the run's
    end-to-end extent, not its cell count (a jagged edge has more cells than metres)."""
    import cv2
    cell = float(meta["cellSize"])
    lo = np.asarray(meta["origin"], float)
    weak = views < VIEWS_SEEN
    at = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(r, c))}
    free_r, free_c = np.nonzero(grid == FREE)
    free_xz = np.stack([lo[0] + (free_c + 0.5) * cell, lo[1] + (free_r + 0.5) * cell], 1)
    # one gap per wall face: cells are grouped only with neighbours facing the same quarter (a weak corner would
    # otherwise join two walls into one bent gap whose centre and facing direction mean nothing)
    quarter = np.round(np.arctan2(nv[:, 1], nv[:, 0]) / (np.pi / 2)).astype(int) % 4
    out = []
    for q in range(4):
        sel = weak & (quarter == q)
        if not sel.any():
            continue
        mask = np.zeros(grid.shape, np.uint8)
        mask[r[sel], c[sel]] = 1
        n, lab = cv2.connectedComponents(mask, connectivity=8)
        for k in range(1, n):
            rr, cc = np.nonzero(lab == k)
            ids = np.array([at[(int(a), int(b))] for a, b in zip(rr, cc)])
            xz = np.stack([lo[0] + (cc + 0.5) * cell, lo[1] + (rr + 0.5) * cell], 1)
            span = np.ptp(xz, axis=0)
            length = max(float(np.hypot(*span)), cell) if len(ids) > 1 else cell
            if length < MIN_GAP_M:
                continue
            centre = xz.mean(0)
            normal = nv[ids].mean(0)
            normal /= max(np.linalg.norm(normal), 1e-9)
            want = centre + normal * STAND_BACK_M
            stand = free_xz[np.argmin(np.linalg.norm(free_xz - want, axis=1))] if len(free_xz) else want
            face = centre - stand
            along = np.array([-normal[1], normal[0]])          # along the wall face
            u = (xz - centre) @ along
            ends = [centre + along * (u.min() - cell / 2), centre + along * (u.max() + cell / 2)]
            out.append({"centre": [round(float(centre[0]), 2), round(float(centre[1]), 2)], "lengthM": round(length, 2),
                        "ends": [[round(float(e[0]), 2), round(float(e[1]), 2)] for e in ends],
                        "normal": [round(float(normal[0]), 3), round(float(normal[1]), 3)],
                        "views": int(views[ids].sum()), "unseenShare": round(float(np.mean(views[ids] == 0)), 2),
                        "openEdgeShare": round(float(np.mean(grid[rr, cc] == UNKNOWN)), 2),
                        "standAt": [round(float(stand[0]), 2), round(float(stand[1]), 2)],
                        "faceYawDeg": round(float(np.degrees(np.arctan2(face[0], face[1]))), 1),
                        "cells": [[int(a), int(b)] for a, b in zip(rr, cc)]})
    out.sort(key=lambda g: -g["lengthM"])
    return out


def draw(grid: np.ndarray, meta: dict, r, c, views, found: list[dict], cams_xz: np.ndarray, px: int = 4) -> np.ndarray:
    """Top view: the grid in grey, edge cells green (seen) / amber (thin) / red (unseen), the walk in blue, and
    a numbered arrow per gap from where to stand toward the gap."""
    import cv2
    cell = float(meta["cellSize"])
    lo = np.asarray(meta["origin"], float)
    base = np.where(grid == FREE, 235, np.where(grid == BLOCKED, 70, 150)).astype(np.uint8)
    img = cv2.cvtColor(cv2.resize(base, None, fx=px, fy=px, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    col = np.where(views[:, None] >= VIEWS_SEEN, [80, 170, 60], np.where(views[:, None] > 0, [0, 170, 255], [40, 40, 220]))
    for (a, b), k in zip(zip(r, c), col):
        img[a * px:(a + 1) * px, b * px:(b + 1) * px] = k
    to_px = lambda p: (int((p[0] - lo[0]) / cell * px), int((p[1] - lo[1]) / cell * px))
    for p, q in zip(cams_xz[:-1], cams_xz[1:]):
        if np.linalg.norm(p - q) < 0.75:
            cv2.line(img, to_px(p), to_px(q), (200, 120, 30), 1, cv2.LINE_AA)
    for i, g in enumerate(found[:9]):
        a, b = to_px(g["standAt"]), to_px(g["centre"])
        cv2.arrowedLine(img, a, b, (20, 20, 160), 2, cv2.LINE_AA, tipLength=0.2)
        cv2.putText(img, str(i + 1), (a[0] + 4, a[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (a[0] + 4, a[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def run(grid: np.ndarray, meta: dict, model: colmap_txt.Model, out_dir: Path | None = None, floor_y: float = 0.0,
        name: str = "coverage") -> dict:
    """Count views, find the gaps, and (with out_dir) write coverage.png and coverage.json. Returns the summary."""
    r, c, nv, views = count_views(grid, meta, model, floor_y)
    found = gaps(grid, meta, r, c, nv, views)
    cell = float(meta["cellSize"])
    blocked = grid[r, c] == BLOCKED
    summary = {"version": 1, "edgeM": round(len(r) * cell, 1),
               "wallSeenShare": round(float(np.mean(views[blocked] >= VIEWS_SEEN)) if blocked.any() else 0.0, 3),
               "wallUnseenShare": round(float(np.mean(views[blocked] == 0)) if blocked.any() else 0.0, 3),
               "gaps": [{k: v for k, v in g.items() if k != "cells"} for g in found],
               "rule": {"viewsSeen": VIEWS_SEEN, "maxRangeM": MAX_RANGE_M, "maxIncidenceDeg": MAX_INCIDENCE_DEG,
                        "heightsM": list(HEIGHTS_M), "minGapM": MIN_GAP_M}}
    if out_dir is not None:
        import cv2
        cams = np.array([-geometry.quat_to_mat(np.asarray(im.qvec)).T @ np.asarray(im.tvec)
                         for im in sorted(model.images, key=lambda im: im.name)])
        cv2.imwrite(str(Path(out_dir) / f"{name}.png"), draw(grid, meta, r, c, views, found, cams[:, [0, 2]]))
        (Path(out_dir) / f"{name}.json").write_text(json.dumps({**summary, "image": f"{name}.png"}, indent=2))
    return summary
