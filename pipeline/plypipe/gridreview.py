# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""gridreview: where the walking grid refuses floor the walk went over, the frames that saw each such spot, and edits.

The person who filmed a twin walked every step between two consecutive frames, so the viewer's walker (a circle of
0.22 m, app/src/walk/walker.ts) must fit all along the walk. Where it does not, the grid is wrong or the passage is
narrower than the walker, and only the footage can tell which. `find` lists those spots and draws, for each, the grid
around it and the frames that saw it; a person (or Claude reading the cards) decides; `apply` writes the decisions into
occupancy.png / occupancy.json and checks the grid again.

    python -m plypipe.gridreview find  <twin folder> [--model DIR] [--images DIR] [--out DIR]
    python -m plypipe.gridreview apply <twin folder> <edits.json> [--out DIR]

The twin folder holds occupancy.json / .png and scene.json, and the frames' positions in one of: data/sparse/0 (a job
folder, scene frame), live-sparse.json, or scene.json's cameraPath. `--model` is a COLMAP text model to project the spots
into the frames: data/sparse/0 of the job (already in the scene frame) or the solve's own dense/sparse_txt, which is moved
into the scene frame with scene.json's `transform`. `--images` are its undistorted photos (dense/images).

What is checked (`check`), and what a finished grid should read:

    steps       walked steps (consecutive frames, cut where the walk jumps as plypipe.stages.occupancy.path_segments
                cuts it) along which the walker does not fit everywhere, sampled every 5 cm: 0
    outside     frames outside the grid: 0
    stranded    frames whose nearest spot the walker fits lies in a pocket under 3 m2 it cannot leave
                (app/src/lab/places.ts POCKET_M2): 0
    pairs       of a sample of frame pairs, how many have no walker route or one over 1.2x the way along the walk (the
                frames joined in capture order and wherever two passes come within 0.3 m): 0

Each spot has a kind (`kinds`), most harmful first: "cut" (the walker has no route past it), "strand" (a frame there is
outside the grid or stranded in a pocket, so no route reaches it), "detour" (the route round is over 1.2x the walk),
"graze" (the walker's rim touches a cell where the person walked but it goes round at no cost: routes are fine). On the
classroom block's shipped grid: 1 cut, 1 strand, 29 grazes; on its depth grid 1, 1 and 35; none on either rebuilt
with this branch. Each card shows the frames that saw the spot, those with a point of the solve on the line to it last.

The walker route here is the shortest over cells whose centre is at least the walker's radius plus half a cell from
anything not free (the viewer's LEAST clearance, places.ts); the viewer's own route is at most 1.2x that.

Edits (edits.json): {"edits": [{"action": "free" | "block" | "unknown", one of "cells": [[row, col], ...],
"rect": [x0, z0, x1, z1], "circle": [x, z, r], "path": [[x, z], ...] with "width": metres, and "note"}]}. `find`
writes one per spot with action "free" over the cells that keep the walker off the walk there, and "decide": "?":
set "decide" to "yes" to apply it or "no" to leave the spot as it is. Every applied edit is recorded in
occupancy.json under "edits"; the grid before the first edit is kept as occupancy.orig.png.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from plypipe import walkcheck
from plypipe.stages.occupancy import BLOCKED, FREE, UNKNOWN, path_segments

R = walkcheck.RADIUS
DETOUR = 1.2
POCKET_M2 = 3.0
VALUES = {"free": FREE, "block": BLOCKED, "blocked": BLOCKED, "unknown": UNKNOWN}


# ---------------------------------------------------------------- inputs

def read_poses(model_dir: Path, T: np.ndarray | None = None) -> tuple[dict, np.ndarray, tuple[int, int]]:
    """{image name: (R scene->camera, centre)} of a COLMAP text model, K and (width, height) of its PINHOLE camera.
    Reads images.txt a line pair at a time and skips the 2D points, so a 300 MB file takes a few seconds. `T` (4x4
    similarity, scene.json's `transform`) moves a model that is not in the scene frame into it."""
    from plypipe.geometry import quat_to_mat
    cam = [ln.split() for ln in (Path(model_dir) / "cameras.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")][0]
    if cam[1] not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(f"{model_dir}: camera model {cam[1]}; the spots are projected into undistorted PINHOLE frames")
    w, h = int(cam[2]), int(cam[3])
    f = list(map(float, cam[4:]))
    K = np.array([[f[0], 0, f[-2]], [0, f[1] if cam[1] == "PINHOLE" else f[0], f[-1]], [0, 0, 1]])
    s, Rs, t0 = 1.0, np.eye(3), np.zeros(3)
    if T is not None:
        T = np.asarray(T, float)
        s = float(np.cbrt(np.linalg.det(T[:3, :3])))
        Rs, t0 = T[:3, :3] / s, T[:3, 3]
    out = {}
    with open(Path(model_dir) / "images.txt") as fh:
        for ln in fh:
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split()
            next(fh, None)
            Rw = quat_to_mat(np.array(p[1:5], float))
            C = -Rw.T @ np.array(p[5:8], float)
            out[" ".join(p[9:])] = (Rw @ Rs.T, s * Rs @ C + t0)
    return out, K, (w, h)


def read_points(model_dir: Path, T: np.ndarray | None = None, min_track: int = 3, max_err: float = 2.0) -> np.ndarray:
    """Scene-frame points of a COLMAP text model seen by `min_track` frames at under `max_err` px (the points the
    occupancy stage counts), moved by `T` as in read_poses."""
    rows = []
    with open(Path(model_dir) / "points3D.txt") as fh:
        for ln in fh:
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split(maxsplit=8)
            if float(p[7]) < max_err and (len(ln.split()) - 8) // 2 >= min_track:
                rows.append((float(p[1]), float(p[2]), float(p[3])))
    X = np.array(rows, float).reshape(-1, 3)
    if T is not None:
        T = np.asarray(T, float)
        X = X @ T[:3, :3].T + T[:3, 3]
    return X


def load_twin(folder: Path) -> dict:
    """Grid, meta, spawn, frames (names and scene-frame centres in capture order), places and topview of a twin folder."""
    folder = Path(folder)
    scene = json.loads((folder / "scene.json").read_text()) if (folder / "scene.json").exists() else {}
    occ = scene.get("occupancy") or {"image": "occupancy.png", "meta": "occupancy.json"}
    meta = json.loads((folder / occ["meta"]).read_text())
    grid = cv2.imread(str(folder / occ["image"]), cv2.IMREAD_GRAYSCALE)
    names, cams = None, None
    live = folder / "live-sparse.json"
    if (folder / "data/sparse/0/images.txt").exists():
        poses, _, _ = read_poses(folder / "data/sparse/0")
        names = sorted(poses)
        cams = np.array([poses[n][1] for n in names])
    elif live.exists():
        fr = [f for f in json.loads(live.read_text())["frames"] if f.get("c")]
        names, cams = [f["frame"] for f in fr], np.array([f["c"] for f in fr], float)
    elif scene.get("cameraPath"):
        cams = np.asarray(scene["cameraPath"], float)
        names = [f"path{i:04d}" for i in range(len(cams))]
    sp = (scene.get("spawn") or {}).get("position") or (cams[0] if cams is not None else [0, 0, 0])
    places = []
    if (folder / "places.json").exists():
        places = [p for p in json.loads((folder / "places.json").read_text()).get("places", []) if p.get("p")]
    top = None
    tv = scene.get("topview")
    if tv and (folder / tv["image"]).exists():
        top = (cv2.imread(str(folder / tv["image"])), tv)
    return {"folder": folder, "scene": scene, "occ": occ, "grid": grid, "meta": meta, "spawn": (float(sp[0]), float(sp[2])),
            "names": names, "cams": cams, "places": places, "topview": top}


# ---------------------------------------------------------------- the walker on the grid

def fits(grid: np.ndarray, meta: dict, x: np.ndarray, z: np.ndarray, radius: float = R) -> np.ndarray:
    """The viewer's test (walk/scene.ts OccupancyGrid.clear): the centre and 8 points on the rim in free cells."""
    H, W = grid.shape
    cell, (ox, oz) = float(meta["cellSize"]), meta["origin"]
    bad = grid < 128

    def blocked(px, pz):
        i, j = np.floor((px - ox) / cell).astype(int), np.floor((pz - oz) / cell).astype(int)
        inside = (i >= 0) & (j >= 0) & (i < W) & (j < H)
        out = np.ones(px.shape, bool)
        out[inside] = bad[j[inside], i[inside]]
        return out

    x, z = np.asarray(x, float), np.asarray(z, float)
    ok = ~blocked(x, z)
    for k in range(8):
        a = k * np.pi / 4
        ok &= ~blocked(x + np.cos(a) * radius, z + np.sin(a) * radius)
    return ok


def walker_cells(grid: np.ndarray, meta: dict, radius: float = R) -> np.ndarray:
    """Cells whose centre is at least `radius` + half a cell from anything not free or the grid's edge (places.ts LEAST)."""
    cell = float(meta["cellSize"])
    pad = np.pad(grid == FREE, 1, constant_values=False)
    d = ndimage.distance_transform_edt(pad)[1:-1, 1:-1]
    return d >= radius / cell + 0.5


def walked_graph(cams: np.ndarray, link: float = 0.3):
    """Shortest distances along the walk: frames joined in capture order (cut at jumps) and within `link` m."""
    xz = cams[:, [0, 2]]
    n = len(xz)
    rows, cols, w = [], [], []
    start = 0
    for seg in path_segments(cams):
        idx = np.arange(start, start + len(seg))
        start += len(seg)
        rows += list(idx[:-1]); cols += list(idx[1:]); w += list(np.linalg.norm(np.diff(xz[idx], axis=0), axis=1))
    for a, b in cKDTree(xz).query_pairs(link):
        rows.append(a); cols.append(b); w.append(float(np.linalg.norm(xz[a] - xz[b])))
    rows, cols, w = np.array(rows), np.array(cols), np.array(w)
    return coo_matrix((np.r_[w, w] + 1e-9, (np.r_[rows, cols], np.r_[cols, rows])), shape=(n, n)).tocsr()


def cell_graph(ok: np.ndarray, cell: float):
    """8-connected graph of the cells in `ok` with no corner cutting, edge weights in metres; and each cell's node."""
    H, W = ok.shape
    okp = np.pad(ok, 1)
    idx = np.full((H + 2, W + 2), -1, np.int64)
    idx[1:-1, 1:-1][ok] = np.arange(int(ok.sum()))
    rows, cols, w = [], [], []
    for dj, di, c in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))):
        m = ok & okp[1 + dj:H + 1 + dj, 1 + di:W + 1 + di]
        if dj and di:
            m &= okp[1 + dj:H + 1 + dj, 1:-1] & okp[1:-1, 1 + di:W + 1 + di]
        jj, ii = np.nonzero(m)
        rows.append(idx[jj + 1, ii + 1]); cols.append(idx[jj + 1 + dj, ii + 1 + di]); w.append(np.full(len(jj), c * cell))
    rows, cols, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    n = int(ok.sum())
    return coo_matrix((np.r_[w, w], (np.r_[rows, cols], np.r_[cols, rows])), shape=(n, n)).tocsr(), idx[1:-1, 1:-1]


def check(grid: np.ndarray, meta: dict, cams: np.ndarray, pairs: int = 300, seed: int = 0, sample: float = 0.05) -> dict:
    """The acceptance numbers of the module docstring, and the refused samples of the walk (x, z, step index)."""
    H, W = grid.shape
    cell, (ox, oz) = float(meta["cellSize"]), meta["origin"]
    xz = cams[:, [0, 2]]
    inside = (xz[:, 0] >= ox) & (xz[:, 1] >= oz) & (xz[:, 0] < ox + W * cell) & (xz[:, 1] < oz + H * cell)
    # the walk, step by step
    refused, steps_bad, n_steps, start = [], set(), 0, 0
    for seg in path_segments(cams):
        idx = np.arange(start, start + len(seg))
        start += len(seg)
        for a, b in zip(idx[:-1], idx[1:]):
            n_steps += 1
            L = float(np.linalg.norm(xz[b] - xz[a]))
            t = np.linspace(0, 1, max(2, int(np.ceil(L / sample)) + 1))
            px, pz = xz[a, 0] + (xz[b, 0] - xz[a, 0]) * t, xz[a, 1] + (xz[b, 1] - xz[a, 1]) * t
            ok = fits(grid, meta, px, pz)
            if not ok.all():
                steps_bad.add(int(a))
                refused += [(float(x), float(z), int(a)) for x, z in zip(px[~ok], pz[~ok])]
    # where each frame's walker stands, and the area around it
    okc = walker_cells(grid, meta)
    lab, n = ndimage.label(okc)
    area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(n + 1)) * cell * cell
    jj, ii = np.nonzero(okc)
    tree = cKDTree(np.c_[ox + (ii + 0.5) * cell, oz + (jj + 0.5) * cell]) if len(jj) else None
    spot = np.full(len(xz), -1)
    if tree is not None:
        d, k = tree.query(xz, distance_upper_bound=1.0)
        hit = np.isfinite(d)
        spot[hit] = k[hit]
    comp = np.where(spot >= 0, lab[jj[np.maximum(spot, 0)], ii[np.maximum(spot, 0)]], 0)
    stranded = (comp == 0) | (area[comp] < POCKET_M2)
    # routes for the walker between frame pairs against the walk
    G, cidx = cell_graph(okc, cell)
    WG = walked_graph(cams)
    rng = np.random.default_rng(seed)
    src = rng.choice(len(xz), min(30, len(xz)), replace=False)
    over = unreach = done = 0
    worst = 0.0
    if tree is not None and pairs:
        dw = dijkstra(WG, indices=src)
        cell_of = np.where(spot >= 0, cidx[jj[np.maximum(spot, 0)], ii[np.maximum(spot, 0)]], -1)
        dg = dijkstra(G, indices=[int(cell_of[s]) for s in src if cell_of[s] >= 0])
        k = 0
        for r, s in enumerate(src):
            if cell_of[s] < 0:
                continue
            for t in rng.choice(len(xz), max(1, pairs // len(src)), replace=False):
                if np.linalg.norm(xz[s] - xz[t]) < 1.0 or not np.isfinite(dw[r, t]):
                    continue
                done += 1
                g = dg[k, cell_of[t]] if cell_of[t] >= 0 else np.inf
                if not np.isfinite(g):
                    unreach += 1
                elif g > DETOUR * dw[r, t] + 0.2:
                    over += 1
                if np.isfinite(g):
                    worst = max(worst, g / max(dw[r, t], 1e-6))
            k += 1
    return {"steps": len(steps_bad), "stepsTotal": n_steps, "outside": int((~inside).sum()), "stranded": int(stranded.sum()),
            "pairs": done, "pairsOver": over, "pairsUnreachable": unreach, "worstRatio": round(worst, 2),
            "frames": len(xz), "refused": refused, "strandedFrames": np.flatnonzero(stranded).tolist(),
            "outsideFrames": np.flatnonzero(~inside).tolist()}


# ---------------------------------------------------------------- spots and cards

def kinds(grid: np.ndarray, meta: dict, cams: np.ndarray, sp: list[dict], around: int = 5, stuck: set | None = None) -> None:
    """Each spot's "kind": the walker's shortest route between the frames `around` steps before and after the spot's
    steps, against the way the walk went between them. "cut": no route; "strand": a route, but a frame of the spot is
    outside the grid or stranded in a pocket (`stuck`, check's lists), so no route reaches where it was taken;
    "detour": over 1.2x the walk (+0.2 m); "graze": the walker goes round with no real detour (its rim touches a cell
    where the person walked; routes are fine). Sets "kind", "route" and "walked" (m) on each spot, most harmful first."""
    if not sp:
        return
    cell, (ox, oz) = float(meta["cellSize"]), meta["origin"]
    okc = walker_cells(grid, meta)
    G, cidx = cell_graph(okc, cell)
    jj, ii = np.nonzero(okc)
    tree = cKDTree(np.c_[ox + (ii + 0.5) * cell, oz + (jj + 0.5) * cell]) if len(jj) else None
    WG = walked_graph(cams)
    xz = cams[:, [0, 2]]
    n = len(xz)

    def node(f):
        if tree is None:
            return -1
        d, q = tree.query(xz[f], distance_upper_bound=1.0)
        return int(cidx[jj[q], ii[q]]) if np.isfinite(d) else -1
    for s in sp:
        a, b = max(0, min(s["steps"]) - around), min(n - 1, max(s["steps"]) + 1 + around)
        walked = float(dijkstra(WG, indices=a, limit=50.0)[b])
        if not np.isfinite(walked):                   # the walk jumped in between: the straight line, with room to spare
            walked = 1.5 * float(np.linalg.norm(xz[b] - xz[a]))
        na, nb = node(a), node(b)
        route = float(dijkstra(G, indices=na, limit=3 * walked + 5)[nb]) if na >= 0 and nb >= 0 else np.inf
        s["walked"] = round(walked, 2)
        s["route"] = round(route, 2) if np.isfinite(route) else None
        s["kind"] = "cut" if not np.isfinite(route) else "detour" if route > DETOUR * walked + 0.2 else "graze"
        hit = sorted((stuck or set()) & (set(s["steps"]) | {t + 1 for t in s["steps"]}))
        if hit:
            s["stuckFrames"] = hit
            if s["kind"] != "cut":
                s["kind"] = "strand"
    order = {"cut": 0, "strand": 1, "detour": 2, "graze": 3}
    sp.sort(key=lambda s: (order[s["kind"]], -s["samples"]))
    for i, s in enumerate(sp):
        s["id"] = f"spot-{i + 1:02d}"


def spots(grid: np.ndarray, meta: dict, refused: list, join: float = 0.5) -> list[dict]:
    """Refused samples grouped into spots (within `join` m), each with the non-free cells that keep the walker off it."""
    if not refused:
        return []
    P = np.array([(x, z) for x, z, _ in refused])
    steps = np.array([s for _, _, s in refused])
    lab = np.full(len(P), -1)
    tree = cKDTree(P)
    k = 0
    for i in range(len(P)):
        if lab[i] >= 0:
            continue
        stack, lab[i] = [i], k
        while stack:
            j = stack.pop()
            for q in tree.query_ball_point(P[j], join):
                if lab[q] < 0:
                    lab[q] = k
                    stack.append(q)
        k += 1
    cell, (ox, oz) = float(meta["cellSize"]), meta["origin"]
    H, W = grid.shape
    out = []
    for c in range(k):
        m = lab == c
        pts = P[m]
        # cells within the walker's radius (and half a cell) of a refused sample that are not free
        reach = R + cell * 0.75
        i0, i1 = int(np.floor((pts[:, 0].min() - reach - ox) / cell)), int(np.ceil((pts[:, 0].max() + reach - ox) / cell))
        j0, j1 = int(np.floor((pts[:, 1].min() - reach - oz) / cell)), int(np.ceil((pts[:, 1].max() + reach - oz) / cell))
        i0, j0, i1, j1 = max(0, i0), max(0, j0), min(W, i1), min(H, j1)
        cells = []
        if i1 > i0 and j1 > j0:
            jj, ii = np.mgrid[j0:j1, i0:i1]
            cx, cz = ox + (ii + 0.5) * cell, oz + (jj + 0.5) * cell
            near = cKDTree(pts).query(np.c_[cx.ravel(), cz.ravel()])[0].reshape(cx.shape) <= reach
            sel = near & (grid[j0:j1, i0:i1] != FREE)
            cells = [[int(j), int(i)] for j, i in zip(jj[sel], ii[sel])]
        vals = [int(grid[j, i]) for j, i in cells]
        out.append({"centre": [round(float(pts[:, 0].mean()), 3), round(float(pts[:, 1].mean()), 3)],
                    "box": [round(float(pts[:, 0].min()), 2), round(float(pts[:, 1].min()), 2), round(float(pts[:, 0].max()), 2), round(float(pts[:, 1].max()), 2)],
                    "steps": sorted(set(int(s) for s in steps[m])), "samples": int(m.sum()),
                    "blocked": vals.count(BLOCKED), "unknown": vals.count(UNKNOWN), "cells": cells})
    out.sort(key=lambda s: -s["samples"])
    for i, s in enumerate(out):
        s["id"] = f"spot-{i + 1:02d}"
    return out


def seeing(poses: dict, K: np.ndarray, wh: tuple[int, int], x: float, z: float, k: int = 4, max_d: float = 6.0,
           exclude: set | None = None, obstacles=None) -> list[dict]:
    """Up to `k` frames that have the floor at (x, z) in view within `max_d` m, spread over the directions they look from,
    with where the spot (floor, and 1 m above it) lands in each. With `obstacles` (plypipe.floorvote.Obstacles of the
    solve's points) a frame whose line to the spot 0.5 m up crosses a point more than 0.35 m short of it comes last (a
    wall between; what stands at the spot itself is what the card is for), flagged "through": the solve has no point on
    a plain wall, so a person still looks."""
    names = sorted(poses)
    Rm = np.array([poses[n][0] for n in names])
    C = np.array([poses[n][1] for n in names])
    W, H = wh

    def proj(X):
        pc = np.einsum("nij,nj->ni", Rm, X[None] - C)
        with np.errstate(divide="ignore", invalid="ignore"):
            return K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2], pc[:, 2]
    u0, v0, d0 = proj(np.array([x, 0.0, z]))
    u1, v1, d1 = proj(np.array([x, 1.0, z]))
    ok = (d0 > 0.4) & (d0 < max_d) & (d1 > 0.3) & (u0 > 0.03 * W) & (u0 < 0.97 * W) & (v0 > 0.03 * H) & (v0 < 0.97 * H)
    if exclude:
        ok &= ~np.isin(names, list(exclude))
    idx = np.flatnonzero(ok)
    if not len(idx):
        return []
    through = np.zeros(len(idx), bool)
    if obstacles is not None:
        X = np.array([[x, 0.5, z]])
        through = np.array([bool(obstacles.blocked(C[i], X, stop=0.35)[0]) for i in idx])
        if (~through).any() and through.any():
            first = seeing({names[i]: poses[names[i]] for i in idx[~through]}, K, wh, x, z, k, max_d, exclude)
            more = seeing({names[i]: poses[names[i]] for i in idx[through]}, K, wh, x, z, k - len(first), max_d,
                          exclude) if len(first) < k else []
            return first + [v | {"through": True} for v in more]
        if through.all():
            return [v | {"through": True} for v in seeing(poses, K, wh, x, z, k, max_d, exclude)]
    ang = np.arctan2(C[idx, 2] - z, C[idx, 0] - x)
    order = [int(np.argmin(d0[idx]))]
    while len(order) < min(k, len(idx)):
        gap = np.min(np.abs(np.angle(np.exp(1j * (ang[:, None] - ang[order][None])))), axis=1) - 0.05 * d0[idx]
        gap[order] = -np.inf
        order.append(int(np.argmax(gap)))
    return [{"frame": names[idx[o]], "floor": [float(u0[idx[o]]), float(v0[idx[o]])], "top": [float(u1[idx[o]]), float(v1[idx[o]])],
             "distance": round(float(d0[idx[o]]), 2)} for o in order]


def _grid_crop(twin: dict, s: dict, half: float = 1.5, px: int = 12) -> np.ndarray:
    g, meta = twin["grid"], twin["meta"]
    cell, (ox, oz) = float(meta["cellSize"]), meta["origin"]
    cx, cz = s["centre"]
    n = int(round(2 * half / cell))
    i0, j0 = int(np.floor((cx - half - ox) / cell)), int(np.floor((cz - half - oz) / cell))
    img = np.full((n, n, 3), (90, 60, 60), np.uint8)  # outside the grid
    for j in range(n):
        for i in range(n):
            gi, gj = i0 + i, j0 + j
            if 0 <= gi < g.shape[1] and 0 <= gj < g.shape[0]:
                v = g[gj, gi]
                img[j, i] = (240, 240, 240) if v == FREE else (30, 30, 30) if v == BLOCKED else (170, 140, 140)
    sc = max(1, int(round(px * cell / 0.1)))  # px per 10 cm whatever the cell
    big = cv2.resize(img, (n * sc, n * sc), interpolation=cv2.INTER_NEAREST)
    to = lambda x, z: (int((x - (ox + i0 * cell)) / cell * sc), int((z - (oz + j0 * cell)) / cell * sc))
    for j, i in s["cells"]:
        a = to(ox + i * cell, oz + j * cell)
        cv2.rectangle(big, a, (a[0] + sc - 1, a[1] + sc - 1), (0, 0, 255), 1)
    cams = twin["cams"]
    seg_pts = [to(c[0], c[2]) for c in cams]
    for a, b in zip(seg_pts[:-1], seg_pts[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) < 6 * sc:
            cv2.line(big, a, b, (0, 170, 0), 1, cv2.LINE_AA)
    for st in s["steps"][:40]:
        cv2.circle(big, to(cams[st][0], cams[st][2]), 3, (0, 120, 255), -1)
    cv2.putText(big, f"{s['id']} ({cx:.2f}, {cz:.2f}) {2 * half:.0f} m", (4, 14), 0, 0.45, (0, 0, 200), 1)
    return big


def _top_crop(twin: dict, s: dict, side: int, half: float = 1.5):
    if not twin["topview"]:
        return None
    im, tv = twin["topview"]
    r, (ox, oz) = tv["metersPerPixel"], tv["origin"]
    cx, cz = s["centre"]
    u0, v0, n = int((cx - half - ox) / r), int((cz - half - oz) / r), int(2 * half / r)
    out = np.zeros((n, n, 3), np.uint8)
    a0, b0, a1, b1 = max(0, u0), max(0, v0), min(im.shape[1], u0 + n), min(im.shape[0], v0 + n)
    if a1 > a0 and b1 > b0:
        out[b0 - v0:b1 - v0, a0 - u0:a1 - u0] = im[b0:b1, a0:a1]
    out = cv2.resize(out, (side, side), interpolation=cv2.INTER_AREA)
    c = side // 2
    cv2.drawMarker(out, (c, c), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    return out


def card(twin: dict, s: dict, views: list[dict], images: Path | None, out: Path) -> Path:
    """One picture per spot: the grid around it (red outlines: the cells the edit would change; orange dots: frames whose
    step is refused), the top view, and the frames that saw it (red ring: the floor at the spot, yellow: 1 m above)."""
    g = _grid_crop(twin, s)
    side = g.shape[0]
    tiles = [g]
    t = _top_crop(twin, s, side)
    if t is not None:
        tiles.append(t)
    row1 = np.hstack(tiles)
    fr = []
    for v in views:
        p = Path(images) / v["frame"] if images else None
        im = cv2.imread(str(p)) if p and p.exists() else None
        if im is None:
            continue
        cv2.circle(im, tuple(int(a) for a in v["floor"]), max(8, im.shape[1] // 100), (0, 0, 255), 3)
        cv2.line(im, tuple(int(a) for a in v["floor"]), tuple(int(a) for a in v["top"]), (0, 255, 255), 3)
        cv2.putText(im, f"{v['frame']}  {v['distance']} m" + ("  (a point between: may be behind a wall)" if v.get("through") else ""),
                    (16, 44), 0, 1.3, (0, 0, 255), 3)
        fr.append(cv2.resize(im, (row1.shape[1] // 2, int(row1.shape[1] / 2 * im.shape[0] / im.shape[1]))))
    rows = [row1]
    while fr:
        pair = fr[:2]
        fr = fr[2:]
        if len(pair) == 1:
            pair.append(np.zeros_like(pair[0]))
        rows.append(np.hstack(pair))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return out


def find(folder: Path, model: Path | None = None, images: Path | None = None, out: Path | None = None, max_cards: int = 40) -> dict:
    twin = load_twin(folder)
    if twin["cams"] is None:
        raise SystemExit(f"{folder}: no frame positions (data/sparse/0, live-sparse.json or scene.json cameraPath)")
    out = Path(out or Path(folder) / "review")
    res = check(twin["grid"], twin["meta"], twin["cams"])
    sp = spots(twin["grid"], twin["meta"], res.pop("refused"))
    kinds(twin["grid"], twin["meta"], twin["cams"], sp, stuck=set(res["strandedFrames"]) | set(res["outsideFrames"]))
    poses = K = wh = obstacles = None
    if model:
        from plypipe.floorvote import Obstacles
        T = None if (Path(model).parent.name == "sparse" and Path(model).name == "0") else twin["scene"].get("transform")
        poses, K, wh = read_poses(Path(model), T)
        if (Path(model) / "points3D.txt").exists():
            obstacles = Obstacles(read_points(Path(model), T))
    edits = []
    for s in sp[:max_cards]:
        seen = set(twin["names"][i] for i in s["steps"]) if twin["names"] else set()
        views = seeing(poses, K, wh, *s["centre"], obstacles=obstacles) if poses else []
        s["frames"] = [v["frame"] for v in views]
        s["walkedFrames"] = sorted(seen)[:12]
        s["card"] = str(card(twin, s, views, images, out / "cards" / f"{s['id']}.jpg").relative_to(out))
        edits.append({"id": s["id"], "kind": s["kind"], "decide": "?", "action": "free", "cells": s["cells"],
                      "note": f"{s['kind']}: {s['blocked']} blocked + {s['unknown']} unknown cells keep the walker off {len(s['steps'])} walked "
                              f"step(s) at {s['centre']}; walker route {s['route']} m where the walk took {s['walked']} m"})
    summary = {k: v for k, v in res.items() if not k.endswith("Frames")} | {"spots": len(sp)}
    doc = {"twin": str(folder), "written": time.strftime("%Y-%m-%d %H:%M"), "check": summary,
           "strandedFrames": res["strandedFrames"], "outsideFrames": res["outsideFrames"],
           "spots": [{k: v for k, v in s.items() if k != "cells"} | {"cells": len(s["cells"])} for s in sp]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "review.json").write_text(json.dumps(doc, indent=1))
    (out / "edits.json").write_text(json.dumps({"twin": str(folder), "edits": edits}, indent=1))
    return doc


# ---------------------------------------------------------------- edits

def edit_mask(meta: dict, shape: tuple[int, int], e: dict) -> np.ndarray:
    """The cells one edit covers."""
    H, W = shape
    cell, (ox, oz) = float(meta["cellSize"]), meta["origin"]
    m = np.zeros(shape, bool)
    jj, ii = np.mgrid[0:H, 0:W]
    cx, cz = ox + (ii + 0.5) * cell, oz + (jj + 0.5) * cell
    if "cells" in e:
        for j, i in e["cells"]:
            if 0 <= j < H and 0 <= i < W:
                m[j, i] = True
    if "rect" in e:
        x0, z0, x1, z1 = e["rect"]
        m |= (cx >= min(x0, x1)) & (cx <= max(x0, x1)) & (cz >= min(z0, z1)) & (cz <= max(z0, z1))
    if "circle" in e:
        x, z, r = e["circle"]
        m |= np.hypot(cx - x, cz - z) <= r
    if "path" in e:
        P = np.asarray(e["path"], float)
        half = float(e.get("width", 0.6)) / 2
        for a, b in zip(P[:-1], P[1:]):
            d = b - a
            L2 = float(d @ d) or 1e-12
            t = np.clip(((cx - a[0]) * d[0] + (cz - a[1]) * d[1]) / L2, 0, 1)
            m |= np.hypot(cx - a[0] - t * d[0], cz - a[1] - t * d[1]) <= half
    return m


def apply(folder: Path, edits_path: Path, out: Path | None = None) -> dict:
    """Write the decided edits into the twin's grid (to `out`, default in place) and check it before and after."""
    twin = load_twin(folder)
    grid, meta = twin["grid"].copy(), dict(twin["meta"])
    before = check(twin["grid"], meta, twin["cams"]) if twin["cams"] is not None else {}
    doc = json.loads(Path(edits_path).read_text())
    done = []
    for e in doc.get("edits", []):
        if str(e.get("decide", "yes")).lower() not in ("yes", "y", "true", "1"):
            continue
        v = VALUES[e.get("action", "free")]
        m = edit_mask(meta, grid.shape, e)
        changed = int((grid[m] != v).sum())
        grid[m] = v
        done.append({"id": e.get("id"), "action": e.get("action", "free"), "cells": int(m.sum()), "changed": changed,
                     "note": e.get("note", ""), "at": time.strftime("%Y-%m-%d %H:%M")})
    out = Path(out or folder)
    out.mkdir(parents=True, exist_ok=True)
    img = twin["occ"]["image"]
    if out == Path(folder) and not (out / "occupancy.orig.png").exists():
        cv2.imwrite(str(out / "occupancy.orig.png"), twin["grid"])
    meta["edits"] = list(meta.get("edits", [])) + done
    meta["stats"] = {"free": int((grid == FREE).sum()), "blocked": int((grid == BLOCKED).sum()), "unknown": int((grid == UNKNOWN).sum())}
    after = {}
    if twin["cams"] is not None:
        meta["walk"] = walkcheck.check(grid, meta, twin["spawn"], twin["cams"][:, [0, 2]])
        after = check(grid, meta, twin["cams"])
    cv2.imwrite(str(out / img), grid)
    (out / twin["occ"]["meta"]).write_text(json.dumps(meta, indent=2))
    strip = lambda r: {k: v for k, v in r.items() if k not in ("refused", "strandedFrames", "outsideFrames")}
    return {"applied": done, "before": strip(before), "after": strip(after), "walk": meta.get("walk")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("folder", type=Path)
    f.add_argument("--model", type=Path)
    f.add_argument("--images", type=Path)
    f.add_argument("--out", type=Path)
    f.add_argument("--max-cards", type=int, default=40)
    a = sub.add_parser("apply")
    a.add_argument("folder", type=Path)
    a.add_argument("edits", type=Path)
    a.add_argument("--out", type=Path)
    c = sub.add_parser("check")
    c.add_argument("folder", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "find":
        model, images = args.model, args.images
        if model is None and (args.folder / "data/sparse/0/images.txt").exists():
            model = args.folder / "data/sparse/0"
        if images is None:
            for cand in (args.folder / "dense/images", args.folder / "data/images"):
                if cand.exists():
                    images = cand
                    break
        doc = find(args.folder, model, images, args.out, args.max_cards)
        print(json.dumps(doc["check"]))
        for s in doc["spots"][:20]:
            print(f"{s['id']}  {s['kind']:6s} at {s['centre']}  route {s['route']} m / walked {s['walked']} m  {len(s['steps'])} steps  "
                  f"{s['blocked']} blocked {s['unknown']} unknown  frames {', '.join(s.get('frames', [])[:4])}")
    elif args.cmd == "apply":
        print(json.dumps(apply(args.folder, args.edits, args.out), indent=1))
    else:
        t = load_twin(args.folder)
        r = check(t["grid"], t["meta"], t["cams"])
        print(json.dumps({k: v for k, v in r.items() if k not in ("refused",)}))


if __name__ == "__main__":
    main()
