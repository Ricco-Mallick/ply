# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Plane seeding (bench item F2): start training with splats on the walls and the ceiling.

Gaussians start from the camera solve's points, and a plain wall has almost none: no texture, no features, no points.
Training then has to grow splats there from elsewhere, and a wall seen only at a glancing angle often ends up thin or
see-through. This finds the room's walls and ceiling from the points the solve did place (a wall of a room still gets
points at its edges, posters, sockets and corners), samples a grid of points on them, colours each from the frames that
see it, and hands them to the trainer's --init-points (train_launcher.install_init, at most half the splat cap).
Seeds that the photos contradict lose their opacity in training and are pruned like any other splat.

Walls: points 0.3 m above the floor to 0.3 m below the ceiling, seen from above on a 5 cm grid, rotated to the room's
dominant direction (geometry.dominant_yaw), and peaks of the point count along each axis that the cameras all sit on
one side of. Ceiling: the strongest band of points above the cameras. Scene frame: y up, floor at y = 0.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from plypipe import colmap_txt, geometry

STEP = 0.08            # seed spacing on a plane, metres
MIN_WALL_PTS = 60      # sparse points that make a wall line
MIN_WALL_LEN = 1.0
MAX_SEEDS = 400_000
VIEWS_PER_SEED = 4


def _intrinsics(model) -> tuple[float, float, float, float, int, int]:
    for ln in model.cameras_lines:
        if ln and not ln.startswith("#"):
            p = ln.split()
            kind, w, h, v = p[1], int(p[2]), int(p[3]), [float(x) for x in p[4:]]
            if kind in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
                return v[0], v[0], v[1], v[2], w, h
            return v[0], v[1], v[2], v[3], w, h
    raise ValueError("no camera in the model")


def ceiling(pts: np.ndarray, cam_y: np.ndarray) -> float | None:
    lo = float(np.percentile(cam_y, 95)) + 0.3
    hi = pts[pts[:, 1] > lo, 1]
    if len(hi) < 50:
        return None
    h, e = np.histogram(hi, bins=np.arange(lo, hi.max() + 0.1, 0.05))
    k = int(np.argmax(h))
    return float((e[k] + e[k + 1]) / 2) if h[k] >= 25 else None


def walls(pts: np.ndarray, cams: np.ndarray, top: float) -> list[dict]:
    """Wall rectangles: {'p0', 'u' (unit, horizontal), 'length', 'n' (towards the cameras)}."""
    band = pts[(pts[:, 1] > 0.3) & (pts[:, 1] < top - 0.3)]
    if len(band) < MIN_WALL_PTS:
        return []
    yaw = geometry.dominant_yaw(band[:, [0, 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, s], [-s, c]])                  # world xz -> room axes
    q = band[:, [0, 2]] @ R.T
    qc = cams[:, [0, 2]] @ R.T
    out = []
    for ax in (0, 1):
        other = 1 - ax
        lo, hi = q[:, ax].min() - 0.05, q[:, ax].max() + 0.1
        h, e = np.histogram(q[:, ax], bins=np.arange(lo, hi, 0.05))
        h = h + np.r_[0, h[:-1]] + np.r_[h[1:], 0]
        used = np.zeros(len(h), bool)
        for _ in range(8):
            cand = np.where(used, 0, h)
            k = int(np.argmax(cand))
            if cand[k] < MIN_WALL_PTS:
                break
            used[max(0, k - 6):k + 7] = True
            off = (e[k] + e[k + 1]) / 2
            side = qc[:, ax] - off
            if min((side > 0).mean(), (side < 0).mean()) > 0.1:   # cameras on both sides: not a wall of this room
                continue
            on = q[np.abs(q[:, ax] - off) < 0.08]
            a0, a1 = np.percentile(on[:, other], 2), np.percentile(on[:, other], 98)
            if a1 - a0 < MIN_WALL_LEN:
                continue
            p0 = np.zeros(2)
            p0[ax], p0[other] = off, a0
            dirv = np.zeros(2)
            dirv[other] = 1
            nrm = np.zeros(2)
            nrm[ax] = 1.0 if np.median(side) > 0 else -1.0
            to_w = R.T
            out.append({"p0": to_w @ p0, "u": to_w @ dirv, "length": float(a1 - a0), "n": to_w @ nrm, "points": int(len(on))})
    return out


def seeds(model, top: float, wall_list: list[dict], cams: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seed points on the walls (floor to ceiling) and on the ceiling over the walked area; and their plane normals."""
    pts, nrm = [], []
    vs = np.arange(STEP / 2, top, STEP)
    for w in wall_list:
        us = np.arange(0, w["length"], STEP)
        U, V = np.meshgrid(us, vs)
        xz = w["p0"][None, :] + U.reshape(-1, 1) * w["u"][None, :]
        P = np.stack([xz[:, 0], V.ravel(), xz[:, 1]], 1)
        pts.append(P)
        nrm.append(np.repeat([[w["n"][0], 0.0, w["n"][1]]], len(P), 0))
    lo, hi = cams[:, [0, 2]].min(0) - 1.0, cams[:, [0, 2]].max(0) + 1.0
    X, Z = np.meshgrid(np.arange(lo[0], hi[0], STEP), np.arange(lo[1], hi[1], STEP))
    P = np.stack([X.ravel(), np.full(X.size, top), Z.ravel()], 1)
    pts.append(P)
    nrm.append(np.repeat([[0.0, -1.0, 0.0]], len(P), 0))
    return np.concatenate(pts), np.concatenate(nrm)


def colour(points: np.ndarray, normals: np.ndarray, model, images_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Colour of each seed (mean) over up to VIEWS_PER_SEED frames that see its face from nearby; seeds no frame sees
    are dropped (training could not shape them, and their colour would be a guess)."""
    import cv2
    fx, fy, cx, cy, W, H = _intrinsics(model)
    ims = sorted(model.images, key=lambda im: im.name)
    centres, _, fwds = model.cameras()
    Rs = [geometry.quat_to_mat(np.asarray(im.qvec, float)) for im in ims]
    acc = np.zeros((len(points), 3), np.float64)
    cnt = np.zeros(len(points), np.int32)
    # nearest frames first: for each image, the seeds it sees facing it, within 6 m
    order = np.argsort(np.linalg.norm(centres[None, :, :] - points[:: max(1, len(points) // 2000)].mean(0)[None, None, :], axis=2)[0])
    for i in order:
        im = ims[i]
        R, t = Rs[i], np.asarray(im.tvec, float)
        pc = points @ R.T + t
        z = pc[:, 2]
        vis = (z > 0.2) & (z < 6.0)
        to_cam = centres[i][None, :] - points
        vis &= (to_cam * normals).sum(1) > 0.2 * np.linalg.norm(to_cam, axis=1)
        u = fx * pc[:, 0] / np.maximum(z, 1e-6) + cx
        v = fy * pc[:, 1] / np.maximum(z, 1e-6) + cy
        vis &= (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
        need = np.flatnonzero(vis)
        need = need[cnt[need] < VIEWS_PER_SEED]
        if not len(need):
            continue
        img = cv2.imread(str(images_dir / im.name))
        if img is None:
            continue
        sy, sx = img.shape[0] / H, img.shape[1] / W
        px = img[np.clip((v[need] * sy).astype(int), 0, img.shape[0] - 1), np.clip((u[need] * sx).astype(int), 0, img.shape[1] - 1)]
        acc[need] += px[:, ::-1]
        cnt[need] += 1
    keep = cnt > 0
    cols = acc / np.maximum(cnt, 1)[:, None]
    return keep, np.clip(cols, 0, 255).astype(np.uint8)


def build(sparse_dir: Path, images_dir: Path, out: Path) -> dict:
    """Write <out> (npz: points, colors) for train_launcher --init-points. Returns what was found."""
    model = colmap_txt.read_model(sparse_dir)
    cams, _, _ = model.cameras()
    pts = model.xyz[model.track_len >= 3] if len(model.xyz) else model.xyz
    top = ceiling(pts, cams[:, 1])
    rep: dict = {"ceilingY": top}
    if top is None:
        top = float(np.percentile(cams[:, 1], 95)) + 1.2
        rep["ceilingGuess"] = round(top, 2)
    wl = walls(pts, cams, top)
    rep["walls"] = [{"lengthM": round(w["length"], 2), "points": w["points"]} for w in wl]
    P, N = seeds(model, top, wl, cams)
    if len(P) > MAX_SEEDS:
        pick = np.random.default_rng(0).choice(len(P), MAX_SEEDS, replace=False)
        P, N = P[pick], N[pick]
    keep, cols = colour(P, N, model, images_dir)
    np.savez_compressed(out, points=P[keep].astype(np.float32), colors=cols[keep])
    rep.update({"seeds": int(len(P)), "seen": int(keep.sum())})
    return rep
