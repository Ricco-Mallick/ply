"""A split camera solve of one office plus its laser scan, for plypipe.pieces tests (CPU, no images needed except
tiny frames for the undistortion).

The office is the L-shaped one of test_scan (7.5 x 6 x 3 m with desks). Every model is a consistent COLMAP text model
(2D observations and tracks agree, so pycolmap loads it) in its own arbitrary similarity frame, like separate
pieces of a real solve."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from plypipe import colmap_txt, geometry

CAM = (160, 120, 110.0)   # width, height, focal (PINHOLE)
DESKS = ((0.3, 0.3, 2.4, 0.8, 0.75), (4.5, 0.4, 1.2, 2.5, 0.75), (2.0, 3.2, 3.0, 0.7, 0.75), (6.6, 4.6, 0.6, 1.0, 1.9))


def office(rng: np.random.Generator, step: float = 0.04, noise: float = 0.002) -> np.ndarray:
    pts = []
    xs, zs, ys = np.arange(0, 7.5, step), np.arange(0, 6.0, step), np.arange(0, 3.0, step)
    for x in (0.0, 7.5):
        Z, Y = np.meshgrid(zs, ys)
        pts.append(np.c_[np.full(Z.size, x), Y.ravel(), Z.ravel()])
    for z in (0.0, 6.0):
        X, Y = np.meshgrid(xs, ys)
        pts.append(np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)])
    X, Z = np.meshgrid(xs, zs)
    pts.append(np.c_[X.ravel(), np.zeros(X.size), Z.ravel()])
    pts.append(np.c_[X.ravel(), np.full(X.size, 3.0), Z.ravel()])
    for (x0, z0, w, d, h) in DESKS:
        X, Z = np.meshgrid(np.arange(x0, x0 + w, step), np.arange(z0, z0 + d, step))
        pts.append(np.c_[X.ravel(), np.full(X.size, h), Z.ravel()])
        for xx in (x0, x0 + w):
            Zs, Ys = np.meshgrid(np.arange(z0, z0 + d, step), np.arange(0, h, step))
            pts.append(np.c_[np.full(Zs.size, xx), Ys.ravel(), Zs.ravel()])
    p = np.vstack(pts)
    return p + rng.normal(0, noise, p.shape)


def rotation(yaw: float, pitch: float) -> np.ndarray:
    """cam_from_world rotation of an upright camera looking at heading `yaw` (rad, in xz) and `pitch` (rad, up +)."""
    fwd = np.array([np.cos(yaw) * np.cos(pitch), np.sin(pitch), np.sin(yaw) * np.cos(pitch)])
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    if R[1] @ np.array([0, 1, 0]) > 0:
        R[0] *= -1
        R[1] *= -1
    return R


def walk(centre, radius, n, pitch, height=1.45, spin=1.0, seed=0):
    """n cameras on a circle around `centre` (x, z), heading round and outward."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi * spin, n, endpoint=False)
    c = np.c_[centre[0] + radius * np.cos(a), np.full(n, height) + rng.normal(0, 0.03, n), centre[1] + radius * np.sin(a)]
    rots = np.array([rotation(ai + 0.4, pitch) for ai in a])
    return c, rots


def build(points: np.ndarray, centres: np.ndarray, rots: np.ndarray, T: np.ndarray, names: list[str],
          max_points: int = 12000, seed: int = 0) -> tuple[colmap_txt.Model, np.ndarray]:
    """A model of the room points the cameras see (each point observed by up to 4 views), in the frame T maps the room
    to. Returns the model and the room coordinates of its points."""
    rng = np.random.default_rng(seed)
    W, H, f = CAM
    n = len(centres)
    uv = np.zeros((n, len(points), 2))
    vis = np.zeros((n, len(points)), bool)
    for i, (c, R) in enumerate(zip(centres, rots)):
        pc = (points - c) @ R.T
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = f * pc[:, 0] / z + W / 2, f * pc[:, 1] / z + H / 2
        vis[i] = (z > 0.3) & (z < 7.0) & (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
        uv[i] = np.c_[u, v]
    seen = np.flatnonzero(vis.sum(0) >= 2)
    if len(seen) > max_points:
        seen = rng.choice(seen, max_points, replace=False)
    obs = [[] for _ in range(n)]
    tails, kept = [], []
    for pid, j in enumerate(seen, start=1):
        cams = np.flatnonzero(vis[:, j])
        cams = rng.choice(cams, min(4, len(cams)), replace=False)
        track = []
        for i in sorted(cams):
            track.append(f"{i + 1} {len(obs[i])}")
            obs[i].append((uv[i, j, 0], uv[i, j, 1], pid))
        tails.append(f"128 128 128 0.4 {' '.join(track)}")
        kept.append(j)
    images = []
    for i, (c, R) in enumerate(zip(centres, rots)):
        q, t = geometry.transform_pose(geometry.mat_to_quat(R), -R @ c, T)
        line = " ".join(f"{x:.3f} {y:.3f} {p}" for x, y, p in obs[i])
        images.append(colmap_txt.Image(i + 1, q, t, 1, names[i], line))
    room = points[kept]
    m = len(kept)
    model = colmap_txt.Model(["# Camera list", f"1 PINHOLE {W} {H} {f} {f} {W / 2} {H / 2}"], images, np.arange(1, m + 1),
                             geometry.apply(T, room), np.full((m, 3), 128, np.uint8), np.full(m, 0.4),
                             np.array([len(t.split()) // 2 - 2 for t in tails], np.int32), tails)
    return model, room


def similarity(rng: np.random.Generator, scale: float) -> np.ndarray:
    q = rng.normal(size=4)
    T = np.eye(4)
    T[:3, :3] = scale * geometry.quat_to_mat(q / np.linalg.norm(q))
    T[:3, 3] = rng.uniform(-5, 5, 3)
    return T


def split_solve(seed: int = 0) -> dict:
    """The main model (a walk round the whole office), two wall-and-floor pieces of its corners filmed separately,
    and one ceiling-only piece (featureless: must be refused). Each in its own frame; centres in room coordinates."""
    rng = np.random.default_rng(seed)
    room = office(rng, step=0.03)                                   # the scan
    surf = office(rng, step=0.05, noise=0.012)                      # what the camera solves triangulate: sampled apart, noisier
    parts = {
        "main": walk((3.75, 3.0), 1.6, 50, -0.3, seed=1),
        "a": walk((1.6, 4.4), 0.5, 30, -0.35, seed=2),
        "b": walk((5.8, 1.6), 0.5, 30, -0.35, seed=3),
    }
    out = {"room": room, "models": {}, "centres": {}, "T": {}}
    for k, (scale, (c, R)) in zip(("main", "a", "b"), [(0.4, parts["main"]), (2.3, parts["a"]), (0.15, parts["b"])]):
        T = similarity(rng, scale)
        names = [f"{k}_{i:04d}.jpg" for i in range(len(c))]
        out["models"][k], _ = build(surf, c, R, T, names, seed=seed + len(k))
        out["centres"][k], out["T"][k] = c, T
    # ceiling only: cameras looking up at a plain patch of ceiling, nothing else in view
    ceil = rng.uniform([2.2, 2.99, 1.8], [5.3, 3.01, 4.4], (40000, 3))
    c, R = walk((3.75, 3.0), 0.6, 30, 1.2, seed=4)
    T = similarity(rng, 0.8)
    out["models"]["ceiling"], _ = build(ceil, c, R, T, [f"ceiling_{i:04d}.jpg" for i in range(len(c))], seed=9)
    out["centres"]["ceiling"], out["T"]["ceiling"] = c, T
    return out


def write_scan(room: np.ndarray, dest: Path) -> None:
    """The room as a scanner file: Z-up and somewhere else, like a real export."""
    zup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    p = room @ zup.T + np.array([12.0, -4.0, 0.3])
    np.savez(dest, points=p.astype(np.float32), colors=np.full((len(p), 3), 200, np.uint8))
