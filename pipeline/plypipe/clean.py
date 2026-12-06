# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""clean: floaters out, with statistics that cannot silently skip.

splat-transform's `-F` pass needs a WebGPU adapter. A GPU container that lacks one does not fail the
export, it just leaves the blobs in, which is how the chapel shipped with the floaters the operator
then had to look at. This pass is numpy only: it runs everywhere, records what it removed, and the
export stage refuses to treat it as optional.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def read_ply(path: Path) -> tuple[str, dict[str, np.ndarray]]:
    """Header text and the named float properties of a binary little-endian PLY (vertex only)."""
    with Path(path).open("rb") as f:
        head = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: not a PLY")
            head.append(line)
            if line.strip() == b"end_header":
                break
        header = b"".join(head).decode("latin-1")
    if "format binary_little_endian" not in header:
        raise ValueError(f"{path}: only binary little-endian PLY is supported")
    props = [ln.split()[-1] for ln in header.splitlines() if ln.startswith("property float ")]
    count = int(next(ln.split()[-1] for ln in header.splitlines() if ln.startswith("element vertex")))
    offset = sum(len(ln) for ln in head)
    data = np.fromfile(path, dtype=np.float32, offset=offset).reshape(count, len(props))
    return header, {p: data[:, i] for i, p in enumerate(props)}


def neighbour_counts(xyz: np.ndarray, cell: float) -> np.ndarray:
    """Splats in each splat's own cell plus the 26 cells around it.

    Counting one cell alone splits a surface that crosses a cell boundary and punches holes in plain walls,
    which MCMC covers with few, large splats. Splats far outside the bulk of the scene (beyond the 0.5-99.5
    percentile box plus 64 cells) count as alone, which keeps the grid small whatever the outliers are."""
    keys = np.floor(xyz / cell).astype(np.int64)
    n = len(keys)
    if not n:
        return np.zeros(0, np.int64)
    lo = np.percentile(keys, 0.5, axis=0).astype(np.int64) - 64
    hi = np.percentile(keys, 99.5, axis=0).astype(np.int64) + 64
    inside = np.all((keys >= lo) & (keys <= hi), axis=1)
    out = np.ones(n, np.int64)
    k = keys[inside] - lo + 1  # room for the -1 neighbour
    dims = hi - lo + 3
    code = lambda a: (a[..., 0] * dims[1] + a[..., 1]) * dims[2] + a[..., 2]
    uniq, inverse, counts = np.unique(code(k), return_inverse=True, return_counts=True)
    ucells = np.stack([uniq // (dims[1] * dims[2]), (uniq // dims[2]) % dims[1], uniq % dims[2]], axis=1)
    total = np.zeros(len(uniq), np.int64)
    for off in np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3):
        nb = code(ucells + off)
        pos = np.clip(np.searchsorted(uniq, nb), 0, len(uniq) - 1)
        total += np.where(uniq[pos] == nb, counts[pos], 0)
    out[inside] = total[inverse.reshape(-1)]
    return out


def floater_filter(src: Path, dest: Path, *, cell: float = 0.12, min_neighbours: int = 3,
                   min_opacity: float = 0.0) -> dict:
    """Drop splats that have no company.

    A real surface is sampled many times over a few centimetres; a floater is a handful of splats
    hanging in space. Counting splats within one cell of each splat separates the two without touching
    scale or colour, so thin geometry (rails, grilles, a vault rib) survives as long as something is near it.
    """
    header, cols = read_ply(src)
    n = len(cols["x"])
    xyz = np.stack([cols["x"], cols["y"], cols["z"]], axis=1)
    opacity = 1.0 / (1.0 + np.exp(-cols["opacity"])) if "opacity" in cols else np.ones(n, np.float32)

    crowd = neighbour_counts(xyz, cell) if n else np.zeros(0, np.int64)
    # a splat at least a cell across is a surface seen from afar (a far wall, a window's view), not a floater: alone in
    # its cell by construction. Removing those cost Dr Johnson 1 dB and 5 % see-through pixels
    big = np.zeros(n, bool)
    if all(f"scale_{i}" in cols for i in range(3)):
        big = np.exp(np.stack([cols[f"scale_{i}"] for i in range(3)], axis=1)).max(axis=1) >= cell
    alone = (crowd < min_neighbours) & ~big

    keep = ~alone & (opacity >= min_opacity)
    removed_isolated = int(alone.sum())
    removed_faint = int((~alone & (opacity < min_opacity)).sum())

    out = {p: v[keep] for p, v in cols.items()}
    header = "\n".join(
        f"element vertex {int(keep.sum())}" if ln.startswith("element vertex") else ln
        for ln in header.splitlines()
    ) + "\n"
    with Path(dest).open("wb") as f:
        f.write(header.encode("latin-1"))
        np.stack([out[p] for p in cols], axis=1).astype(np.float32).tofile(f)
    return {"method": "cpu-grid-27-scale", "cell": cell, "minNeighbours": min_neighbours, "minOpacity": min_opacity,
            "in": n, "kept": int(keep.sum()), "removedIsolated": removed_isolated, "removedFaint": removed_faint,
            "keptFraction": round(float(keep.sum()) / n, 3) if n else None}


def clipped_fraction(path: Path, threshold: float = 0.985) -> float | None:
    """Share of splats whose colour sits at the top of the range (the glare the viewer cannot undo)."""
    _, cols = read_ply(path)
    if not all(k in cols for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        return None
    c0 = 0.28209479177387814
    rgb = np.clip(0.5 + c0 * np.stack([cols["f_dc_0"], cols["f_dc_1"], cols["f_dc_2"]], axis=1), 0, 1)
    lum = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    return round(float((lum >= threshold).mean()), 4)


def carve_camera_path(src: Path, dest: Path, cams: np.ndarray, radius: float = 0.35, step: float = 0.05,
                      surface: np.ndarray | None = None, share: float = 0.6) -> dict:
    """Delete splats within `radius` of the path the camera travelled (R3 bench F4a). The camera was physically there,
    so nothing solid can be: what sits there is a floater training put in front of a view (seen as haze when walking).
    The path is the camera centres in solve order plus points every `step` along the segments between them; jumps longer
    than 1.5 m (a cut, a lost track) are not filled in. Scene frame, metres.
    With `surface` (the solve's points), each path point carves at most `share` of its distance to the nearest of them,
    so a narrow corridor keeps its walls (a fixed 0.5 m ate 10% of a 1.2 m hallway's wall)."""
    from scipy.spatial import cKDTree
    header, cols = read_ply(src)
    c = np.asarray(cams, np.float64)
    pts = [c]
    for a, b in zip(c[:-1], c[1:]):
        d = float(np.linalg.norm(b - a))
        if step < d < 1.5:
            k = int(d / step)
            pts.append(a[None, :] + (b - a)[None, :] * (np.arange(1, k)[:, None] / k))
    path = np.concatenate(pts)
    P = np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float64)
    r_each = np.full(len(path), radius)
    if surface is not None and len(surface) > 50:
        r_each = np.minimum(radius, share * cKDTree(np.asarray(surface, np.float64)).query(path)[0])
    dist, which = cKDTree(path).query(P, distance_upper_bound=radius)
    hit = np.isfinite(dist)
    near = np.zeros(len(P), bool)
    near[hit] = dist[hit] < r_each[which[hit]]
    keep = ~near
    out_header = "\n".join(f"element vertex {int(keep.sum())}" if ln.startswith("element vertex") else ln for ln in header.splitlines()) + "\n"
    with Path(dest).open("wb") as f:
        f.write(out_header.encode("latin-1"))
        np.stack([cols[p][keep] for p in cols], axis=1).astype(np.float32).tofile(f)
    return {"removed": int(near.sum()), "kept": int(keep.sum()), "radiusM": radius, "pathPoints": int(len(path)),
            "medianRadiusM": round(float(np.median(r_each)), 3)}


def free_space_votes(model, voxel: float = 0.05, margin: float = 0.25, max_samples: int = 30_000_000, seed: int = 0):
    """Voxels the cameras saw through (R3 bench F4b). Each solve point was seen by the frames in its track, so the line
    from each of those cameras to the point was clear in that frame. Every line is sampled every voxel/2 up to
    max(margin, 8 %) short of the point; a voxel crossed by lines from 2+ frames is free space. Voxels holding a solve
    point (or next to one) never count. Returns (sorted int64 voxel keys, origin, voxel, grid dims)."""
    from plypipe import geometry
    ims = {im.image_id: im for im in model.images}
    cent = {}
    for iid, im in ims.items():
        R = geometry.quat_to_mat(np.asarray(im.qvec, float))
        cent[iid] = -R.T @ np.asarray(im.tvec, float)
    starts, ends, who = [], [], []
    for p, tail in zip(model.xyz, model.point_tails):
        t = tail.split()
        for k in range(4, len(t) - 1, 2):
            c = cent.get(int(t[k]))
            if c is not None:
                starts.append(c), ends.append(p), who.append(int(t[k]))
    if not starts:
        return np.zeros(0, np.int64), np.zeros(3), voxel, np.ones(3, np.int64)
    S, E, W = np.asarray(starts), np.asarray(ends), np.asarray(who)
    d = np.linalg.norm(E - S, axis=1)
    stop = d - np.maximum(margin, 0.08 * d)
    ok = stop > voxel
    S, E, W, d, stop = S[ok], E[ok], W[ok], d[ok], stop[ok]
    step = voxel / 2
    n_each = np.ceil(stop / step).astype(np.int64)
    if n_each.sum() > max_samples:
        keep = np.random.default_rng(seed).random(len(S)) < max_samples / n_each.sum()
        S, E, W, d, stop, n_each = S[keep], E[keep], W[keep], d[keep], stop[keep], n_each[keep]
    origin = np.minimum(S.min(0), model.xyz.min(0)) - 1.0
    dims = np.ceil((np.maximum(S.max(0), model.xyz.max(0)) + 1.0 - origin) / voxel).astype(np.int64) + 1

    def key(P):
        g = np.floor((P - origin) / voxel).astype(np.int64)
        return (g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2]

    keys, frames = [], []
    chunk = 200_000
    for a in range(0, len(S), chunk):
        s, u, n, w = S[a:a + chunk], (E[a:a + chunk] - S[a:a + chunk]) / d[a:a + chunk, None], n_each[a:a + chunk], W[a:a + chunk]
        ray = np.repeat(np.arange(len(s)), n)
        off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        P = s[ray] + u[ray] * (off * step)[:, None]
        kk = key(P)
        pair = np.unique(np.stack([kk, w[ray]], 1), axis=0)   # one vote per frame per voxel
        keys.append(pair[:, 0]), frames.append(pair[:, 1])
    kk = np.concatenate(keys)
    pair = np.unique(np.stack([kk, np.concatenate(frames)], 1), axis=0)
    vox, cnt = np.unique(pair[:, 0], return_counts=True)
    free = vox[cnt >= 2]
    # never free: voxels holding or touching a solve point
    g = np.floor((model.xyz - origin) / voxel).astype(np.int64)
    occ = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                h = g + [dx, dy, dz]
                occ.append((h[:, 0] * dims[1] + h[:, 1]) * dims[2] + h[:, 2])
    free = np.setdiff1d(free, np.unique(np.concatenate(occ)))
    return free, origin, voxel, dims


def carve_free_space(src: Path, dest: Path, model, voxel: float = 0.05, margin: float = 0.25) -> dict:
    """Delete splats whose centre lies in free space the cameras saw through (free_space_votes): the haze in front of
    walls that rendered depth shows. Scene frame, the same frame as `model`."""
    free, origin, vox, dims = free_space_votes(model, voxel, margin)
    header, cols = read_ply(src)
    P = np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float64)
    g = np.floor((P - origin) / vox).astype(np.int64)
    inside = np.all((g >= 0) & (g < dims), axis=1)
    k = (g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2]
    hit = inside & np.isin(k, free)
    keep = ~hit
    out_header = "\n".join(f"element vertex {int(keep.sum())}" if ln.startswith("element vertex") else ln for ln in header.splitlines()) + "\n"
    with Path(dest).open("wb") as f:
        f.write(out_header.encode("latin-1"))
        np.stack([cols[p][keep] for p in cols], axis=1).astype(np.float32).tofile(f)
    return {"removed": int(hit.sum()), "kept": int(keep.sum()), "freeVoxels": int(len(free)), "voxelM": vox, "marginM": margin}
