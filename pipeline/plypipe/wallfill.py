# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Fill the gaps in walls and ceilings the camera missed (bench item F1). fill.py does the floor.

Plain walls are where a video twin shows holes: few photo features, often seen only at a glancing angle, sometimes
not filmed at all. A hole reads as a black or see-through patch in a wall you should not be able to see through. This
patches it like fill.py patches floors, with no learned model: copy wall from right beside the hole, moved along the
wall, so its texture, scale and view-dependent colour stay as captured.

1. walls: opaque flat splats whose normal is horizontal, grouped by direction (histogram of yaw) and then by offset
   along that direction (histogram at 2 cm); a plane needs SUPPORT_M2 of splats;
2. the cameras' side of each plane is "in front"; a 5 cm raster runs along the wall (u) and from the floor to the
   ceiling (v); a cell is covered when in-band, wall-facing splats add up to MIN_COVER opacity;
3. a gap is left open when it is NOT a hole:
   - something stands in front of it within FRONT_M (the wall behind a cupboard is hidden, not missing),
   - there is surface behind it (BEHIND_M: a door or window the camera saw through),
   - it is door-shaped (reaches the floor, at least DOOR_H tall and DOOR_W wide),
   - it is larger than MAX_HOLE or runs off the wall's ends;
4. each remaining hole cell takes the splats of the nearest covered cell, shifted along the wall.

The ceiling uses fill.py's floor logic at the ceiling's height (found from flat, downward-facing splats above the
cameras). Added splats are recorded so scoring can tell fill from capture.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from plypipe import fill as floorfill
from plypipe.clean import read_ply

CELL = 0.05
BAND = 0.06
COVER_BAND = 0.15
MIN_COVER = 0.6
SUPPORT_M2 = 0.6
MIN_HOLE, MAX_HOLE = 0.01, 3.0
FRONT_M = 0.6
BEHIND_M = (0.15, 4.0)
DOOR_H, DOOR_W = 1.6, 0.6
MAX_ADD = 400_000
MIN_OPACITY = 0.3


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def normals(cols: dict, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normal (thinnest axis) and flatness (thinnest / middle scale) of the splats `idx`."""
    q = np.stack([cols[f"rot_{i}"][idx] for i in range(4)], axis=1).astype(np.float64)  # w, x, y, z
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    w, x, y, z = q.T
    R = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], axis=1),
        np.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], axis=1),
        np.stack([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)  # R[:, axis, xyz] = column `axis` of the rotation
    s = np.stack([cols[f"scale_{i}"][idx] for i in range(3)], axis=1)
    order = np.argsort(s, axis=1)
    n = R[np.arange(len(idx)), order[:, 0]]
    flat = np.exp(s[np.arange(len(idx)), order[:, 0]] - s[np.arange(len(idx)), order[:, 1]])
    return n, flat


CEIL_WALL_GAP_M = 0.25  # completion only when the walls' top edge is at most this far below the ceiling (and not above)
GROW_M = 0.75           # a filmed ceiling is completed this far out from where it was seen
CEIL_SUPPORT_M2 = 0.4   # horizontal splat area (opacity-weighted, 0.01 m2 at most each) a ceiling band needs


def ceiling_height(cols: dict, floor_y: float, cam_y: np.ndarray, cam_xz: np.ndarray | None = None) -> float | None:
    """Height of the ceiling above `floor_y`: the band of horizontal splats above the cameras, within 2 m of where they
    walked, with the most area weighted by opacity (a ceiling filmed in passing is mostly faint splats: counting only
    opaque, flat ones missed a conference room's). Rejected when it sits at the bottom of the search band or less
    than 0.6 m above the cameras: that is clutter on top of walls and doors (a hallway never filmed upwards).
    'Nothing above it' is no test: floaters over the room pass it (one classroom: 9.8 m)."""
    y = cols["y"]
    head = float(np.percentile(cam_y, 95))
    lo = max(head + 0.25, floor_y + 1.8)
    op = _sig(cols["opacity"])
    m = (y > lo) & (y < floor_y + 12) & (op > 0.05)
    if cam_xz is not None and len(cam_xz):
        (x0, z0), (x1, z1) = cam_xz.min(0) - 2.0, cam_xz.max(0) + 2.0
        m &= (cols["x"] > x0) & (cols["x"] < x1) & (cols["z"] > z0) & (cols["z"] < z1)
    idx = np.flatnonzero(m)
    if len(idx) < 300:
        return None
    n, flat = normals(cols, idx)
    hz = idx[(np.abs(n[:, 1]) > 0.8) & (flat < 0.5)]
    if len(hz) < 200:
        return None
    sc = np.sort(np.stack([cols[f"scale_{i}"][hz] for i in range(3)], 1), 1)
    w = op[hz] * np.minimum(np.pi * np.exp(sc[:, 1] + sc[:, 2]), 0.04)   # capped: one big blurry floater is not a ceiling
    bins = np.arange(lo, float(y[hz].max()) + 0.06, 0.02)
    if len(bins) < 3:
        return None
    h, e = np.histogram(y[hz], bins=bins, weights=w)
    h = h + np.r_[0, h[:-1]] + np.r_[h[1:], 0]
    k = int(np.argmax(h))
    cy = float((e[k] + e[k + 1]) / 2)
    if h[k] < CEIL_SUPPORT_M2 or cy < lo + 0.15 or cy < head + 0.6:
        return None
    band = np.abs(y[hz] - cy) < 0.05                       # refine: weighted median of the band, not the bin centre
    order = np.argsort(y[hz][band])
    cw = np.cumsum(w[band][order])
    return float(y[hz][band][order][np.searchsorted(cw, cw[-1] / 2)])


def wall_top(cols: dict, floor_y: float) -> float | None:
    """Where the walls stop: the 98th percentile height of opaque, vertical, flat splats above the floor. Used when the
    capture never looked up and no ceiling splats exist."""
    y = cols["y"]
    idx = np.flatnonzero((y > floor_y + 0.5) & (y < floor_y + 8) & (_sig(cols["opacity"]) > MIN_OPACITY))
    if len(idx) < 1000:
        return None
    n, flat = normals(cols, idx)
    idx = idx[(np.abs(n[:, 1]) < 0.15) & (flat < 0.3)]
    if len(idx) < 500:
        return None
    top = float(np.percentile(y[idx], 98))
    return top if top > floor_y + 1.8 else None


def synth_ceiling(cols: dict, floor_y: float, ceil_y: float, grow: bool = True) -> tuple[dict, dict]:
    """A plain ceiling where none was filmed: flat splats every CELL over the floor's footprint at ceil_y, coloured with
    the median colour of the top 30 cm of the walls (DC term; no view-dependent colour). Returns (new columns, info)."""
    import cv2
    y = cols["y"]
    op = _sig(cols["opacity"])
    fl = np.flatnonzero((np.abs(y - floor_y) < 0.08) & (op > MIN_OPACITY))
    if len(fl) < 500:
        return {}, {"why": "no floor to size the ceiling from"}
    x, z = cols["x"][fl], cols["z"][fl]
    x0, z0 = np.percentile(x, 0.5), np.percentile(z, 0.5)
    W = int(np.ceil((np.percentile(x, 99.5) - x0) / CELL)) + 1
    H = int(np.ceil((np.percentile(z, 99.5) - z0) / CELL)) + 1
    if W * H > 4_000_000:
        return {}, {"why": "floor too large"}
    occ = np.zeros((H, W), np.uint8)
    occ[np.clip(((z - z0) / CELL).astype(int), 0, H - 1), np.clip(((x - x0) / CELL).astype(int), 0, W - 1)] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))    # close the floor's own small gaps
    have = np.flatnonzero((np.abs(y - ceil_y) < 0.12) & (op > MIN_OPACITY))     # ceiling splats already there
    if len(have) and grow:
        cov = np.zeros_like(occ)
        cov[np.clip(((cols["z"][have] - z0) / CELL).astype(int), 0, H - 1), np.clip(((cols["x"][have] - x0) / CELL).astype(int), 0, W - 1)] = 1
        cov = cv2.dilate(cov, np.ones((3, 3), np.uint8))
        # only near ceiling seen at this height: a room can have two ceiling levels (a classroom with a dropped section
        # at 2.85 m, the rest at 3.25 m), and a plane laid over the whole floor would cut through the higher one
        r = int(round(GROW_M / CELL))
        near = cv2.dilate(cov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        seen = float((occ & cov).sum()) / max(float(occ.sum()), 1.0)
        wt = wall_top(cols, floor_y)
        if wt is None or not (0.0 <= ceil_y - wt <= CEIL_WALL_GAP_M):
            # the walls must meet the ceiling: walls stopping well short (a hallway, +0.32 m) means the height is a
            # guess from clutter; walls going above it (a classroom, -0.24 m) means it is a lower level, not the top
            return {}, {"why": "walls do not meet this ceiling", "wallTopY": None if wt is None else round(wt, 3),
                        "seenFrac": round(seen, 3)}
        occ = occ & near & (1 - cov)
    jj, ii = np.nonzero(occ)
    n = len(jj)
    top = have if len(have) > 200 else np.flatnonzero((y > ceil_y - 0.3) & (y < ceil_y + 0.05) & (op > 0.3))
    dc = np.median(np.stack([cols[f"f_dc_{k}"][top] for k in range(3)], 1), 0) if len(top) > 50 else np.zeros(3)
    new = {}
    for k, v in cols.items():
        new[k] = np.zeros(n, np.float32)
    new["x"] = (x0 + (ii + 0.5) * CELL).astype(np.float32)
    new["z"] = (z0 + (jj + 0.5) * CELL).astype(np.float32)
    new["y"] = np.full(n, ceil_y, np.float32)
    if len(have) > 200:
        # each added cell takes the colour of the nearest ceiling splat that was seen (a single median put one flat,
        # near-white patch over a conference room's ceiling: its lights pulled the median up)
        from scipy.spatial import cKDTree
        bright = np.stack([cols[f"f_dc_{k}"][have] for k in range(3)], 1).mean(1)
        src = have[bright < np.percentile(bright, 75)]      # not the light fittings or their glare
        j = cKDTree(np.stack([cols["x"][src], cols["z"][src]], 1)).query(np.stack([new["x"], new["z"]], 1), k=16)[1]
        # every colour term, the view-dependent ones too: with only the base colour the patch rendered flat and pinkish
        # next to its neighbours (whose look is partly view-dependent)
        for k in cols:
            if k.startswith("f_"):
                new[k][:] = np.median(cols[k][src][j], axis=1)
    else:
        for k in range(3):
            new[f"f_dc_{k}"][:] = dc[k]
    if "opacity" in new:
        new["opacity"][:] = 0.85            # sigmoid 0.70: overlapping neighbours blend instead of meeting at hard edges
    for k, val in (("scale_0", np.log(CELL * 1.6)), ("scale_1", np.log(0.004)), ("scale_2", np.log(CELL * 1.6))):
        if k in new:
            new[k][:] = val
    if "rot_0" in new:
        new["rot_0"][:] = 1.0
    return new, {"synthM2": round(n * CELL * CELL, 1), "colourDC": np.round(dc, 3).tolist(), "colourFrom": "ceiling" if len(have) > 200 else "wall tops",
                 **({"seenFrac": round(seen, 3)} if grow and len(have) else {})}


def wall_planes(cols: dict, floor_y: float, ceil_y: float, cams: np.ndarray) -> list[dict]:
    """Vertical planes: {'n' (unit, cameras on its + side), 'd' (n . p), 'u' axis, 'u0', 'u1', 'support'}."""
    y = cols["y"]
    # faint splats count, weighted by opacity: a wall filmed at a glancing angle is mostly faint splats, and counting
    # only opaque flat ones found no wall at all in a conference room (opaque-centre wall recall 7.5 %)
    op_all = _sig(cols["opacity"])
    idx = np.flatnonzero((y > floor_y + 0.15) & (y < ceil_y - 0.15) & (op_all > 0.05))
    if len(idx) < 300:
        return []
    n, flat = normals(cols, idx)
    ok = (np.abs(n[:, 1]) < 0.2) & (flat < 0.5)
    idx, n = idx[ok], n[ok]
    if len(idx) < 300:
        return []
    area = op_all[idx] * np.minimum(np.pi * np.exp(np.sort(np.stack([cols[f"scale_{i}"][idx] for i in range(3)], 1), 1)[:, 1:]).prod(1), 0.04)
    yaw = np.mod(np.arctan2(n[:, 2], n[:, 0]), np.pi)
    hist, edges = np.histogram(yaw, bins=180, range=(0, np.pi), weights=area)
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)
    planes: list[dict] = []
    taken = np.zeros(len(idx), bool)
    for _ in range(6):  # directions
        k = int(np.argmax(hist))
        if hist[k] < SUPPORT_M2:
            break
        th = (edges[k] + edges[k + 1]) / 2
        d = np.angle(np.exp(1j * 2 * (yaw - th))) / 2
        near = (np.abs(d) < math.radians(6)) & ~taken
        lo, hi = (k - 4) % 180, (k + 4) % 180
        if lo < hi:
            hist[lo:hi + 1] = 0
        else:
            hist[lo:] = 0
            hist[:hi + 1] = 0
        if near.sum() < 300:
            continue
        nv = np.array([math.cos(th), 0.0, math.sin(th)])
        P = np.stack([cols["x"][idx], y[idx], cols["z"][idx]], 1)
        off = P @ nv
        sel = np.flatnonzero(near)
        bins = np.arange(off[sel].min() - 0.02, off[sel].max() + 0.04, 0.02)
        if len(bins) < 3:
            continue
        oh, oe = np.histogram(off[sel], bins=bins, weights=area[sel])
        for _ in range(12):  # offsets along this direction
            j = int(np.argmax(oh))
            if oh[j] < SUPPORT_M2:
                break
            dd = (oe[j] + oe[j + 1]) / 2
            band = sel[np.abs(off[sel] - dd) < BAND]
            oh[max(0, j - 4):j + 5] = 0
            if len(band) < 200:
                continue
            taken[band] = True
            nn = nv.copy()
            side = (cams @ nn - dd)
            if np.median(side) < 0:
                nn, dd = -nn, -dd
            u = np.cross([0.0, 1.0, 0.0], nn)
            uu = P[band] @ u
            planes.append({"n": nn, "d": float(dd), "u": u, "u0": float(np.percentile(uu, 1)) - CELL,
                           "u1": float(np.percentile(uu, 99)) + CELL, "support": round(float(area[band].sum()), 2), "splats": int(len(band))})
    return planes


def wall_planes_from_positions(cols: dict, floor_y: float, ceil_y: float, cams: np.ndarray) -> list[dict]:
    """Walls from where opaque splats sit, seen from above (planeseed.walls: peaks along the room's dominant direction
    that the cameras all stay on one side of). For rooms whose splat normals are too noisy for wall_planes:
    a conference room's yaw histogram was flat (no direction above 2 m^2 of 61 m^2 of vertical splat area)."""
    from plypipe import planeseed
    y = cols["y"]
    m = (y > floor_y + 0.3) & (y < ceil_y - 0.3) & (_sig(cols["opacity"]) > MIN_OPACITY)
    idx = np.flatnonzero(m)
    if len(idx) < 500:
        return []
    if len(idx) > 300_000:
        idx = np.random.default_rng(0).choice(idx, 300_000, replace=False)
    P = np.stack([cols["x"][idx], y[idx] - floor_y, cols["z"][idx]], 1)
    C = np.asarray(cams, float).copy()
    C[:, 1] -= floor_y
    old = planeseed.MIN_WALL_PTS
    planeseed.MIN_WALL_PTS = max(old, int(len(idx) * 0.004))   # splat centres are far denser than solve points
    try:
        found = planeseed.walls(P, C, ceil_y - floor_y)
    finally:
        planeseed.MIN_WALL_PTS = old
    out = []
    for w in found:
        n3 = np.array([w["n"][0], 0.0, w["n"][1]])
        n3 /= np.linalg.norm(n3) + 1e-12
        p0 = np.array([w["p0"][0], 0.0, w["p0"][1]])
        p1 = p0 + w["length"] * np.array([w["u"][0], 0.0, w["u"][1]])
        u = np.cross([0.0, 1.0, 0.0], n3)
        a, b = sorted((float(p0 @ u), float(p1 @ u)))
        out.append({"n": n3, "d": float(p0 @ n3), "u": u, "u0": a - CELL, "u1": b + CELL, "support": float(w["points"]),
                    "splats": int(w["points"]), "from": "positions"})
    return out


def plan_wall(cols: dict, plane: dict, floor_y: float, ceil_y: float, cams: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Splats to copy and their 3D offsets for one wall, plus what was found."""
    import cv2
    nv, d, u = plane["n"], plane["d"], plane["u"]
    P = np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float64)
    op = _sig(cols["opacity"])
    s = P @ nv - d                      # signed distance: + towards the cameras
    uu = P @ u
    W = int(math.ceil((plane["u1"] - plane["u0"]) / CELL))
    H = int(math.ceil((ceil_y - floor_y) / CELL))
    if W < 4 or H < 4 or W * H > 8_000_000:
        return np.zeros(0, np.int64), np.zeros((0, 3)), {"why": "wall too small or too large"}
    inside = (uu >= plane["u0"]) & (uu < plane["u1"]) & (P[:, 1] >= floor_y) & (P[:, 1] < ceil_y)
    ci = np.clip(((uu - plane["u0"]) / CELL).astype(int), 0, W - 1)
    cj = np.clip(((P[:, 1] - floor_y) / CELL).astype(int), 0, H - 1)
    # covered: enough opacity within COVER_BAND of the plane, whatever the splats' own orientation (a conference room:
    # normals too noisy to tell facing from not, and the wall's splats spread 10-20 cm off it; the old +-6 cm facing
    # test called 2-18 % of every wall covered, so each wall was one giant hole "running off its end" and never filled)
    facing = np.flatnonzero(inside & (np.abs(s) < COVER_BAND) & (op > 0.05))
    cover = np.bincount(cj[facing] * W + ci[facing], weights=op[facing], minlength=W * H).reshape(H, W)
    own = cover >= 0.3                     # cells with splats of their own: the only ones a hole can copy from
    # a splat is wider than a cell: its opacity counts over the 3 x 3 cells around its centre (15 cm)
    cover = cv2.boxFilter(cover.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    covered = cover >= MIN_COVER
    opaque = inside & (op > 0.5)
    front = np.zeros((H, W), bool)
    f = np.flatnonzero(opaque & (s > BAND) & (s < FRONT_M))
    front[cj[f], ci[f]] = True
    behind = np.zeros((H, W), np.int32)
    b = np.flatnonzero(opaque & (s < -BEHIND_M[0]) & (s > -BEHIND_M[1]))
    np.add.at(behind, (cj[b], ci[b]), 1)
    # a camera that passed through the wall's plane (a doorway walked through): the columns it crossed stay open
    walked = np.zeros(W, bool)
    side = cams @ nv - d
    for a, c in zip(np.flatnonzero(np.sign(side[:-1]) != np.sign(side[1:])), range(len(cams))):
        mid = (cams[a] + cams[a + 1]) / 2
        k = int((mid @ u - plane["u0"]) / CELL)
        if 0 <= k < W:
            walked[max(0, k - 12):k + 13] = True
    unc = (~covered).astype(np.uint8)
    n, lab = cv2.connectedComponents(unc, connectivity=4)
    holes = np.zeros((H, W), bool)
    info = {"cells": int(W * H), "coveredPct": round(float(covered.mean()) * 100, 1), "holes": 0, "kept": {}}
    keep_reason: dict[str, int] = {}
    for c in range(1, n):
        m = lab == c
        area = float(m.sum()) * CELL * CELL
        rows, colsx = np.nonzero(m)
        why = None
        if area < MIN_HOLE:
            continue
        if colsx.min() == 0 or colsx.max() == W - 1:
            why = "runs off the wall's end"
        elif area > MAX_HOLE:
            why = "too large"
        elif front[m].mean() > 0.3:
            why = "hidden behind something"
        elif (behind[m] > 0).mean() > 0.2:
            why = "surface seen behind it (door or window)"
        elif rows.min() <= 1 and (rows.max() - rows.min()) * CELL >= DOOR_H and (colsx.max() - colsx.min()) * CELL >= DOOR_W:
            why = "door-shaped"
        elif walked[colsx].mean() > 0.3:
            why = "the camera walked through here"
        if why:
            keep_reason[why] = keep_reason.get(why, 0) + 1
            continue
        holes |= m
        info["holes"] += 1
    info["kept"] = keep_reason
    if not holes.any():
        return np.zeros(0, np.int64), np.zeros((0, 3)), info
    no_own = (~own).astype(np.uint8)
    _, near_lab = cv2.distanceTransformWithLabels(no_own, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zeros = np.flatnonzero(no_own.ravel() == 0)
    donor = zeros[np.clip(near_lab.ravel() - 1, 0, len(zeros) - 1)]
    k = cj[facing] * W + ci[facing]
    order = np.argsort(k)
    ks = k[order]
    src, off = [], []
    up = np.array([0.0, 1.0, 0.0])
    for h in np.flatnonzero(holes.ravel()):
        dn = donor[h]
        a, z = np.searchsorted(ks, dn), np.searchsorted(ks, dn, side="right")
        members = facing[order[a:z]]
        if not len(members):
            continue
        du, dv = (h % W - dn % W) * CELL, (h // W - dn // W) * CELL
        src.append(members)
        off.append(np.repeat([du * u + dv * up], len(members), axis=0))
    if not src:
        return np.zeros(0, np.int64), np.zeros((0, 3)), info
    info["filledM2"] = round(float(holes.sum()) * CELL * CELL, 2)
    return np.concatenate(src), np.concatenate(off), info


def fill_surfaces(src: Path, dest: Path, cams: np.ndarray, floors: list[float] | None = None, walls: bool = True,
                  ceiling: bool = True, synth: bool = False, synth_guess: bool = False) -> dict:
    """Write src with wall and ceiling holes filled to dest (floors: fill.py). `cams`: camera centres, scene frame.
    synth: where a ceiling was filmed, lay a plain ceiling at its height over the floor's footprint where none was seen.
    synth_guess: also when no ceiling was filmed, at the walls' top edge (bench: 12 cm low on two scenes; off).
    Returns what was done; rep['addedFrom'] is the index of the first added splat in dest."""
    header, cols = read_ply(src)
    floors = floors or [0.0]
    cams = np.asarray(cams, np.float64)
    add_idx, add_off, per = [], [], []
    synth_parts: list[dict] = []
    for fi, fy in enumerate(sorted(floors)):
        top = sorted(floors)[fi + 1] if fi + 1 < len(floors) else None
        level_cams = cams[(cams[:, 1] > fy) & ((cams[:, 1] < top) if top is not None else True)]
        if len(level_cams) < 5:
            level_cams = cams
        cy = ceiling_height(cols, fy, level_cams[:, 1], level_cams[:, [0, 2]])
        rep = {"floorY": fy, "ceilingY": cy, "walls": []}
        filmed_ceiling = cy is not None
        if cy is None:
            cy = wall_top(cols, fy)
            rep["wallTopY"] = cy
            if cy is None:
                rep["why"] = "no ceiling and no walls found"
                per.append(rep)
                continue
            if synth and synth_guess:
                extra, info = synth_ceiling(cols, fy, cy, grow=False)
                rep["synthCeiling"] = info
                if extra:
                    synth_parts.append(extra)
        if ceiling and filmed_ceiling:
            idx, info = floorfill.plan(cols, cy)
            o = info.pop("_off", None)
            rep["ceiling"] = info
            if len(idx):
                add_idx.append(idx)
                add_off.append(np.stack([o[:, 0], np.zeros(len(o)), o[:, 1]], 1))
            if synth:
                extra, sinfo = synth_ceiling(cols, fy, cy)
                rep["synthCeiling"] = sinfo
                if extra:
                    synth_parts.append(extra)
        if walls:
            planes = wall_planes(cols, fy, cy, level_cams)
            if len(planes) < 2:
                planes = wall_planes_from_positions(cols, fy, cy, level_cams) or planes
            for pl in planes:
                idx, off, info = plan_wall(cols, pl, fy, cy, level_cams)
                rep["walls"].append({"normal": np.round(pl["n"], 3).tolist(), "d": round(pl["d"], 3), "lengthM": round(pl["u1"] - pl["u0"], 2),
                                     "supportM2": pl["support"], **info, **({"added": int(len(idx))} if len(idx) else {})})
                if len(idx):
                    add_idx.append(idx)
                    add_off.append(off)
        per.append(rep)
    n0 = len(cols["x"])
    if not add_idx and not synth_parts:
        return {"levels": per, "added": 0, "addedFrom": n0}
    if add_idx:
        idx, off = np.concatenate(add_idx), np.concatenate(add_off)
        if len(idx) > MAX_ADD:
            keep = np.random.default_rng(0).choice(len(idx), MAX_ADD, replace=False)
            idx, off = idx[keep], off[keep]
        new = {p: v[idx].copy() for p, v in cols.items()}
        for a, key in enumerate(("x", "y", "z")):
            new[key] = new[key] + off[:, a].astype(np.float32)
    else:
        new = {p: v[:0].copy() for p, v in cols.items()}
    for part in synth_parts:
        new = {p: np.concatenate([new[p], part[p].astype(new[p].dtype)]) for p in cols}
    idx = new["x"]
    total = n0 + len(idx)
    out_header = "\n".join(f"element vertex {total}" if ln.startswith("element vertex") else ln for ln in header.splitlines()) + "\n"
    with Path(dest).open("wb") as f:
        f.write(out_header.encode("latin-1"))
        np.stack([cols[p] for p in cols], axis=1).astype(np.float32).tofile(f)
        np.stack([new[p] for p in cols], axis=1).astype(np.float32).tofile(f)
    return {"levels": per, "added": int(len(idx)), "addedFrom": n0}
