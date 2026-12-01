# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Every piece of a split camera solve on one laser scan (route 8c, --scan): one model for training.

A capture filmed as many separate clips (the office: 17 clips, some ceiling-only, some floor-only) often solves as
several COLMAP models. sfm keeps the largest and align registers it onto the scan; the other models are the
"pieces". With a scan they need no overlap with the main model: each piece is registered onto the scan on its own and
so lands in the same frame.

1. collect (sfm, or align on a job solved before this existed): the mapper's other models, cleaned like the main one
   (drop_unanchored, drop_spikes), frames already in the main model or a bigger piece removed, tiny ones skipped
   (fewer than MIN_VIEWS views or MIN_POINTS points). Written as text to colmap/pieces/<k>/ with pieces.json.
2. level: the same floor / gravity / camera-height levelling as the main model (align.level). A piece that sees no
   floor (a ceiling-only clip) gets its scale from how far its cameras sit from what they see, compared with the
   main model.
3. register: a 3D search (turn about the vertical, scale, 3D offset by FFT correlation of occupancy grids, a few
   distinct candidates and the best start per quarter turn), trimmed ICP from each, then the gate: median distance,
   share within 5 cm, points inside the scan, scale, tilt, cameras between floor and ceiling. Two fits that pass
   with different poses (cameras > 30 cm apart) and alike scores (mean distance capped at 10 cm within 20 %) make
   the piece `ambiguous` (a blank ceiling or floor slides anywhere): refused, never guessed.
4. merge: accepted pieces are undistorted (their frames into dense/images, people masks into dense/masks), moved
   into the main model's scene frame and merged with it (colmap_txt.merge) into the model align writes to
   data/sparse/0. dense/pieces.json lists the frames added, so a re-run removes them first.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from plypipe import colmap_txt, geometry

MIN_VIEWS = 15
MIN_POINTS = 300
CELL = 0.25                 # coarse 3D occupancy cell (m)
YAW_STEP = 8.0
SCALE_STEP = 1.07
SCALES_LEVELLED = (0.6, 1.6)    # around a camera-height levelled piece
SCALES_PRIOR = (0.45, 2.2)      # around a piece scaled from the camera-to-surface distance prior
KEEP = 6
GATE_MEDIAN_M = 0.05
GATE_SHARE = 0.5
GATE_INSIDE_SHARE = 0.25
MAX_TILT = 5.0
MAX_TILT_GOOD_FIT = 10.0  # a ceiling- or floor-only piece levels itself badly; a tight scan fit vouches for it
GOOD_FIT_MEDIAN_M, GOOD_FIT_SHARE = 0.03, 0.6
AMBIG_COST = 1.2            # a different pose whose mean distance (capped at 10 cm) is within 20 % of the best
AMBIG_MOVE_M = 0.3          # different pose: cameras moved by more than this (median)
MANIFEST = "pieces.json"


# ---- 1. collect ----------------------------------------------------------------------------------------------------

def pieces_dir(ctx) -> Path:
    return ctx.colmap_dir / "pieces"


def _ordered(ctx) -> tuple[bool, dict | None]:
    from plypipe.stages import sfm
    try:
        source = json.loads((ctx.out / ".done" / "frames.json").read_text()).get("source")
    except (OSError, ValueError):
        source = None
    ordered = source in sfm.ORDERED_SOURCES
    return ordered, (sfm.clip_index(ctx.out) if ordered else None)


def save(ctx, models: dict, main_names: set[str], log=None, exclude=None) -> list[dict]:
    """Clean and write every model but the main one to colmap/pieces/<k>/ (text). Returns the pieces.json entries."""
    from plypipe.stages import sfm
    ordered, clips = _ordered(ctx)
    d = pieces_dir(ctx)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    used = set(main_names)
    out = []
    for key, rec in sorted(models.items(), key=lambda kv: -kv[1].num_reg_images()):
        if rec is exclude:
            continue
        names = {im.name for im in rec.images.values() if im.has_pose}
        if len(names & main_names) > 0.5 * max(len(names), 1):
            continue  # the main model itself (or the model it was cleaned from)
        for im in list(rec.images.values()):
            if im.has_pose and im.name in used:
                rec.deregister_frame(im.frame_id)
        unanchored = sfm.drop_unanchored(rec)
        spikes = sfm.drop_spikes(rec, clip_of=clips) if ordered else []
        views, points = rec.num_reg_images(), rec.num_points3D()
        entry = {"source": str(key), "views": views, "points": points, "dropped": len(unanchored) + len(spikes)}
        if views < MIN_VIEWS or points < MIN_POINTS:
            entry["skipped"] = f"{views} views, {points} points: too small"
            out.append(entry)
            continue
        k = sum(1 for e in out if "dir" in e)
        sub = d / str(k)
        sub.mkdir(parents=True)
        rec.write_text(str(sub))
        entry["dir"] = str(k)
        used |= {im.name for im in rec.images.values() if im.has_pose}
        out.append(entry)
    (d / MANIFEST).write_text(json.dumps({"main": len(main_names), "pieces": out}, indent=1))
    if log:
        log(f"pieces: {sum(1 for e in out if 'dir' in e)} other models kept ({len(out)} besides the main one)")
    return out


def collect(ctx, main_names: set[str], log=None) -> list[dict]:
    """pieces.json entries; built here from colmap/sparse_all or sparse_inc when sfm did not (an older solve)."""
    f = pieces_dir(ctx) / MANIFEST
    if f.is_file():
        j = json.loads(f.read_text())
        if j.get("main") == len(main_names):
            return j["pieces"]
    import pycolmap
    best = None
    for sub in ("sparse_inc", "sparse_all"):
        root = ctx.colmap_dir / sub
        if not root.is_dir():
            continue
        models = {}
        for m in sorted(root.iterdir()):
            if m.is_dir() and m.name.isdigit() and any((m / f"images.{e}").is_file() for e in ("bin", "txt")):
                try:
                    models[m.name] = pycolmap.Reconstruction(str(m))
                except Exception:
                    continue
        if not models:
            continue
        overlap = max(len({im.name for im in r.images.values() if im.has_pose} & main_names) for r in models.values())
        if best is None or overlap > best[0]:
            best = (overlap, sub, models)
    if best is None:
        return []
    return save(ctx, {f"{best[1]}/{k}": v for k, v in best[2].items()}, main_names, log)


# ---- 2. level ------------------------------------------------------------------------------------------------------

def good_points(model, max_err: float = 2.0) -> np.ndarray:
    good = (model.track_len >= 3) & (model.error < max_err)
    return model.xyz[good] if good.sum() >= 200 else model.xyz


def view_distance(model) -> float:
    """Median distance from a point to its nearest camera: a scale reference that needs no floor."""
    from scipy.spatial import cKDTree
    c, _, _ = model.cameras()
    p = model.xyz
    if len(p) > 20000:
        p = p[np.random.default_rng(0).choice(len(p), 20000, replace=False)]
    return float(np.median(cKDTree(c).query(p, k=1)[0]))


def level(model, height_cam: float, ref_distance: float | None) -> tuple[np.ndarray, dict]:
    """World -> levelled frame for one piece (align.level), with a distance-prior scale when there is no floor."""
    from plypipe.stages import align
    centers, ups, fwds = model.cameras()
    pts = good_points(model)
    try:
        T, info, _ = align.level(None, pts, centers, ups, fwds, height_cam)
        ok = info["scaleSource"] == "camera-height-prior" and info["cameraHeightModel"] > 0
    except ValueError:
        up, _ = geometry.gravity_guess(ups, fwds)
        g = up / (np.linalg.norm(up) or 1.0)
        plane = geometry.Plane(normal=g, offset=float(np.percentile(pts @ g, 3.0)), inliers=np.zeros(len(pts), bool), tilt_deg=0.0)
        T, info = geometry.similarity_to_scene(plane, pts, centers, cam_height_m=None)
        ok = False
    if not ok:
        if not ref_distance:
            raise ValueError("no floor under the cameras and no distance reference for the scale")
        lev = colmap_txt.transformed(model, T)
        g = ref_distance / max(view_distance(lev), 1e-9)
        T = np.diag([g, g, g, 1.0]) @ T
        info = {**info, "scale": info["scale"] * g, "scaleSource": "view-distance"}
    elif ref_distance:  # a floor was found, but is its scale believable? (a table top taken for the floor)
        # the view-distance prior is rough (a close-up clip sits nearer its walls than the main walk): it only widens
        # the scale search, it does not replace the camera-height scale
        g = ref_distance / max(view_distance(colmap_txt.transformed(model, T)), 1e-9)
        if not (SCALES_LEVELLED[0] < g < SCALES_LEVELLED[1]):
            info = {**info, "scaleDoubt": round(float(g), 3)}
    return T, info


def scale_range(info: dict) -> tuple:
    """The scale search around a levelled piece: narrow on a believable camera-height scale, wide otherwise."""
    return SCALES_LEVELLED if info["scaleSource"] == "camera-height-prior" and "scaleDoubt" not in info else SCALES_PRIOR


# ---- 3. register ---------------------------------------------------------------------------------------------------

def _yaw(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _grid(p: np.ndarray, lo: np.ndarray, shape: tuple, cell: float) -> np.ndarray:
    ijk = np.floor((p - lo) / cell).astype(np.int64)
    ok = (ijk >= 0).all(1) & (ijk < np.array(shape)).all(1)
    flat = np.ravel_multi_index(tuple(ijk[ok].T), shape)
    return (np.bincount(flat, minlength=int(np.prod(shape))) > 0).reshape(shape).astype(np.float32)


def _pow2(n: int) -> int:
    return int(2 ** math.ceil(math.log2(max(n, 2))))


def coarse3d(video: np.ndarray, scan: np.ndarray, scales: tuple, yaw_step: float = YAW_STEP, cell: float = CELL,
             keep: int = KEEP, camera_y: float | None = None, room_y: tuple | None = None) -> list[dict]:
    """Start poses {s, yaw, t, score} by 3D occupancy correlation: turn about +Y and scale searched, offset from an
    FFT (in all three axes: a piece levelled on a wrong floor still finds its height). With camera_y (the piece's
    median camera height, its own frame) and room_y (scan floor, ceiling), only offsets that put the cameras inside
    the room are considered: a ceiling seen from below is not the floor."""
    import scipy.fft as sfft
    from scipy.ndimage import uniform_filter
    lo_s = scan.min(0) - cell
    ds = np.ceil((scan.max(0) - lo_s) / cell).astype(int) + 1
    c = video.mean(0)
    r = float(np.percentile(np.linalg.norm((video - c)[:, [0, 2]], axis=1), 99.5))
    ylo, yhi = np.percentile(video[:, 1], [0.5, 99.5])
    smax = scales[1]
    dv = np.array([math.ceil(2 * r * smax / cell) + 2, math.ceil(max(yhi - c[1], c[1] - ylo) * 2 * smax / cell) + 2,
                   math.ceil(2 * r * smax / cell) + 2])
    N = tuple(_pow2(int(a + b + 1)) for a, b in zip(ds, dv))
    A = uniform_filter(_grid(scan, lo_s, N, cell), size=3) > 0  # one cell of slack around the scanned surfaces
    FA = sfft.rfftn(A.astype(np.float32), workers=-1)
    out = []
    n_s = int(math.floor(math.log(scales[1] / scales[0]) / math.log(SCALE_STEP))) + 1
    for s in scales[0] * SCALE_STEP ** np.arange(n_s):
        for yaw in np.arange(0.0, 360.0, yaw_step):
            p = ((video - c) @ _yaw(yaw).T) * s
            lo_v = -dv * cell / 2
            B = _grid(p, lo_v, N, cell)
            nb = float(B.sum())
            if nb < 10:
                continue
            corr = sfft.irfftn(FA * np.conj(sfft.rfftn(B, workers=-1)), s=N, workers=-1)
            if camera_y is not None and room_y is not None:
                # camera height in the scan frame for vertical shift k: s (camera_y - c_y) + lo_s - lo_v + k cell
                base = s * (camera_y - c[1]) + lo_s[1] - lo_v[1]
                ks = np.arange(N[1])
                ks = np.where(ks <= ds[1], ks, ks - N[1])
                y = base + ks * cell
                bad = (y < room_y[0] + 0.1) | (y > room_y[1] - 0.1)
                if bad.all():
                    continue
                corr[:, bad, :] = -np.inf
            i = int(np.argmax(corr))
            k = np.array(np.unravel_index(i, N))
            k = np.where(k <= ds, k, k - np.array(N))
            t = lo_s - lo_v + k * cell  # video cell x sits on scan cell x + k
            out.append({"s": float(s), "yaw": float(yaw), "t": t - s * (_yaw(yaw) @ c), "score": float(corr.flat[i]) / math.sqrt(nb)})
    out.sort(key=lambda d: -d["score"])
    picked: list[dict] = []
    for cand in out:
        if all(abs((cand["yaw"] - p["yaw"] + 180) % 360 - 180) > 15 or abs(cand["s"] / p["s"] - 1) > 0.1
               or np.linalg.norm(cand["t"] - p["t"]) > 1.0 for p in picked):
            picked.append(cand)
        if len(picked) == keep:
            break
    for q in range(4):  # the best start in every quarter turn: seeds for telling a real fit from a sliding one
        inq = [d for d in out if q * 90 <= d["yaw"] < (q + 1) * 90]
        if inq and not any(p is inq[0] for p in picked):
            picked.append(inq[0])
    return picked


def _similarity(s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def register_piece(video: np.ndarray, centres: np.ndarray, scan: np.ndarray, scales: tuple, tree=None,
                   log=None) -> tuple[np.ndarray | None, dict]:
    """Levelled piece points -> T onto the scan frame, or None and why (refused / ambiguous)."""
    from scipy.spatial import cKDTree
    from plypipe import scan as scan_mod
    t0 = time.time()
    if len(video) > 30000:
        video = video[np.random.default_rng(0).choice(len(video), 30000, replace=False)]
    tree = tree or cKDTree(scan)
    floor_y, ceil_y = float(np.percentile(scan[:, 1], 0.5)), float(np.percentile(scan[:, 1], 99.5))
    min_inside = int(min(500, 0.5 * len(video)))
    fits = []
    for cand in coarse3d(video, scan, scales, camera_y=float(np.median(centres[:, 1])), room_y=(floor_y, ceil_y)):
        T0 = _similarity(cand["s"], _yaw(cand["yaw"]), cand["t"])
        T, fit = scan_mod.icp(video, scan, T0, tree=tree)
        cy = float(np.median(geometry.apply(T, centres)[:, 1]))
        why = []
        if fit["inside"] < min_inside:
            why.append(f"only {fit['inside']} points inside the scanned area")
        if fit["insideShare"] < GATE_INSIDE_SHARE:
            why.append(f"{fit['insideShare']:.0%} of its points inside the scanned area")
        if fit["medianM"] > GATE_MEDIAN_M:
            why.append(f"median distance {fit['medianM'] * 100:.1f} cm > {GATE_MEDIAN_M * 100:.0f} cm")
        if fit["within5cm"] < GATE_SHARE:
            why.append(f"{fit['within5cm']:.0%} within 5 cm < {GATE_SHARE:.0%}")
        if not (scales[0] * 0.9 <= fit["scale"] <= scales[1] * 1.1):
            why.append(f"scale {fit['scale']:.3f} outside {scales[0]}-{scales[1]}")
        good_fit = fit["medianM"] <= GOOD_FIT_MEDIAN_M and fit["within5cm"] >= GOOD_FIT_SHARE
        if fit["tiltDeg"] > (MAX_TILT_GOOD_FIT if good_fit else MAX_TILT):
            why.append(f"tilted {fit['tiltDeg']:.1f} deg")
        if not (floor_y + 0.1 < cy < ceil_y):
            why.append(f"cameras at {cy:.2f} m, outside the room's height")
        fits.append((T, {**fit, "cameraY": round(cy, 3), "start": {"scale": round(cand["s"], 3), "yawDeg": cand["yaw"],
                                                                    "score": round(cand["score"], 2)},
                         **({"why": "; ".join(why)} if why else {})}))
        if log:
            log(f"piece registration: start yaw {cand['yaw']:.0f} deg scale {cand['s']:.2f} -> median "
                f"{fit['medianM'] * 100:.1f} cm, {fit['within5cm']:.0%} within 5 cm{' (refused: ' + '; '.join(why) + ')' if why else ''}")
    if not fits:
        return None, {"refused": "no start pose: too few points", "seconds": round(time.time() - t0, 1)}
    fits.sort(key=lambda f: (("why" in f[1]), f[1]["costM"], -f[1]["within5cm"]))
    T, fit = fits[0]
    rep = {**{k: v for k, v in fit.items() if k != "why"}, "candidates": [f[1] for f in fits], "seconds": round(time.time() - t0, 1)}
    if "why" in fit:
        rep["refused"] = fit["why"]
        return None, rep
    c0 = geometry.apply(T, centres)
    best_cost = min(f[1]["costM"] for f in fits if "why" not in f[1])
    for T2, f2 in fits:
        if "why" in f2 or f2["costM"] > AMBIG_COST * best_cost + 0.003:
            continue
        if float(np.median(np.linalg.norm(geometry.apply(T2, centres) - c0, axis=1))) > AMBIG_MOVE_M:
            rep["ambiguous"] = True
            rep["refused"] = (f"ambiguous: a different pose fits alike (mean distance {f2['costM'] * 100:.1f} vs "
                              f"{fit['costM'] * 100:.1f} cm, from yaw {f2['start']['yawDeg']:.0f} deg)")
            return None, rep
    return T, rep


# ---- 4. merge ------------------------------------------------------------------------------------------------------

def clear_previous(ctx) -> None:
    """Remove the frames and masks a previous merge added to dense/ (a re-run may accept other pieces)."""
    from plypipe import people
    f = ctx.dense_dir / MANIFEST
    if not f.is_file():
        return
    for name in json.loads(f.read_text()).get("images", []):
        (ctx.dense_dir / "images" / name).unlink(missing_ok=True)
        (ctx.dense_dir / people.MASKS / people.mask_name(name)).unlink(missing_ok=True)
    f.unlink()


def undistort(ctx, sub: Path, log=None) -> tuple[colmap_txt.Model, dict]:
    """Undistort one piece to PINHOLE like the main model: frames into dense/images, masks into dense/masks."""
    import pycolmap
    from plypipe import people
    from plypipe.stages import sfm
    tmp = ctx.dense_dir / "pieces" / sub.name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    pycolmap.undistort_images(str(tmp), str(sub), str(ctx.frames_dir))
    rec = pycolmap.Reconstruction(str(tmp / "sparse"))
    txt = tmp / "sparse_txt"
    txt.mkdir(parents=True, exist_ok=True)
    rec.write_text(str(txt))
    masks = None
    if sfm._masks(ctx) is not None:
        masks = people.undistort_masks(ctx.out, pycolmap.Reconstruction(str(sub)), rec, ctx.dense_dir / people.MASKS)
    (ctx.dense_dir / "images").mkdir(parents=True, exist_ok=True)
    names = []
    for im in rec.images.values():
        src = tmp / "images" / im.name
        if src.is_file():
            os.replace(src, ctx.dense_dir / "images" / im.name)
            names.append(im.name)
    model = colmap_txt.read_model(txt)
    shutil.rmtree(tmp / "images", ignore_errors=True)
    return model, {"images": names, "masks": masks}


def run(ctx, main_model, aligned_main, log=None) -> tuple[colmap_txt.Model | None, dict]:
    """align's hook after the main model registered on the scan: the merged model (None when no piece was accepted)
    and the report {pieces: [...], registeredMerged, images}."""
    from scipy.spatial import cKDTree
    from plypipe import scan as scan_mod
    emit = log or (lambda *a, **k: None)
    main_names = {im.name for im in main_model.images}
    entries = collect(ctx, main_names, emit)
    sc = scan_mod.scene_scan(ctx.opt("scan"), ctx.out)["points"].astype(np.float64)
    tree = cKDTree(sc)
    ref = view_distance(aligned_main)
    height_cam = float(ctx.opt("height_cam", 1.45) or 1.45)
    report, merged_in, added = [], [], []
    for e in entries:
        row = {k: e[k] for k in ("views", "points") if k in e}
        if "dir" not in e:
            report.append({**row, "used": False, "refused": e.get("skipped", "skipped")})
            continue
        sub = pieces_dir(ctx) / e["dir"]
        try:
            m = colmap_txt.read_model(sub)
            T_lev, info = level(m, height_cam, ref)
            lev = colmap_txt.transformed(m, T_lev)
            c, _, _ = lev.cameras()
            scales = scale_range(info)
            emit(f"piece {e['dir']}: {len(m.images)} views, {m.num_points} points, levelled by {info['scaleSource']}")
            Treg, rep = register_piece(good_points(lev), c, sc, scales, tree=tree, log=emit)
        except Exception as ex:  # one bad piece must not cost the others
            report.append({**row, "used": False, "refused": f"{type(ex).__name__}: {str(ex)[:200]}"})
            continue
        r = {**row, "used": Treg is not None, "levelledBy": info["scaleSource"], **({"scaleDoubt": info["scaleDoubt"]} if "scaleDoubt" in info else {}),
             **{k: rep.get(k) for k in ("medianM", "within5cm", "insideShare", "scale", "tiltDeg", "cameraY", "seconds")},
             **({"ambiguous": True} if rep.get("ambiguous") else {}), **({"refused": rep["refused"]} if "refused" in rep else {})}
        if Treg is not None:
            try:
                und, uinfo = undistort(ctx, sub, emit)
                added += uinfo["images"]
                merged_in.append(colmap_txt.transformed(und, Treg @ T_lev))
                r["undistorted"] = len(uinfo["images"])
                if uinfo["masks"]:
                    r["peopleMasks"] = uinfo["masks"]
            except Exception as ex:
                r.update({"used": False, "refused": f"undistort: {type(ex).__name__}: {str(ex)[:200]}"})
        emit(f"piece {e['dir']}: " + ("merged" if r["used"] else f"not used: {r.get('refused')}"))
        report.append(r)
    (ctx.dense_dir / MANIFEST).write_text(json.dumps({"images": added}))
    merged = colmap_txt.merge([aligned_main, *merged_in]) if merged_in else None
    n_frames = len(list(ctx.frames_dir.glob("*.jpg"))) if ctx.frames_dir.is_dir() else None
    return merged, {"pieces": report, "registeredMain": len(aligned_main.images),
                    "registeredMerged": len((merged or aligned_main).images), "images": n_frames}
