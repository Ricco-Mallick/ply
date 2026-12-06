# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""align: put the reconstruction in the scene frame the viewer expects.

    right-handed, +Y up, floor plane at y = 0, metres, walls along X / Z,
    origin on the floor under the median camera position.

1. gravity guess = mean of the cameras' up vectors (a phone is held roughly upright);
2. floor = lowest well-supported RANSAC plane within 25 deg of that guess, below the cameras;
3. yaw = dominant (Manhattan) direction of wall/furniture points -> +X;
4. scale = camera-height prior (median camera height above the floor = --height-cam metres).

Where the scale comes from, in the plan's order (section 9): a reference measurement the user entered (2r, scene.json's
`reference`, written by `plypipe rescale`), AR poses (2e, below), monocular depth (2b, priors/priors.json from the
priors stage), the camera-height prior (2a). A monocular result whose frames disagree is not used: 2a stays and
scene.json's `scaleFallback` says why. Without a reference or a priors result none of this runs and nothing changes.

AR scans (frames.py wrote ar_poses.json) replace 1, 2 and 4: a similarity fit of the SfM camera centres onto the phone's
tracked positions gives metric scale and gravity directly (ARCore's 'local-floor' space is +y up with the floor at 0);
the floor height is then refined on the points, and the yaw / origin steps run as usual.

The aligned model is written as text to data/sparse/0 next to data/images (the undistorted
frames), which is exactly gsplat's data_dir layout, so training happens in the scene frame
and the trained PLY needs no further transform.
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np

from plypipe import colmap_txt, geometry, tour
from plypipe.util import Ctx, read_scene, update_scene


def run_stage(ctx: Ctx) -> dict:
    src = ctx.dense_dir / "sparse_txt"
    model = colmap_txt.read_model(src)
    if model.num_points < 100:
        raise RuntimeError(f"only {model.num_points} sparse points; cannot find a floor")
    centers, ups, fwds = model.cameras()
    good = (model.track_len >= 3) & (model.error < float(ctx.opt("max_reproj_px", 2.0)))
    pts = model.xyz[good] if good.sum() >= 200 else model.xyz
    if np.linalg.norm(ups.mean(axis=0)) < 0.3:
        ctx.log.emit("align", "warn", "camera up vectors disagree (rotated video?); floor guess may be poor")
    height_cam = ctx.opt("height_cam", 1.45)
    ar = _ar_transform(ctx, model, centers, pts)
    if ar:
        T, info, plane = ar
    else:
        T, info, plane = level(ctx, pts, centers, ups, fwds, height_cam)

    T, info, extra = _scale_source(ctx, model, T, info)
    aligned = colmap_txt.transformed(model, T)
    from plypipe import pieces as pieces_mod
    from plypipe import scan as scan_mod
    for stale in ("scandepth.json", "scan/init.npz", "scan-fit.png"):  # a re-run whose scan fit fails must not keep the last one's
        (ctx.out / stale).unlink(missing_ok=True)
    pieces_mod.clear_previous(ctx)  # frames an earlier scan merge added to dense/images
    T, info, scan_rep = scan_mod.fuse(ctx, aligned, T, info, good)  # --scan: register onto the laser scan (route 8c)
    if scan_rep and scan_rep.get("used"):
        aligned = colmap_txt.transformed(model, T)
    if scan_rep is not None and not ctx.opt("no_scan_merge"):
        # every other piece of a split solve onto the scan too, merged with this one into one model (plypipe.pieces)
        if scan_rep.get("used"):
            try:
                merged, prep = pieces_mod.run(ctx, model, aligned, lambda msg, **kw: ctx.log.emit("align", "progress", msg, **kw))
            except Exception as e:
                ctx.log.emit("align", "warn", f"scan merge skipped: {type(e).__name__}: {str(e)[:300]}")
                merged, prep = None, {"mergeRefused": f"{type(e).__name__}: {str(e)[:300]}"}
            if merged is not None:
                ctx.log.emit("align", "progress", f"scan merge: {len(merged.images)} views in one model "
                             f"({len(aligned.images)} from the main solve)")
                aligned = merged
        else:
            prep = {"mergeRefused": "the main model did not register on the scan"}
        scan_rep["merge"] = prep
    try:  # measured shell: wall segments through the mid-height band, drawn as an editable layer in the viewer
        from plypipe import shell as shell_mod
        ceiling = float(np.percentile(aligned.xyz[:, 1], 98.0))
        (ctx.out / "shell.json").write_text(json.dumps(shell_mod.build(aligned.xyz, 0.0, ceiling, []), indent=1))
    except Exception as e:
        ctx.log.emit("align", "warn", f"measured shell skipped: {e}")
    out_sparse = ctx.data_dir / "sparse" / "0"
    if out_sparse.exists():
        shutil.rmtree(out_sparse)
    colmap_txt.write_model(aligned, out_sparse)
    # binary too: gsplat <= 1.5.x reads models via rmbrualla's pycolmap, whose text reader is broken on Python 3
    colmap_txt.write_model_bin(aligned, out_sparse)
    img_link = ctx.data_dir / "images"
    if img_link.is_symlink() or img_link.exists():
        if img_link.is_symlink() or img_link.is_file():
            img_link.unlink()
        else:
            shutil.rmtree(img_link)
    try:
        os.symlink(os.path.relpath(ctx.dense_dir / "images", ctx.data_dir), img_link)
    except OSError:  # filesystems without symlinks (some Windows / FUSE mounts)
        shutil.copytree(ctx.dense_dir / "images", img_link)

    if scan_rep is not None:
        (ctx.out / "scan").mkdir(exist_ok=True)
        (ctx.out / "scan" / "registration.json").write_text(json.dumps(scan_rep, indent=1, default=float))
        summary = {k: scan_rep.get(k) for k in ("used", "refused", "medianM", "within5cm", "scale", "inside", "insideShare", "ambiguous")}
        summary.update(scan_rep.get("merge") or {})  # pieces, registeredMain, registeredMerged, images
        if scan_rep.get("used"):
            summary["depth"] = {k: v for k, v in scan_mod.fuse_outputs(ctx, aligned, scan_rep).items() if k != "refused"}
        extra["scan"] = {k: v for k, v in summary.items() if v is not None}
    c2, _, f2 = aligned.cameras()
    good = (aligned.track_len >= 3) & (aligned.error < float(ctx.opt("max_reproj_px", 2.0)))  # aligned may be the merged model
    p2 = aligned.xyz[good] if good.sum() >= 200 else aligned.xyz
    floor_res = np.abs(p2[np.abs(p2[:, 1]) < 0.15][:, 1])
    step = max(1, len(c2) // 200)
    path = [[round(float(v), 3) for v in c] for c in c2[::step]]
    # spawn: first camera, eye height 1.6 m, looking along its horizontal forward direction
    fwd = f2[0].copy()
    fwd[1] = 0
    fwd = fwd / (np.linalg.norm(fwd) or 1)
    # the first camera can sit just outside the reconstructed bounds (drone starts at a doorway): pull the spawn
    # inside, so a visitor starts looking into the room rather than at its wall
    b0 = geometry.robust_bounds(p2)
    def inside(v, lo, hi):
        return float(min(max(v, lo), hi))
    spawn_pos = [inside(float(c2[0][0]), b0["min"][0] + 0.6, b0["max"][0] - 0.6), 1.6,
                 inside(float(c2[0][2]), b0["min"][2] + 0.6, b0["max"][2] - 0.6)]
    spawn = {"position": spawn_pos, "lookAt": [spawn_pos[0] + float(fwd[0]), 1.6, spawn_pos[2] + float(fwd[2])]}
    mk = ctx.out / "markers.json"
    if mk.exists():  # where each printed marker is in the twin, for the phone to lock onto (AR coverage, AR navigation)
        from plypipe import marker as marker_mod
        extra["anchors"] = marker_mod.anchors(json.loads(mk.read_text()), T)
    scene = update_scene(ctx, {
        "version": 1,
        "units": "meters",
        "up": [0, 1, 0],
        "handedness": "right",
        "floorY": 0.0,
        "scale": info["scale"],
        "scaleSource": info["scaleSource"],
        "cameraHeight": float(height_cam) if height_cam else None,
        "transform": T.tolist(),
        "bounds": b0,
        "cameraPath": path,
        "spawn": spawn,
        "tour": tour.build_tour(c2, b0),
        "shell": "shell.json",
        **extra,
    })
    return {"floorInliers": int(plane.inliers.sum()), "floorInlierRatio": float(plane.inliers.mean()),
            "floorTiltDeg": info["floorTiltDeg"], "yawDeg": info["yawDeg"], "scale": info["scale"],
            "scaleSource": info["scaleSource"], "cameraHeightModelUnits": info["cameraHeightModel"],
            "floorResidualMedianM": float(np.median(floor_res)) if floor_res.size else None,
            "bounds": scene["bounds"], **({"gravityFrom": info["gravityFrom"]} if "gravityFrom" in info else {}),
            **({"ar": info["ar"]} if "ar" in info else {}), **extra}


def level(ctx: Ctx | None, pts: np.ndarray, centers: np.ndarray, ups: np.ndarray, fwds: np.ndarray,
          height_cam) -> tuple[np.ndarray, dict, geometry.Plane]:
    """Steps 1, 2 and 4 of the module docstring for one camera solve: gravity guess, floor plane (gravity when the
    plane looks wrong), similarity to the scene frame. ctx carries the log and options (None: defaults, quiet);
    plypipe.pieces levels every other piece of a split solve the same way."""
    up_guess, gravity_from = geometry.gravity_guess(ups, fwds)
    max_tilt = float(ctx.opt("max_tilt_deg", 25.0)) if ctx else 25.0
    plane = geometry.ransac_floor(pts, centers, up_guess, max_tilt_deg=max_tilt)
    # A drone walk sees little floor: RANSAC can latch onto a tilted surface (pews, a slope) and then the whole
    # room is rotated, which tips half of it below y=0. Trust gravity instead when the fit is weak or far off it.
    ratio = float(plane.inliers.mean()) if plane.inliers.size else 0.0
    dev = float(np.degrees(np.arccos(np.clip(plane.normal @ (up_guess / (np.linalg.norm(up_guess) or 1)), -1, 1))))
    if ratio < 0.05 or dev > 12.0:
        g = up_guess / (np.linalg.norm(up_guess) or 1.0)
        h = pts @ g
        floor_h = float(np.percentile(h, 3.0))  # lowest few percent: the floor under the widest spread of points
        inl = np.abs(h - floor_h) < 0.12
        plane = geometry.Plane(normal=g, offset=floor_h, inliers=inl, tilt_deg=0.0)
        if ctx:
            ctx.log.emit("align", "warn", f"floor plane looked wrong (support {ratio:.1%}, {dev:.0f} deg off gravity); "
                                          f"levelled from the cameras' gravity instead")
    T, info = geometry.similarity_to_scene(plane, pts, centers, cam_height_m=float(height_cam) if height_cam else None)
    info["floorPlane"] = "gravity" if float(info.get("floorTiltDeg", 0)) == 0.0 else "ransac"
    info["gravityFrom"] = gravity_from
    return T, info, plane


def _scale_source(ctx: Ctx, model, T: np.ndarray, info: dict) -> tuple[np.ndarray, dict, dict]:
    """T with the scale of the highest-ranked source that has one (module docstring); `extra` is what scene.json and the
    report gain: the spread of a monocular scale, why one was not used, and the scale each source would have given."""
    prior = scene_scale = None
    scene = read_scene(ctx)
    extra: dict = {}
    ref = scene.get("reference") if scene.get("scaleSource") == "reference" else None
    if ref and isinstance(ref.get("scale"), (int, float)) and ref["scale"] > 0:
        w = ref.get("world") or {}
        if w and (w.get("points"), w.get("images")) != (model.num_points, len(model.images)):
            ctx.log.emit("align", "warn", "the reference measurement was made on another camera solve; ignoring it")
            extra.update({"reference": None, "scaleFallback": "the reference measurement belongs to a different camera solve"})
        else:
            prior, scene_scale = "reference", float(ref["scale"])
    markers = _markers(ctx, model)
    if prior is None and info["scaleSource"] != "ar-poses" and markers:
        from plypipe import marker as marker_mod
        got = marker_mod.scale_from(markers)
        if got:
            prior, scene_scale = "marker", got[0]
            extra["markerScale"] = {**got[1], "cameraHeightScale": info["scale"]}
    if prior is None and info["scaleSource"] != "ar-poses":
        from plypipe.stages import priors
        if ctx.opt("priors") and not (ctx.out / priors.RESULT).exists():  # --priors: measure now (GPU); a failure is not the run's
            try:
                priors.run_stage(ctx)
            except Exception as e:
                ctx.log.emit("align", "warn", f"monocular depth scale unavailable: {e}")
                extra["scaleFallback"] = f"monocular depth unavailable: {str(e)[:200]}"
        got = priors.for_align(ctx.out, model)
        if got and "scale" in got:
            prior, scene_scale = "monocular-depth", got["scale"]
            extra["scaleSpread"] = got["spread"]
        elif got:
            ctx.log.emit("align", "warn", f"{got['fallback']}; using the camera-height prior")
            extra["scaleFallback"] = got["fallback"]
        if got:
            extra["scaleCandidates"] = {info["scaleSource"]: info["scale"], **({"monocular-depth": got["scale"]} if "scale" in got else {})}
    if prior is None:
        return T, info, extra
    g = scene_scale / info["scale"] if info["scale"] > 0 else scene_scale
    T = np.diag([g, g, g, 1.0]) @ T  # about the scene origin: the floor stays at y = 0
    info = {**info, "scale": scene_scale, "scaleSource": prior}
    ctx.log.emit("align", "progress", f"scale {scene_scale:.4f} from {prior}")
    return T, info, extra


def _markers(ctx: Ctx, model) -> list[dict]:
    """Printed anchor markers in the undistorted frames (plypipe.marker), saved to markers.json; [] without one.
    Best effort: a failure here is logged and the scale falls through to the next source."""
    from plypipe import marker as marker_mod
    f = ctx.out / "markers.json"
    f.unlink(missing_ok=True)
    if ctx.opt("no_marker"):
        return []
    try:
        found = marker_mod.find(model, ctx.dense_dir / "images", float(ctx.opt("marker_size") or marker_mod.SIZE_M),
                                lambda m: ctx.log.emit("align", "progress", m))
    except Exception as e:  # noqa: BLE001
        ctx.log.emit("align", "warn", f"marker search skipped: {type(e).__name__}: {str(e)[:200]}")
        return []
    if found:
        f.write_text(json.dumps(found, indent=1))
    return found


def _ar_transform(ctx: Ctx, model, centers: np.ndarray, pts: np.ndarray):
    """World -> scene from the phone's tracked poses, or None (no AR scan, too few matches, or a poor fit)."""
    f = ctx.out / "ar_poses.json"
    if not f.exists():
        return None
    names = [im.name for im in sorted(model.images, key=lambda im: im.name)]
    pos = {n: i for i, n in enumerate(names)}
    best = None
    for seg in json.loads(f.read_text())["segments"]:  # separate AR sessions have separate origins: use the best one
        pairs = [(pos[fr["frame"]], fr["m"][12:15]) for fr in seg["frames"] if fr["frame"] in pos]
        if len(pairs) >= 6 and (best is None or len(pairs) > len(best)):
            best = pairs
    if not best:
        ctx.log.emit("align", "warn", "AR poses present but too few frames registered; using the camera-height prior")
        return None
    src = centers[[i for i, _ in best]]
    dst = np.array([p for _, p in best], float)
    s, R, t = geometry.umeyama(src, dst)
    res = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
    if s <= 0 or float(np.median(res)) > float(ctx.opt("ar_max_residual_m", 0.25)):
        ctx.log.emit("align", "warn", f"AR fit too loose (median {np.median(res):.2f} m over {len(best)} frames); using the camera-height prior")
        return None
    T1 = np.eye(4)
    T1[:3, :3] = s * R
    T1[:3, 3] = t
    p1 = (pts @ T1[:3, :3].T) + T1[:3, 3]
    c1 = (centers @ T1[:3, :3].T) + T1[:3, 3]
    # gravity is exact from ARCore; refine the floor height on the points (ARCore's floor guess can be a few cm off)
    plane = geometry.ransac_floor(p1, c1, np.array([0.0, 1.0, 0.0]), max_tilt_deg=6.0)
    T2, info = geometry.similarity_to_scene(plane, p1, c1, cam_height_m=None)
    T = T2 @ T1
    tilt = float(np.degrees(np.arccos(np.clip(plane.normal @ np.array([0.0, 1.0, 0.0]), -1, 1))))
    info.update({"scale": s * info["scale"], "scaleSource": "ar-poses", "floorTiltDeg": tilt,
                 "ar": {"frames": len(best), "residualMedianM": float(np.median(res)), "residualP90M": float(np.percentile(res, 90)), "scale": s}})
    ctx.log.emit("align", "progress", f"AR poses: {len(best)} frames, median fit {np.median(res) * 100:.1f} cm")
    return T, info, plane
