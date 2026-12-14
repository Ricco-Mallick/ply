# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""label: find objects with SAM 3 and place them in 3D -> places.json (the walkthrough's pins, search and AI tint).

1. SAM 3 (facebook/sam3 through transformers, text prompts) runs on up to --label-frames undistorted frames, each frame
   encoded once and asked for every prompt.
2. Lifting needs no depth: each mask keeps the camera-solving points that frame actually observed inside it
   (COLMAP's 2D-3D correspondences), so a detection becomes a set of 3D point ids.
3. Detections of the same class that share points (or sit within 40 cm) are one object; an object needs two frames,
   or one very confident one. Its box is the 10th-90th percentile of its points, after dropping outliers.
4. Every detection (frame, class, score, box, mask as run lengths) is kept in label_detections.jsonl.gz next to
   places.json, so lifting and merging can run again without SAM 3 (plypipe.labels).

With --label-v2 (plypipe.labels has the why and the numbers):
- frames are chosen for coverage, not every k-th: the camera solve's points in 50 cm regions, each wanted from three
  frames and several directions (labels.coverage_order); SAM 3 works down that list until --label-budget seconds or
  --label-frames frames. On the classroom block 450 frames chosen this way see 99 % of the regions, 86 % of them three times;
  the old 112 saw 74 % and 40 %.
- prompts are asked in batches against one vision embedding (plypipe.sam3text), and with --label-prompts auto the
  prompts that found nothing in the first frames are dropped for the rest.
- masks are eroded before lifting, the parts of one thing are merged across frames, classes that name the same thing
  (bench/pew, desk/table, blackboard/whiteboard) merge where they overlap, flat things on one wall and long furniture
  on one line merge where they touch, nothing is kept outside the scene, boxes are gravity-aligned with their yaw from
  the points, names carry the room ("Room 2 · Blackboard"); see labels.finish.
- this stage's places.json is provisional (lifted on the camera solve's points). After training, export lifts the same
  masks on the trained splat's rendered depth (`relift`), keeps the front of each mask's depths so the wall behind
  an object does not drag its box, and drops what fewer than 10 % of the views that should see it found. Without a
  GPU there the provisional places stay.

Needs a GPU, transformers >= 5 and access to the gated facebook/sam3 weights (HF_TOKEN). If any of that is missing the
stage logs a warning and writes an empty places.json: labelling is optional, the twin is not.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from plypipe import labels
from plypipe.labels import CATEGORY, PINNED  # noqa: F401  (the viewer's categories and pins, shared with labels)
from plypipe.util import Ctx

# indoor things worth finding; covers rooms, classrooms, halls and chapels (one prompt per class, singular)
PROMPTS = ["door", "window", "chair", "table", "desk", "bench", "pew", "bed", "sofa", "shelf", "cabinet", "whiteboard",
           "blackboard", "projector screen", "television", "lamp", "potted plant", "altar", "statue", "stained glass window",
           "ceiling fan", "clock", "staircase", "sign", "podium"]
ALWAYS = ("door", "window", "staircase")   # --label-prompts auto never drops these: routes and openings need them
PROBE = 24           # --label-prompts auto: frames every prompt is asked on before the silent ones are dropped
BUDGET_S = 600.0     # --label-v2 default: seconds of SAM 3 (L40S, measured 1.33 s/frame unbatched: ~450 frames)
V2_FRAMES = 800      # --label-v2 default cap on frames


def lift(dets: list[dict], xyz: dict[int, np.ndarray], min_frames: int = 2, solo_score: float = 0.85) -> list[dict]:
    """dets: {cls, score, frame, ids (set of point3D ids)} -> objects {cls, conf, frames, center, half}."""
    objs: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        pts = np.array([xyz[i] for i in d["ids"] if i in xyz])
        if len(pts) < 4:
            continue
        c = np.median(pts, axis=0)
        best, best_s = None, 0.0
        for o in objs:
            if o["cls"] != d["cls"]:
                continue
            j = len(o["ids"] & d["ids"]) / max(1, min(len(o["ids"]), len(d["ids"])))
            near = np.linalg.norm(o["c"] - c) < 0.4
            s = j if j > 0.15 else (0.16 if near else 0)
            if s > best_s:
                best, best_s = o, s
        if best is None:
            objs.append({"cls": d["cls"], "ids": set(d["ids"]), "scores": [d["score"]], "frames": {d["frame"]}, "c": c})
        else:
            best["ids"] |= d["ids"]
            best["scores"].append(d["score"])
            best["frames"].add(d["frame"])
            best["c"] = np.median(np.array([xyz[i] for i in best["ids"] if i in xyz]), axis=0)
    # one physical thing seen as several classes (a table also called "desk" and "podium"): keep the best-supported
    for o in objs:
        o["support"] = len(o["frames"]) * float(np.mean(sorted(o["scores"])[-5:]))
    objs.sort(key=lambda o: -o["support"])
    kept_objs: list[dict] = []
    for o in objs:
        if any(len(o["ids"] & k["ids"]) / max(1, min(len(o["ids"]), len(k["ids"]))) > 0.5 for k in kept_objs):
            continue
        kept_objs.append(o)
    out = []
    for o in kept_objs:
        if len(o["frames"]) < min_frames and max(o["scores"]) < solo_score:
            continue
        p = np.array([xyz[i] for i in o["ids"] if i in xyz])
        med = np.median(p, axis=0)
        mad = np.median(np.abs(p - med), axis=0) + 1e-3
        p = p[(np.abs(p - med) <= 3 * 1.4826 * mad).all(axis=1)]
        if len(p) < 4:
            continue
        lo, hi = np.percentile(p, 10, axis=0), np.percentile(p, 90, axis=0)
        conf = float(np.mean(sorted(o["scores"])[-5:])) * min(1.0, 0.6 + 0.2 * len(o["frames"]))
        out.append({"cls": o["cls"], "conf": round(conf, 3), "frames": len(o["frames"]), "points": len(p),
                    "center": [round(float(v), 3) for v in (lo + hi) / 2], "half": [round(float(max(0.05, v)), 3) for v in (hi - lo) / 2]})
    return out


def places_from(objects: list[dict]) -> list[dict]:
    """Objects -> the viewer's places (names numbered per class, nearest-first order not needed)."""
    n: dict[str, int] = defaultdict(int)
    places = []
    for o in sorted(objects, key=lambda o: (o["cls"], -o["conf"])):
        n[o["cls"]] += 1
        name = o["cls"].capitalize() + (f" {n[o['cls']]}" if n[o["cls"]] > 1 else "")
        places.append({"id": f"{o['cls'].replace(' ', '-')}-{n[o['cls']]}", "name": name, "cat": CATEGORY.get(o["cls"], "Things"), "p": o["center"],
                       "pinned": o["cls"] in PINNED and o["conf"] >= 0.5, "ai": {"cls": o["cls"], "conf": o["conf"], "half": o["half"]}})
    return places


def run_stage(ctx: Ctx) -> dict:
    out_file = ctx.out / "places.json"
    if ctx.opt("no_labels"):
        out_file.write_text(json.dumps({"version": 1, "source": "none", "places": []}))
        return {"skipped": "--no-labels"}
    try:
        import pycolmap
        import torch
        from PIL import Image
        from transformers import Sam3Model, Sam3Processor
    except Exception as e:  # pragma: no cover - GPU image only
        out_file.write_text(json.dumps({"version": 1, "source": "none", "places": []}))
        ctx.log.emit("label", "warn", f"labelling skipped: {e}")
        return {"skipped": str(e)}
    if not torch.cuda.is_available():
        out_file.write_text(json.dumps({"version": 1, "source": "none", "places": []}))
        ctx.log.emit("label", "warn", "labelling skipped: no GPU")
        return {"skipped": "no GPU"}
    rec = pycolmap.Reconstruction(str(ctx.data_dir / "sparse" / "0"))
    xyz = {pid: np.asarray(p.xyz, float) for pid, p in rec.points3D.items()}
    ims = sorted(rec.images.values(), key=lambda im: im.name)
    v2 = bool(ctx.opt("label_v2"))
    if not v2:
        k = max(1, int(np.ceil(len(ims) / int(ctx.opt("label_frames", 120)))))
        ims = ims[::k]
    try:
        from plypipe.people import sam3_dtype
        model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=sam3_dtype(torch)).to("cuda").eval()
        proc = Sam3Processor.from_pretrained("facebook/sam3")
    except Exception as e:  # no access to the gated weights, no network...
        out_file.write_text(json.dumps({"version": 1, "source": "none", "places": []}))
        ctx.log.emit("label", "warn", f"labelling skipped: could not load SAM 3 ({str(e)[:200]})")
        return {"skipped": "weights"}
    det_file = ctx.out / labels.DETECTIONS
    det_file.unlink(missing_ok=True)
    dets: list[dict] = []
    extra: dict = {}
    try:
        if v2:
            dets, ims, extra = _detect_v2(ctx, model, proc, ims, xyz, torch, Image)
        else:
            dets = _detect(ctx, model, proc, ims, torch, Image)
    except Exception as e:  # OOM, an API change, a bad frame...: no labels, but the twin goes on
        ctx.log.emit("label", "warn", f"labelling stopped: {type(e).__name__}: {str(e)[:200]}")
        out_file.write_text(json.dumps({"version": 1, "source": "none", "places": []}))
        return {"skipped": f"{type(e).__name__}"}
    finally:
        del model
        import gc
        gc.collect()
        torch.cuda.empty_cache()  # training runs next in a separate process: give it the whole GPU
    if v2:
        lifted = [{**d, "points": np.array([xyz[i] for i in d["ids"] if i in xyz]).reshape(-1, 3)} for d in dets]
        objects, orep = labels.objects_from(lifted, axis=_axis(ctx), dense=False, floor_y=_floor(ctx))
        places, frep = labels.finish(objects, **_context(ctx))
        write_places(ctx, places, "sam3-sparse")
        return {"frames": len(ims), "detections": len(dets), "objects": len(places), "byClass": frep["byClassOut"],
                "v2": {**extra, "lift": orep, "merge": {k: v for k, v in frep.items() if k not in ("byClassOut",)}}}
    objects = lift(dets, xyz)
    places = places_from(objects)
    write_places(ctx, places, "sam3")
    counts: dict[str, int] = defaultdict(int)
    for o in objects:
        counts[o["cls"]] += 1
    return {"frames": len(ims), "detections": len(dets), "objects": len(objects), "byClass": dict(counts)}


def write_places(ctx: Ctx, places: list[dict], source: str) -> None:
    """places.json, and the measured shell's openings and objects from it (doors and windows become spans along a wall)."""
    (ctx.out / "places.json").write_text(json.dumps({"version": 1, "source": source, "places": places}, indent=1))
    try:
        from plypipe import shell as shell_mod
        sp = ctx.out / "shell.json"
        if sp.exists():
            sh = json.loads(sp.read_text())
            sh["openings"] = shell_mod.openings([dict(pl, cls=(pl.get("ai") or {}).get("cls"), half=(pl.get("ai") or {}).get("half"))
                                                 for pl in places], sh.get("walls") or [])
            sh["objects"] = [{"id": pl["id"], "name": pl["name"], "kind": (pl.get("ai") or {}).get("cls"),
                              "center": pl["p"], "half": (pl.get("ai") or {}).get("half")} for pl in places]
            sp.write_text(json.dumps(sh, indent=1))
    except Exception as e:
        ctx.log.emit("label", "warn", f"openings skipped: {e}")


def _axis(ctx: Ctx) -> float:
    """The building's wall direction as a box yaw (radians), from the measured shell; 0 (the scene's own axes, which
    align squares to the walls) without one."""
    try:
        from plypipe import shell as shell_mod
        walls = json.loads((ctx.out / "shell.json").read_text()).get("walls") or []
        a = shell_mod.main_axis(walls)
        return 0.0 if a is None else -np.radians(a)  # wall angle atan2(dz, dx); a box's yaw turns +x towards -z
    except Exception:
        return 0.0


def _floor(ctx: Ctx) -> float:
    from plypipe.util import read_scene
    return float(read_scene(ctx).get("floorY") or 0.0)


def _context(ctx: Ctx) -> dict:
    """labels.finish's view of the scene: its bounds, the walking grid the viewer finds rooms on, the floor."""
    from plypipe.util import read_scene
    kw: dict = {"bounds": read_scene(ctx).get("bounds"), "floor_y": _floor(ctx)}
    meta_p, png_p = ctx.out / "occupancy.json", ctx.out / "occupancy.png"
    if meta_p.exists() and png_p.exists():
        import cv2
        meta = json.loads(meta_p.read_text())
        img = cv2.imread(str(png_p), cv2.IMREAD_UNCHANGED)
        if img is not None and meta.get("origin"):
            kw["grid"] = (labels.grid_from_png(img), meta)
    return kw


def _observations(im, W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    obs = [(p.xy, p.point3D_id) for p in im.points2D if p.has_point3D()]
    if not obs:
        return np.zeros((0, 2)), np.zeros(0, np.int64)
    uv = np.array([o[0] for o in obs], float)
    ids = np.array([o[1] for o in obs], np.int64)
    ok = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
    return uv[ok], ids[ok]


def _detect(ctx: Ctx, model, proc, ims, torch, Image) -> list[dict]:
    """SAM 3 on each frame (encoded once), every prompt; masks -> the COLMAP point ids observed inside them. Every
    detection is also saved (labels.DETECTIONS)."""
    texts = {p: proc(text=p, return_tensors="pt").to("cuda") for p in PROMPTS}
    dets = []
    thr = float(ctx.opt("label_threshold", 0.5))
    det_file = ctx.out / labels.DETECTIONS
    for n, im in enumerate(ims):
        img = Image.open(ctx.data_dir / "images" / im.name).convert("RGB")
        W, H = img.size
        obs = [(p.xy, p.point3D_id) for p in im.points2D if p.has_point3D()]
        if not obs:
            continue
        uv = np.floor(np.array([o[0] for o in obs])).astype(int)  # COLMAP pixel centres are at +0.5
        ids = np.array([o[1] for o in obs])
        ok = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
        uv, ids = uv[ok], ids[ok]
        inputs = proc(images=img, return_tensors="pt").to("cuda")
        from plypipe.people import sam3_dtype
        dt = sam3_dtype(torch)  # fp32 on a T4 (no bf16 there)
        sw, sh = labels.small_size(W, H)
        keep = []
        with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=dt != torch.float32):
            ve = model.get_vision_features(pixel_values=inputs.pixel_values.to(dt))
            for prompt, t in texts.items():
                outp = model(vision_embeds=ve, input_ids=t.input_ids, attention_mask=t.get("attention_mask"))
                res = proc.post_process_instance_segmentation(outp, threshold=thr, mask_threshold=0.5, target_sizes=[[H, W]])[0]
                for m, sc, bx in zip(res["masks"], res["scores"], res["boxes"]):
                    mm = m.bool().cpu().numpy()
                    keep.append({"cls": prompt, "score": float(sc), "box": bx.float().cpu().numpy().tolist(), "mask": _shrink(mm, sw, sh)})
                    hit = set(ids[mm[uv[:, 1], uv[:, 0]]].tolist())
                    if len(hit) >= 4:
                        dets.append({"cls": prompt, "score": float(sc), "frame": im.name, "ids": hit})
        _save(ctx, det_file, im.name, (W, H), keep)
        if n % 5 == 0:
            ctx.log.emit("label", "progress", f"frame {n + 1}/{len(ims)}", done=n + 1, total=len(ims))
    return dets


def _shrink(mask: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2
    if mask.shape == (h, w):
        return mask
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA if w < mask.shape[1] else cv2.INTER_NEAREST) > 0


def _save(ctx: Ctx, path: Path, frame: str, size, dets: list[dict]) -> None:
    try:
        labels.write_detections(path, frame, size, dets)
    except Exception as e:  # the places still come out; only the re-lift loses this frame
        ctx.log.emit("label", "warn", f"detections of {frame} not saved: {e}")


def prompt_list(ctx: Ctx) -> tuple[list[str], bool]:
    """(prompts, prune): --label-prompts "auto" (default with --label-v2: all, then drop the silent ones after PROBE
    frames), "all", or a comma-separated list of the venue's own things."""
    v = str(ctx.opt("label_prompts") or "auto").strip()
    if v in ("auto", "all"):
        return list(PROMPTS), v == "auto"
    return [p.strip().lower() for p in v.split(",") if p.strip()], False


def _detect_v2(ctx: Ctx, model, proc, ims, xyz, torch, Image) -> tuple[list[dict], list, dict]:
    """SAM 3 down the coverage order (labels.coverage_order) until the time budget or the frame cap runs out, every
    prompt batched against the frame's one vision embedding (plypipe.sam3text). Masks lift on the camera solve's
    points (eroded first) for the provisional places; every mask is saved for the re-lift after training."""
    import time

    from plypipe import sam3text
    t0 = time.time()
    centers, obs_img, obs_xyz = [], [], []
    for k, im in enumerate(ims):
        R = im.cam_from_world().rotation.matrix()
        centers.append(-R.T @ np.asarray(im.cam_from_world().translation))
        for p in im.points2D:
            if p.has_point3D() and p.point3D_id in xyz:
                obs_img.append(k)
                obs_xyz.append(xyz[p.point3D_id])
    order = labels.coverage_order(np.array(centers), np.array(obs_img, np.int64), np.array(obs_xyz).reshape(-1, 3))
    plan_s = round(time.time() - t0, 1)
    budget, cap = float(ctx.opt("label_budget", BUDGET_S)), int(ctx.opt("label_frames", V2_FRAMES))
    prompts_all, prune = prompt_list(ctx)
    enc = sam3text.Prompts(model, proc, prompts_all, torch)
    chunk = 32 if torch.cuda.get_device_capability()[0] >= 8 else 8  # fp32 on a T4: smaller batches
    thr = float(ctx.opt("label_threshold", 0.5))
    det_file = ctx.out / labels.DETECTIONS
    dets: list[dict] = []
    fired: dict[str, int] = defaultdict(int)
    done: list = []
    t_sam = time.time()
    for n, k in enumerate(order):
        el = time.time() - t_sam
        if n >= cap or (n >= min(PROBE, cap) and el > budget):
            break
        if prune and n == PROBE:
            keep = [p for p in enc.prompts if fired[p] or p in ALWAYS]
            if len(keep) < len(enc.prompts):
                ctx.log.emit("label", "progress", f"prompts that found nothing in {PROBE} frames dropped: "
                             f"{', '.join(p for p in enc.prompts if p not in keep)}")
                enc = enc.subset(keep)
        im = ims[k]
        img = Image.open(ctx.data_dir / "images" / im.name).convert("RGB")
        W, H = img.size
        sw, sh = labels.small_size(W, H)
        found = sam3text.detect(model, proc, torch, np.asarray(img), enc, thr, (sw, sh), chunk)
        _save(ctx, det_file, im.name, (W, H), found)
        uv, ids = _observations(im, W, H)
        for d in found:
            fired[d["cls"]] += 1
            hit = labels.lift_sparse(d["mask"], uv, ids, sw / W)
            if len(hit) >= 4:
                dets.append({"cls": d["cls"], "score": d["score"], "frame": im.name, "ids": hit})
        done.append(im)
        if n % 10 == 0:
            ctx.log.emit("label", "progress", f"frame {n + 1} ({el:.0f} s of {budget:.0f})", done=n + 1, total=min(cap, len(order)))
    sam_s = time.time() - t_sam
    extra = {"planSeconds": plan_s, "samSeconds": round(sam_s, 1), "perFrameSeconds": round(sam_s / max(1, len(done)), 2),
             "available": len(ims), "budget": budget, "cap": cap, "prompts": enc.prompts, "dropped": [p for p in prompts_all if p not in enc.prompts],
             "fired": dict(fired)}
    return dets, done, extra


# ------------------------------------------------------------------ after training: the same masks on rendered depth

def label_views(data_dir: Path, names: list[str]) -> list:
    """dense.View for each named frame at the size its masks were kept (labels.small_size), from the aligned model."""
    from plypipe import colmap_txt, dense
    from plypipe.viewer_eval import _quat_to_R

    model = colmap_txt.read_model(Path(data_dir) / "sparse" / "0")
    cams = {}
    for ln in model.cameras_lines:
        if ln and not ln.startswith("#"):
            p = ln.split()
            if p[1] != "PINHOLE":
                return []
            cams[int(p[0])] = (int(p[2]), int(p[3]), *map(float, p[4:8]))
    want = set(names)
    views = []
    for im in sorted(model.images, key=lambda im: im.name):
        if im.name not in want:
            continue
        W, H, fx, fy, cx, cy = cams[im.camera_id]
        w, h = labels.small_size(W, H)
        sx, sy = w / W, h / H
        K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]])
        views.append(dense.View(K, _quat_to_R(np.asarray(im.qvec, float)), np.asarray(im.tvec, float), w, h, im.name))
    return views


def relift(ctx: Ctx, ply: Path) -> dict | None:
    """--label-v2, in export: the saved masks lifted again on the trained splat's depth at each labelled frame
    (plypipe.dense: expected depth, alpha >= 0.9, no silhouette pixels), merged and named again, and kept only where
    enough of the views that should see an object found it. The label stage's places.json is kept as
    places_sparse.json. None when v2 is off; {"used": "sparse", "why"} when it cannot run (no detections, no GPU)."""
    import time

    from plypipe import dense
    if not ctx.opt("label_v2"):
        return None
    t0 = time.time()
    src = ctx.out / labels.DETECTIONS
    if not src.exists():
        return {"used": "sparse", "why": "no saved detections"}
    dets = labels.read_detections(src)
    by_frame: dict[str, list[dict]] = defaultdict(list)
    for d in dets:
        by_frame[d["frame"]].append(d)
    views = label_views(ctx.data_dir, sorted(by_frame))
    rendered = dense.render_views(ply, views) if views else None
    if rendered is None:
        return {"used": "sparse", "why": "needs a GPU with gsplat and PINHOLE cameras"}
    lifted, cams, small = [], {}, {}
    size = (views[0].width, views[0].height)
    for v in rendered:
        D = dense._np(dense.usable_depth(v)).astype(np.float32)
        cams[v.name] = (v.R, v.t, v.K)
        small[v.name] = D[::4, ::4].astype(np.float16)
        for d in by_frame.get(v.name, []):
            pts = labels.lift_depth(labels.rle_decode(d["mask"]), D, v.K, v.R, v.t)
            lifted.append({"cls": d["cls"], "score": d["score"], "frame": v.name, "points": pts})
    objects, orep = labels.objects_from(lifted, axis=_axis(ctx), dense=True, cams=cams, size=size, depth=small, floor_y=_floor(ctx))
    places, frep = labels.finish(objects, **_context(ctx))
    old = ctx.out / "places.json"
    if old.exists():
        old.replace(ctx.out / "places_sparse.json")
    write_places(ctx, places, "sam3-depth")
    return {"used": "depth", "frames": len(cams), "detections": len(dets), "lift": orep, "objects": len(places),
            "byClass": frep["byClassOut"], "dropped": {k: len(v) for k, v in frep["dropped"].items()}, "seconds": round(time.time() - t0, 1)}
