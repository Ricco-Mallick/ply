# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""ScanNet++ as a scoring reference (bench notes are kept out of the repo with the data). EVALUATION ONLY: non-commercial research data, never shipped.

A scene folder (what pipeline/modal/scannetpp_seed.py keeps under scannetpp/<scene>/raw):
    iphone/rgb.mkv                      the iPhone video (the pipeline's input)
    iphone/colmap/{cameras,images}.txt  the dataset's iPhone poses, in the laser scan's frame (metres)
    scans/mesh_aligned_0.05.ply         the Faro laser mesh
    scans/segments.json                 {"segIndices": [segment id per mesh vertex]}
    scans/segments_anno.json            {"segGroups": [{"label": str, "segments": [ids]}]}

The reference is the laser mesh sampled every CELL metres over its area, each point carrying a class (wall, floor,
ceiling, opening, other) from the annotation. A twin is scored in its own frame: its cameras are matched to the
dataset's by video time (frames_index.json gives each frame's clip second; the dataset's names are frame_<video index>),
a Sim(3) is fitted (mushroom.fit_similarity), and the reference is moved into the twin with it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from plypipe import geometry, mushroom

CELL = 0.02
CLASSES = ("wall", "floor", "ceiling", "opening", "other")
# ScanNet++ labels are free text from annotators; matched on whole words, first group wins
GROUPS = (
    ("opening", ("door", "doorframe", "door frame", "window", "window frame", "windowsill", "glass door", "blinds", "curtain")),
    ("ceiling", ("ceiling", "ceiling light", "ceiling lamp", "ceiling beam")),
    ("floor", ("floor", "carpet", "rug", "floor mat")),
    ("wall", ("wall", "pillar", "column", "partition", "wall panel", "whiteboard", "blackboard", "board", "radiator", "baseboard")),
)


def label_class(label: str) -> str:
    s = " " + re.sub(r"[^a-z ]", " ", str(label).lower()) + " "
    for cls, words in GROUPS:
        if any(f" {w} " in s for w in words):
            return cls
    return "other"


def read_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (N, 3) float64 and triangles (M, 3) int64 of a binary or ascii PLY mesh."""
    from plyfile import PlyData
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    verts = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    f = ply["face"].data
    key = "vertex_indices" if "vertex_indices" in f.dtype.names else f.dtype.names[0]
    faces = np.stack(f[key]).astype(np.int64)
    return verts, faces


def vertex_classes(n_vertices: int, segments: dict, anno: dict) -> np.ndarray:
    """Class index (into CLASSES) of every mesh vertex; unannotated vertices are 'other'."""
    seg = np.asarray(segments["segIndices"], np.int64)
    if len(seg) != n_vertices:
        raise ValueError(f"segments.json has {len(seg)} entries for {n_vertices} vertices")
    seg_cls: dict[int, int] = {}
    for g in anno.get("segGroups", []):
        c = CLASSES.index(label_class(g.get("label", "")))
        for s in g.get("segments", []):
            seg_cls.setdefault(int(s), c)
    other = CLASSES.index("other")
    lut = np.full(int(seg.max()) + 1, other, np.int8)
    for s, c in seg_cls.items():
        if 0 <= s < len(lut):
            lut[s] = c
    return lut[seg]


def sample_surface(verts: np.ndarray, faces: np.ndarray, tcls: np.ndarray, cell: float = CELL, seed: int = 0,
                   limit: int = 3_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Points spread over the mesh's area, about one per cell x cell, with the class of their triangle (tcls);
    then thinned to one per cell (mushroom.thin) so dense and sparse parts of the scan weigh the same."""
    rng = np.random.default_rng(seed)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = rng.poisson(area / (cell * cell) * 2.0)
    tri = np.repeat(np.arange(len(faces)), n)
    if len(tri) > limit * 3:
        tri = rng.choice(tri, limit * 3, replace=False)
    u, v = rng.random(len(tri)), rng.random(len(tri))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[tri] + u[:, None] * (b[tri] - a[tri]) + v[:, None] * (c[tri] - a[tri])
    cls = tcls[tri]
    keys = np.floor(pts / cell).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    if len(first) > limit:
        first = rng.choice(first, limit, replace=False)
    return pts[first], cls[first]


_FRAME = re.compile(r"frame_(\d+)")


def read_gt_cameras(colmap_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(video frame indices, camera centres, forward vectors) of the dataset's iPhone COLMAP model, in the laser frame,
    sorted by index. cameras() returns name order, so the indices are taken in name order too."""
    from plypipe import colmap_txt
    model = colmap_txt.read_model(colmap_dir)
    centres, _, fwds = model.cameras()
    idx = np.array([int(_FRAME.search(im.name).group(1)) for im in sorted(model.images, key=lambda im: im.name)])
    order = np.argsort(idx)
    return idx[order], np.asarray(centres)[order], np.asarray(fwds)[order]


def geometric_classes(verts: np.ndarray, faces: np.ndarray, up: int = 2, wall_m2: float = 1.0, wall_h: float = 1.0) -> np.ndarray:
    """Class of every triangle from geometry alone, for scenes with no annotation (ScanNet++'s scene archives carry none):
    floor = facing up within 12 cm of the floor height, ceiling = facing down within 20 cm of the ceiling height (both the
    strongest horizontal band at their end of the room), wall = vertical and part of a plane (yaw bin x 2 cm offset bin)
    of at least `wall_m2` that spans `wall_h` in height, other = the rest. Openings are not told apart geometrically."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / (2 * area[:, None] + 1e-12)
    ctr = (a + b + c) / 3
    h = ctr[:, up]
    cls = np.full(len(faces), CLASSES.index("other"), np.int8)
    upn = n[:, up]
    horiz = np.abs(upn) > 0.9
    def band(sel):
        if sel.sum() < 10:
            return None
        hh, e = np.histogram(h[sel], bins=np.arange(h[sel].min() - 0.05, h[sel].max() + 0.1, 0.05), weights=area[sel])
        k = int(np.argmax(hh))
        return (e[k] + e[k + 1]) / 2
    mid = (np.percentile(h, 2) + np.percentile(h, 98)) / 2
    fl = band(horiz & (upn > 0) & (h < mid))
    ce = band(horiz & (upn < 0) & (h > mid))
    if fl is not None:
        cls[horiz & (upn > 0) & (np.abs(h - fl) < 0.12)] = CLASSES.index("floor")
    if ce is not None:
        cls[horiz & (upn < 0) & (np.abs(h - ce) < 0.20)] = CLASSES.index("ceiling")
    vert = np.abs(upn) < 0.15
    if vert.any():
        ax = [i for i in range(3) if i != up]
        yaw = np.mod(np.arctan2(n[:, ax[1]], n[:, ax[0]]), np.pi)
        yb = np.round(yaw / np.radians(5)).astype(np.int64) % 36
        dirv = np.stack([np.cos(yb * np.radians(5)), np.sin(yb * np.radians(5))], 1)
        off = np.round((ctr[:, ax[0]] * dirv[:, 0] + ctr[:, ax[1]] * dirv[:, 1]) / 0.04).astype(np.int64)
        key = yb * 1_000_000 + off
        sel = np.flatnonzero(vert)
        uk, inv = np.unique(key[sel], return_inverse=True)
        tot = np.bincount(inv, weights=area[sel])
        lo = np.full(len(uk), np.inf)
        hi = np.full(len(uk), -np.inf)
        np.minimum.at(lo, inv, h[sel])
        np.maximum.at(hi, inv, h[sel])
        ok = (tot >= wall_m2) & (hi - lo >= wall_h)
        cls[sel[ok[inv]]] = CLASSES.index("wall")
    return cls


def build_reference(raw: str | Path, cell: float = CELL) -> tuple[dict, np.ndarray, np.ndarray]:
    """(meta, points, classes) for a fetched scene. Classes come from the annotation when the scene has one, else from
    geometry (geometric_classes). meta has the dataset cameras' video indices and centres."""
    raw = Path(raw)
    verts, faces = read_mesh(raw / "scans" / "mesh_aligned_0.05.ply")
    seg, anno = raw / "scans" / "segments.json", raw / "scans" / "segments_anno.json"
    if seg.exists() and anno.exists():
        vcls = vertex_classes(len(verts), json.loads(seg.read_text()), json.loads(anno.read_text()))
        tcls, source = vcls[faces[:, 0]], "annotation"
    else:
        tcls, source = geometric_classes(verts, faces), "geometry"
    pts, cls = sample_surface(verts, faces, tcls, cell)
    gt_idx, gt_c, gt_f = read_gt_cameras(raw / "iphone" / "colmap")
    dslr = {}
    if (raw / "dslr" / "colmap" / "images.txt").exists():
        from plypipe import colmap_txt
        dm = colmap_txt.read_model(raw / "dslr" / "colmap")
        dc, _, dfw = dm.cameras()
        dslr = {"dslrNames": [Path(im.name).stem for im in sorted(dm.images, key=lambda im: im.name)],
                "dslrCentres": np.round(dc, 5).tolist(), "dslrForwards": np.round(dfw, 4).tolist()}
    meta = {"cellM": cell, "classSource": source, **dslr, "points": int(len(pts)), "classes": {c: int((cls == i).sum()) for i, c in enumerate(CLASSES)},
            "gtFrames": gt_idx.tolist(), "gtCentres": np.round(gt_c, 5).tolist(), "gtForwards": np.round(gt_f, 4).tolist(),
            "bounds": {"min": np.round(verts.min(0), 3).tolist(), "max": np.round(verts.max(0), 3).tolist()}}
    return meta, pts.astype(np.float32), cls.astype(np.int8)


def load_reference(folder: str | Path) -> dict:
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    return {"meta": meta, "points": np.load(folder / "ref_points.npy"), "classes": np.load(folder / "ref_classes.npy"),
            "gtFrames": np.asarray(meta["gtFrames"]), "gtCentres": np.asarray(meta["gtCentres"], float),
            "gtForwards": np.asarray(meta.get("gtForwards") or [], float)}


def twin_to_gt_pairs(job: Path, ref: dict, fps: float, max_gap: int = 30) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(twin centres, dataset centres at the same instant, twin names) for the twin's frames cut from the video. The
    dataset's centre is interpolated between its two nearest posed frames when both are within max_gap video frames."""
    names, centres = mushroom.read_twin_cameras(job / "data" / "sparse" / "0")
    index = {e["frame"]: e for e in json.loads((job / "frames_index.json").read_text())}
    gi, gc = ref["gtFrames"], ref["gtCentres"]
    tw, gt, used = [], [], []
    for n, c in zip(names, centres):
        e = index.get(Path(n).name) or index.get(n)
        if not e or e.get("t") is None:
            continue
        f = float(e["t"]) * fps
        k = int(np.searchsorted(gi, f))
        if k == 0 or k >= len(gi) or gi[k] - gi[k - 1] > max_gap:
            continue
        w = (f - gi[k - 1]) / max(gi[k] - gi[k - 1], 1)
        tw.append(c)
        gt.append((1 - w) * gc[k - 1] + w * gc[k])
        used.append(n)
    return np.asarray(tw, float), np.asarray(gt, float), used


def dslr_pairs(job: Path, ref: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(twin centres, dataset DSLR centres) for a job made from the DSLR photos: plypipe renumbers a photo folder
    000000.jpg ... in name order, so a twin name's number indexes the dataset's sorted names."""
    names, centres = mushroom.read_twin_cameras(job / "data" / "sparse" / "0")
    gt_names = ref["meta"]["dslrNames"]
    gt_c = np.asarray(ref["meta"]["dslrCentres"], float)
    order = sorted(range(len(gt_names)), key=lambda i: gt_names[i])
    if (job / "dslr_names.json").exists():  # a subset of the photos: the twin's numbers index this list instead
        pos = {Path(g).stem: i for i, g in enumerate(gt_names)}
        order = [pos[n] for n in json.loads((job / "dslr_names.json").read_text())]
    tw, gt, used = [], [], []
    for n, c in zip(names, centres):
        st = Path(n).stem
        k = int(st) if st.isdigit() else None
        if k is not None and k < len(order):
            tw.append(c), gt.append(gt_c[order[k]]), used.append(n)
    return np.asarray(tw, float), np.asarray(gt, float), used


def fit(job: Path, ref: dict, fps: float) -> tuple[mushroom.Similarity, dict]:
    """Sim(3) from the dataset's laser frame into the twin's, and the pose scores (ATE after the fit, scale error).
    A twin cut from the iPhone video matches by time; one made from the DSLR photos matches by name."""
    from_video = (job / "frames_index.json").exists() and any(e.get("t") is not None for e in json.loads((job / "frames_index.json").read_text())[:5])
    tw, gt, used = twin_to_gt_pairs(job, ref, fps) if from_video else dslr_pairs(job, ref)
    if len(tw) < 6:
        raise ValueError(f"only {len(tw)} twin frames could be matched to the dataset's poses")
    sim = mushroom.fit_similarity(tw, gt)  # twin -> dataset frame
    err = np.linalg.norm(mushroom.twin_to_reference(sim, tw) - gt, axis=1)
    out = {"matched": int(len(tw)), "inliers": int(sim.inliers.sum()), "ateMedianCm": round(float(np.median(err)) * 100, 1),
           "ateRmsCm": round(float(np.sqrt((err ** 2).mean())) * 100, 1), "scaleErrorPct": round(mushroom.scale_error_pct(sim), 2)}
    return sim, out


def per_class(pred: np.ndarray, ref_pts: np.ndarray, ref_cls: np.ndarray, tau: float = 0.05) -> dict:
    """Recall at tau per class (how much of each kind of surface the twin covers), plus the overall scores."""
    d_ref = geometry.nn_distance(ref_pts, pred)
    out = {"recall": {c: round(float((d_ref[ref_cls == i] < tau).mean()), 4) for i, c in enumerate(CLASSES) if (ref_cls == i).any()}}
    d_pred = geometry.nn_distance(pred, ref_pts)
    out["precision"] = round(float((d_pred < tau).mean()), 4)
    out["chamferM"] = round(float((np.minimum(d_pred, 1).mean() + np.minimum(d_ref, 1).mean()) / 2), 4)
    return out


def splat_points(ply: Path, alpha: float = 0.5, max_points: int = 600_000) -> np.ndarray:
    from plypipe import topview
    s = topview.read_ply(ply)
    keep = s.alpha >= alpha
    pts = np.stack([s.x[keep], s.y[keep], s.z[keep]], axis=1).astype(np.float64)
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
    return pts


def icp_refine(sim: "mushroom.Similarity", twin_pts: np.ndarray, ref_pts: np.ndarray, iters: int = 60,
               max_d: float = 0.25) -> tuple["mushroom.Similarity", dict]:
    """Refine the camera-based Sim(3) by trimmed ICP of the twin's opaque splat centres onto the laser (with scale).
    The camera fit leaves the whole twin a few cm off wherever poses drift; this one asks where the twin's surfaces
    would sit if it were placed as well as it can be. Both are reported: the gap between them is registration, what
    stays after ICP is the twin's own shape error."""
    from scipy.spatial import cKDTree
    tree = cKDTree(ref_pts)
    rng = np.random.default_rng(0)
    src = twin_pts[rng.choice(len(twin_pts), min(60000, len(twin_pts)), replace=False)]
    T = sim.matrix.copy()
    hist = []
    for it in range(iters):
        cur = src @ T[:3, :3].T + T[:3, 3]
        d, j = tree.query(cur, distance_upper_bound=max_d)
        ok = np.isfinite(d)
        if ok.sum() < 500:
            break
        cut = np.percentile(d[ok], 80)
        m = ok & (d <= cut)
        a, b = src[m], ref_pts[j[m]]
        s, R, t = mushroom.umeyama(a, b) if hasattr(mushroom, "umeyama") else _umeyama(a, b)
        T_new = np.eye(4)
        T_new[:3, :3] = s * R
        T_new[:3, 3] = t
        hist.append(round(float(np.median(d[ok])) * 100, 2))
        if np.abs(T_new - T).max() < 1e-5:
            T = T_new
            break
        T = T_new
    sc = float(np.cbrt(np.linalg.det(T[:3, :3])))
    out = mushroom.Similarity(scale=sc, R=T[:3, :3] / sc, t=T[:3, 3], rms=0.0, median=0.0, inliers=np.ones(1, bool), n=1)
    moved = float(np.linalg.norm((src @ T[:3, :3].T + T[:3, 3]) - (src @ sim.matrix[:3, :3].T + sim.matrix[:3, 3]), axis=1).mean())
    return out, {"medianCmByIter": hist[:1] + hist[-1:], "scaleChangePct": round(100 * (sc / sim.scale - 1), 2),
                 "meanShiftCm": round(moved * 100, 1)}


def _umeyama(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (A ** 2).sum(1).mean())
    return s, R, mb - s * R @ ma


def export_transform(ply: str | Path) -> np.ndarray | None:
    """scene.json's transform (p_ply = s R p_twin + t) for a PLY that export (or a fill of its output) wrote in the
    viewer's frame; None for the trained scene.ply, which is in the solve's frame like data/sparse/0."""
    ply = Path(ply)
    sj = ply.parent / "scene.json"
    if ply.name == "scene.ply" or not sj.exists():
        return None
    T = json.loads(sj.read_text()).get("transform")
    if T is None:
        return None
    T = np.asarray(T, float)
    return None if np.allclose(T, np.eye(4)) else T


def splats_to_twin(means: np.ndarray, quats: np.ndarray, log_scales: np.ndarray, T: np.ndarray):
    """Undo export_transform on splat centres, rotations (wxyz) and log-scales. SH bands are not rotated."""
    from plypipe import geometry
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    R = T[:3, :3] / s
    m = (means - T[:3, 3]) @ R / s
    qi = geometry.mat_to_quat(R.T)                      # wxyz
    w0, x0, y0, z0 = qi
    q = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    qn = np.stack([w0 * w - x0 * x - y0 * y - z0 * z, w0 * x + x0 * w + y0 * z - z0 * y,
                   w0 * y - x0 * z + y0 * w + z0 * x, w0 * z + x0 * y - y0 * x + z0 * w], 1)
    return m, qn, log_scales - np.log(s)


def score_job(job: str | Path, ref: dict, fps: float, ply: str | Path | None = None, tau: float = 0.05, icp: bool = False) -> dict:
    """Pose and per-class surface scores of a finished job (its scene.ply, or `ply`, e.g. a filled variant). The splats
    are moved into the laser frame, so tau is in real metres whatever the twin's scale error."""
    job = Path(job)
    sim, poses = fit(job, ref, fps)
    out: dict = {"poses": poses}
    ply = Path(ply) if ply else (job / "scene_clean.ply" if (job / "scene_clean.ply").exists() else job / "scene.ply")
    out["ply"] = ply.name
    if ply.exists():
        raw = splat_points(ply)
        pts = mushroom.twin_to_reference(sim, raw)
        out["surface"] = {"splats": int(len(pts)), **per_class(pts, ref["points"].astype(np.float64), ref["classes"], tau)}
        try:
            out["seen"] = render_scores(ply, sim, ref)
        except Exception as e:  # noqa: BLE001: no GPU, or gsplat missing
            out["seen"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        if icp:
            sim2, info = icp_refine(sim, raw, ref["points"].astype(np.float64))
            pts2 = mushroom.twin_to_reference(sim2, raw)
            out["icp"] = {**info, "surface": per_class(pts2, ref["points"].astype(np.float64), ref["classes"], tau)}
            try:
                out["icp"]["seen"] = render_scores(ply, sim2, ref)
            except Exception as e:  # noqa: BLE001
                out["icp"]["seen"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    return out


# ------------------------------------------------------------------ what a visitor sees (render-based scores)

LOOKS = {"walk": (0.0, 0.0), "up45": (45.0, 0.0), "left90": (0.0, 90.0), "right90": (0.0, -90.0), "down30": (-30.0, 0.0)}
RW, RH, HFOV = 240, 180, 75.0
NEAR_M = 0.2   # a viewer's near plane: what is closer is never drawn


def _look_rotation(fwd: np.ndarray, pitch_deg: float, yaw_deg: float, up_axis: int = 2) -> np.ndarray:
    """World-from-camera rotation (OpenCV camera: x right, y down, z forward) looking along `fwd` turned by yaw about the
    world up and tilted by pitch, with the horizon level (a visitor's view, whatever the phone's roll was)."""
    up = np.zeros(3)
    up[up_axis] = 1.0
    f = fwd - up * (fwd @ up)
    f = f / (np.linalg.norm(f) + 1e-9)
    yaw = np.radians(yaw_deg)
    right0 = np.cross(f, up)
    f = np.cos(yaw) * f - np.sin(yaw) * right0      # positive yaw turns left
    p = np.radians(pitch_deg)
    f = np.cos(p) * f + np.sin(p) * up
    right = np.cross(f, up)
    right /= np.linalg.norm(right) + 1e-9
    down = np.cross(f, right)
    return np.stack([right, down, f], 1)


def _splat_depth(points: np.ndarray, classes: np.ndarray, R: np.ndarray, c: np.ndarray, K: np.ndarray, torch, dev,
                 cell: float = 0.02):
    """Laser depth and class image at RW x RH. Each laser sample stands for a cell x cell patch, so it covers a square
    of radius ceil(0.75 * cell * f / z) pixels (nearest wins): with a fixed 3x3 a near wall's samples landed pixels
    apart and the far side of the room showed through between them, which read as the twin floating in front."""
    P = torch.as_tensor(points, dtype=torch.float32, device=dev)
    pc = (P - torch.as_tensor(c, dtype=torch.float32, device=dev)) @ torch.as_tensor(R, dtype=torch.float32, device=dev)
    z = pc[:, 2]
    ok = z > 0.1
    zc = z.clamp(min=1e-6)
    u = (K[0, 0] * pc[:, 0] / zc + K[0, 2]).round().long()
    v = (K[1, 1] * pc[:, 1] / zc + K[1, 2]).round().long()
    rad = torch.ceil(0.75 * cell * K[0, 0] / zc).clamp(1, 12).long()
    ok &= (u >= -12) & (u < RW + 12) & (v >= -12) & (v < RH + 12)
    cls_t = torch.as_tensor(classes, dtype=torch.long, device=dev)
    depth = torch.full((RH * RW,), float("inf"), device=dev)
    win = torch.full((RH * RW,), -1, dtype=torch.long, device=dev)
    for r in range(1, int(rad[ok].max().item()) + 1 if ok.any() else 1):
        sel = ok & (rad >= r)
        if not sel.any():
            break
        us, vs, zs = u[sel], v[sel], z[sel]
        offs = [(du, dv) for du in range(-r, r + 1) for dv in range(-r, r + 1) if max(abs(du), abs(dv)) == r] if r > 1 else \
               [(du, dv) for du in (-1, 0, 1) for dv in (-1, 0, 1)]
        for du, dv in offs:
            uu, vv = us + du, vs + dv
            m = (uu >= 0) & (uu < RW) & (vv >= 0) & (vv < RH)
            depth.scatter_reduce_(0, vv[m] * RW + uu[m], zs[m], reduce="amin")
    # class: the class of the sample that won each pixel (within 2 cm of the winning depth), written the same way
    idx_all = torch.nonzero(ok).squeeze(1)
    for r in range(1, int(rad[ok].max().item()) + 1 if ok.any() else 1):
        sel = idx_all[rad[idx_all] >= r]
        if not len(sel):
            break
        offs = [(du, dv) for du in range(-r, r + 1) for dv in range(-r, r + 1) if max(abs(du), abs(dv)) == r] if r > 1 else \
               [(du, dv) for du in (-1, 0, 1) for dv in (-1, 0, 1)]
        for du, dv in offs:
            uu, vv = u[sel] + du, v[sel] + dv
            m = (uu >= 0) & (uu < RW) & (vv >= 0) & (vv < RH)
            pix = vv[m] * RW + uu[m]
            near = (z[sel][m] - depth[pix]).abs() < 0.02
            win[pix[near]] = cls_t[sel][m][near]
    return depth.view(RH, RW), win.view(RH, RW)


FAR_LADDER = np.geomspace(0.15, 12.0, 40)   # metres: alpha is rendered with the far plane at each


def render_scores(ply: str | Path, sim: "mushroom.Similarity", ref: dict, views: int = 40, up_axis: int = 2) -> dict:
    """Render the twin from the dataset's own camera positions, as a visitor would look (LOOKS), and compare with the
    laser, per class, by where each ray first turns opaque (accumulated alpha 0.5), which is what the eye reads:
      fog:   the ray is already opaque before the laser surface minus tol (max(10 cm, 8 %)): something stands in front;
      hole:  the ray is still not opaque at the laser surface plus tol: you see past the real surface;
      wrong: either.
    Alpha up to a per-pixel depth comes from rendering alpha with the far plane at each of FAR_LADDER and interpolating
    in log depth (gsplat culls by Gaussian centre, so this is per-splat, not per-sample: close enough at 3 % steps).
    The old expected-depth fog (edFog) is kept beside it: a weighted mean, it reads short wherever faint splats float.
    Needs a GPU (gsplat)."""
    import torch
    from gsplat import rasterization
    from plypipe import clean
    dev = "cuda"
    _, c = clean.read_ply(Path(ply))
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    m_, q_, ls_ = (np.stack([c["x"], c["y"], c["z"]], 1).astype(np.float64), np.stack([c[f"rot_{i}"] for i in range(4)], 1).astype(np.float64),
                   np.stack([c[f"scale_{i}"] for i in range(3)], 1).astype(np.float64))
    means, quats, scales = t(m_), t(q_), torch.exp(t(ls_))
    opac = torch.sigmoid(t(c["opacity"]))
    colors = t(np.stack([c[f"f_dc_{i}"] for i in range(3)], 1))[:, None, :]
    T_inv = sim.inverse()                       # laser -> twin
    sR = T_inv[:3, :3]
    s_inv = float(np.cbrt(np.linalg.det(sR)))   # twin units per metre
    R_l2t = sR / s_inv
    f = RW / 2 / np.tan(np.radians(HFOV / 2))
    K = np.array([[f, 0, RW / 2], [0, f, RH / 2], [0, 0, 1.0]])
    gc, gf = ref["gtCentres"], ref["gtForwards"]
    pick = np.linspace(0, len(gc) - 1, min(views, len(gc))).round().astype(int)
    tallies = {look: np.zeros((len(CLASSES), 5)) for look in LOOKS}   # laser px, holes, wrong, fog, ED-fog
    log_far = torch.log(t(FAR_LADDER))
    for i in pick:
        for look, (pitch, yaw) in LOOKS.items():
            Rw = _look_rotation(gf[i], pitch, yaw, up_axis)
            d_gt, cls = _splat_depth(ref["points"], ref["classes"], Rw, gc[i], K, torch, dev, float(ref["meta"].get("cellM", 0.02)))
            Rt = R_l2t @ Rw                          # twin-from-camera
            ct = (T_inv @ np.r_[gc[i], 1.0])[:3]
            view = np.eye(4)
            view[:3, :3] = Rt.T
            view[:3, 3] = -Rt.T @ ct
            vm, Km = t(view)[None], t(K)[None]
            with torch.no_grad():
                out, _, _ = rasterization(means, quats, scales, opac, colors, vm, Km, RW, RH, sh_degree=0,
                                          render_mode="RGB+ED", rasterize_mode="antialiased", near_plane=NEAR_M * s_inv)
                ladder = []
                for far in FAR_LADDER:
                    _, al, _ = rasterization(means, quats, scales, opac, colors, vm, Km, RW, RH, sh_degree=0,
                                             rasterize_mode="antialiased", near_plane=NEAR_M * s_inv, far_plane=float(far) * s_inv)
                    ladder.append(al[0, ..., 0])
                ladder = torch.stack(ladder, 0)                       # (L, H, W), rising with the far plane
            has = torch.isfinite(d_gt) & (cls >= 0)
            tol = torch.clamp(0.08 * d_gt, min=0.10)

            def alpha_at(d):
                x = torch.log(d.clamp(FAR_LADDER[0], FAR_LADDER[-1]))
                k = torch.searchsorted(log_far, x.reshape(-1)).clamp(1, len(FAR_LADDER) - 1).reshape(d.shape)
                x0, x1 = log_far[k - 1], log_far[k]
                a0 = torch.gather(ladder, 0, (k - 1)[None])[0]
                a1 = torch.gather(ladder, 0, k[None])[0]
                w = ((x - x0) / (x1 - x0)).clamp(0, 1)
                return a0 + w * (a1 - a0)
            dg = torch.where(has, d_gt, torch.ones_like(d_gt))
            fog = has & (alpha_at(dg - tol) >= 0.5)
            hole = has & ~fog & (alpha_at(dg + tol) < 0.5)
            wrong = fog | hole
            ed_fog = has & (out[0, ..., 3] / s_inv < dg - tol)
            for k in range(len(CLASSES)):
                m = cls == k
                tallies[look][k] += [float((has & m).sum()), float((hole & m).sum()), float((wrong & m).sum()),
                                     float((fog & m).sum()), float((ed_fog & m).sum())]
    out = {}
    for look, tab in tallies.items():
        pct = lambda row, j: round(100 * row[j] / max(row[0], 1), 1)  # noqa: E731
        out[look] = {CLASSES[k]: {"px": int(tab[k, 0]), "holePct": pct(tab[k], 1), "wrongPct": pct(tab[k], 2),
                                  "frontPct": pct(tab[k], 3), "edFogPct": pct(tab[k], 4)}
                     for k in range(len(CLASSES)) if tab[k, 0] > 0}
        tot = tab.sum(0)
        out[look]["all"] = {"holePct": pct(tot, 1), "wrongPct": pct(tot, 2), "frontPct": pct(tot, 3), "edFogPct": pct(tot, 4)}
    return out


def identity_sim() -> "mushroom.Similarity":
    return mushroom.Similarity(scale=1.0, R=np.eye(3), t=np.zeros(3), rms=0.0, median=0.0, inliers=np.ones(1, bool), n=1)


def control_ply(ref: dict, dest: Path, mode: str = "laser", seed: int = 0) -> dict:
    """Scorer calibration twins, in the laser frame (score with identity_sim()): 'laser' is the laser points as small
    opaque splats (should score near 0 everywhere); 'gap' also cuts 1 m^2 of wall around 6 wall points near the camera
    path (wrong/hole must rise on walls); 'haze' adds a faint sheet (opacity 0.2) 0.5 m in front of those walls
    (ED-fog jumps, first-opaque fog must barely move); 'fog' adds an opaque sheet there (both must rise)."""
    rng = np.random.default_rng(seed)
    P = ref["points"].astype(np.float32)
    cls = ref["classes"]
    cell = float(ref["meta"].get("cellM", 0.02))
    wall = np.flatnonzero(cls == CLASSES.index("wall"))
    gc = ref["gtCentres"]
    info: dict = {"mode": mode}
    keep = np.ones(len(P), bool)
    extra = np.zeros((0, 3), np.float32)
    extra_op = 0.0
    if mode != "laser" and len(wall):
        from scipy.spatial import cKDTree
        d_cam = cKDTree(gc).query(P[wall])[0]
        near = wall[(d_cam > 0.8) & (d_cam < 2.5)]
        centres = P[rng.choice(near, min(6, len(near)), replace=False)] if len(near) else np.zeros((0, 3))
        info["centres"] = centres.round(2).tolist()
        tree = cKDTree(P)
        for ctr in centres:
            patch = np.array(tree.query_ball_point(ctr, 0.56), int)
            patch = patch[cls[patch] == CLASSES.index("wall")]
            if mode == "gap":
                keep[patch] = False
            else:
                cam = gc[cKDTree(gc).query(ctr)[1]]
                towards = (cam - ctr) / (np.linalg.norm(cam - ctr) + 1e-9)
                extra = np.concatenate([extra, P[patch] + 0.5 * towards[None, :].astype(np.float32)])
        extra_op = 0.2 if mode == "haze" else 0.99
    pts = np.concatenate([P[keep], extra])
    op = np.concatenate([np.full(int(keep.sum()), 0.99), np.full(len(extra), extra_op)]).astype(np.float32)
    n = len(pts)
    logit = np.log(op / (1 - op))
    cols = {"x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2], "f_dc_0": np.zeros(n), "f_dc_1": np.zeros(n), "f_dc_2": np.zeros(n),
            "opacity": logit, "scale_0": np.full(n, np.log(cell * 0.7)), "scale_1": np.full(n, np.log(cell * 0.7)),
            "scale_2": np.full(n, np.log(cell * 0.7)), "rot_0": np.ones(n), "rot_1": np.zeros(n), "rot_2": np.zeros(n), "rot_3": np.zeros(n)}
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(f"property float {k}\n" for k in cols) + "end_header\n"
    with Path(dest).open("wb") as f:
        f.write(head.encode())
        np.stack([np.asarray(v, np.float32) for v in cols.values()], 1).tofile(f)
    info.update({"splats": n, "removed": int((~keep).sum()), "added": int(len(extra))})
    return info


# ------------------------------------------------------------------ off-path photos (the DSLR test set)

def dslr_test_views(raw: str | Path, split: str = "test") -> list[dict]:
    """The scene's DSLR photos of one split (dslr/train_test_lists.json), undistorted: name, photo and mask paths, the
    laser-frame world-from-camera rotation (OpenCV camera) and centre from dslr/colmap, and the pinhole K and size of
    dslr/nerfstudio/transforms_undistorted.json. ScanNet++ takes its DSLR walk apart from the iPhone video, so for a
    twin made from the video these are views the capture never stood at: where haze and view-dependent colour show."""
    from plypipe import colmap_txt
    raw = Path(raw)
    lists = json.loads((raw / "dslr" / "train_test_lists.json").read_text())
    names = set(lists.get(split) or [])
    tr = json.loads((raw / "dslr" / "nerfstudio" / "transforms_undistorted.json").read_text())
    K = np.array([[tr["fl_x"], 0, tr["cx"]], [0, tr["fl_y"], tr["cy"]], [0, 0, 1.0]])
    w, h = int(tr["w"]), int(tr["h"])
    model = colmap_txt.read_model(raw / "dslr" / "colmap")
    out = []
    for im in sorted(model.images, key=lambda i: i.name):
        if Path(im.name).name not in names:
            continue
        Rcw = geometry.quat_to_mat(im.qvec)
        c = -Rcw.T @ np.asarray(im.tvec, float)
        base = Path(im.name).name
        out.append({"name": base, "image": raw / "dslr" / "resized_undistorted_images" / base,
                    "mask": raw / "dslr" / "resized_undistorted_masks" / (Path(base).stem + ".png"),
                    "Rwc": Rcw.T, "centre": c, "K": K, "width": w, "height": h})
    return out


def dslr_pose_check(model_dir: str | Path, raw: str | Path, names: list[str]) -> dict:
    """A camera solve of DSLR photos against the dataset's own poses (dslr/nerfstudio/transforms_undistorted.json, the
    laser frame): one similarity fitted to the camera centres (worst 10% left out of the fit, three times), then each
    view's position error in metres and rotation error in degrees. `names[i]` is the dataset stem of frame i
    (plypipe numbers the photos in sorted order). The check a reprojection error cannot make: a solve can read
    sub-pixel with every short window right to millimetres, yet whole stretches sit metres off."""
    import pycolmap
    tr = json.loads((Path(raw) / "dslr" / "nerfstudio" / "transforms_undistorted.json").read_text())
    gt = {Path(f["file_path"]).stem: np.asarray(f["transform_matrix"], float) for f in tr["frames"] + tr.get("test_frames", [])}
    rec = pycolmap.Reconstruction(str(model_dir))
    P, G, RP, RG, idx = [], [], [], [], []
    for im in rec.images.values():
        if not im.has_pose:
            continue
        i = int(Path(im.name).stem)
        if i >= len(names) or names[i] not in gt:
            continue
        cw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R = np.asarray(cw.rotation.matrix(), float)
        P.append(-R.T @ np.asarray(cw.translation, float))
        RP.append(R.T)
        G.append(gt[names[i]][:3, 3])
        RG.append(gt[names[i]][:3, :3] @ np.diag([1.0, -1.0, -1.0]))   # nerfstudio's OpenGL camera -> OpenCV
        idx.append(i)
    if len(P) < 10:
        return {"error": f"only {len(P)} solved views matched the dataset's poses", "views": len(P), "of": len(names)}
    P, G = np.array(P), np.array(G)
    keep = np.ones(len(P), bool)
    for _ in range(4):
        s, R, t = _umeyama(P[keep], G[keep])
        err = np.linalg.norm((s * (R @ P.T)).T + t - G, axis=1)
        keep = err <= np.quantile(err, 0.9)
    rot = np.array([np.degrees(np.arccos(np.clip((np.trace((R @ rp).T @ rg) - 1) / 2, -1, 1))) for rp, rg in zip(RP, RG)])
    pct = lambda a: {f"p{q}": round(float(np.percentile(a, q)), 4) for q in (50, 90, 95, 99)} | {"max": round(float(a.max()), 4)}
    worst = np.argsort(-err)[:10]
    return {"views": int(len(P)), "of": len(names), "scale": round(float(s), 4), "positionM": pct(err), "rotationDeg": pct(rot),
            "over10cm": int((err > 0.10).sum()), "over1m": int((err > 1.0).sum()),
            "worst": [[int(idx[k]), names[idx[k]], round(float(err[k]), 3), round(float(rot[k]), 2)] for k in worst]}


def view_in_ply_frame(view: np.ndarray, ply_from_twin: np.ndarray | None) -> np.ndarray:
    """A twin-frame view matrix for a PLY written in another frame (export applies scene.json's transform,
    p_ply = s R p_twin + t). Uniformly rescaling camera space leaves the image unchanged, so the result is kept rigid."""
    if ply_from_twin is None:
        return view
    T = np.asarray(ply_from_twin, float)
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    out = s * (view @ np.linalg.inv(T))
    out[3] = [0, 0, 0, 1]
    return out


def laser_view_to_twin(sim: "mushroom.Similarity", Rwc: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """4x4 view matrix (camera-from-world, OpenCV) in the twin's frame for a camera given in the laser frame. The fit's
    scale only changes depth, so the rotation is the laser one turned into the twin's axes."""
    T_inv = sim.inverse()                      # laser -> twin
    sR = T_inv[:3, :3]
    s = float(np.cbrt(np.linalg.det(sR)))
    Rt = (sR / s) @ Rwc                        # twin-from-camera
    ct = (T_inv @ np.r_[centre, 1.0])[:3]
    view = np.eye(4)
    view[:3, :3] = Rt.T
    view[:3, 3] = -Rt.T @ ct
    return view


def colour_correct(render: np.ndarray, photo: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The render through the one affine colour map (3x4, least squares over the valid pixels) that best matches the
    photo: a DSLR photo has its own exposure and white balance, which no twin can know; what is left is detail."""
    x = render[valid].reshape(-1, 3).astype(np.float64)
    y = photo[valid].reshape(-1, 3).astype(np.float64)
    A = np.c_[x, np.ones(len(x))]
    M, *_ = np.linalg.lstsq(A, y, rcond=None)
    flat = np.c_[render.reshape(-1, 3), np.ones(render.shape[0] * render.shape[1])] @ M
    return np.clip(flat.reshape(render.shape), 0.0, 1.0).astype(np.float32)


def read_splats_sh(ply: str | Path) -> dict:
    """Means, quats, scales (activated), opacities (activated) and SH coefficients (N, K, 3) with the degree, from a
    3DGS PLY. f_rest is stored channel by channel (all red bands, then green, then blue)."""
    from plypipe import clean
    _, c = clean.read_ply(Path(ply))
    rest = sorted((k for k in c if k.startswith("f_rest_")), key=lambda k: int(k.split("_")[-1]))
    n = len(c["x"])
    dc = np.stack([c[f"f_dc_{i}"] for i in range(3)], 1)[:, None, :]
    if rest:
        r = np.stack([c[k] for k in rest], 1).reshape(n, 3, len(rest) // 3).transpose(0, 2, 1)
        sh = np.concatenate([dc, r], 1)
    else:
        sh = dc
    return {"means": np.stack([c["x"], c["y"], c["z"]], 1), "quats": np.stack([c[f"rot_{i}"] for i in range(4)], 1),
            "scales": np.exp(np.stack([c[f"scale_{i}"] for i in range(3)], 1)),
            "opacities": 1 / (1 + np.exp(-c["opacity"])), "sh": sh.astype(np.float32),
            "degree": int(round(np.sqrt(sh.shape[1]))) - 1}


def offpath_scores(ply: str | Path, sim: "mushroom.Similarity", views: list[dict], save_dir: str | Path | None = None,
                   save: int = 6, ply_from_twin: np.ndarray | None = None) -> dict:
    """ply_from_twin: the PLY's frame relative to the solve, if it is not the solve's own (None: scene.ply and
    scene_clean.ply are both written in the solve's frame; scene.json's transform is applied by the viewer only).
    Render the twin (all its SH bands, antialiased, black background) at each laser-frame photo in `views`
    (dslr_test_views) and score it against the photo on the photo's valid pixels: PSNR, colour-corrected PSNR, SSIM
    and LPIPS (AlexNet) on the colour-corrected render, and how much is see-through (alpha < 0.5). The first `save`
    pairs are written side by side (render | photo) to save_dir. Needs a GPU (gsplat, torchmetrics)."""
    import cv2
    import torch
    from gsplat import rasterization
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    dev = "cuda"
    s = read_splats_sh(ply)
    T_exp = ply_from_twin
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    means, quats, scales, opac, sh = t(s["means"]), t(s["quats"]), t(s["scales"]), t(s["opacities"]), t(s["sh"])
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(dev)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    rows = []
    for k, v in enumerate(views):
        photo = cv2.imread(str(v["image"]), cv2.IMREAD_COLOR)
        if photo is None:
            continue
        photo = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h, w = photo.shape[:2]
        K = np.array(v["K"], float)
        if (w, h) != (v["width"], v["height"]):  # K is for the transforms' size; scale it to the photo's
            K[0] *= w / v["width"]
            K[1] *= h / v["height"]
        m = cv2.imread(str(v["mask"]), cv2.IMREAD_GRAYSCALE) if Path(v["mask"]).exists() else None
        valid = (m > 127) if m is not None and m.shape == (h, w) else np.ones((h, w), bool)
        view = view_in_ply_frame(laser_view_to_twin(sim, np.asarray(v["Rwc"], float), np.asarray(v["centre"], float)), T_exp)
        with torch.no_grad():
            out, alpha, _ = rasterization(means, quats, scales, opac, sh, t(view)[None], t(K)[None], w, h,
                                          sh_degree=s["degree"], rasterize_mode="antialiased")
        render = out[0].clamp(0, 1).cpu().numpy()
        a = alpha[0, ..., 0].cpu().numpy()
        cc = colour_correct(render, photo, valid)
        vm = valid[..., None]

        def psnr(x):
            mse = float(((x - photo) ** 2)[valid].mean())
            return 10 * np.log10(1.0 / max(mse, 1e-10))
        pt = lambda x: t(np.where(vm, x, 0.0)).permute(2, 0, 1)[None]  # noqa: E731
        with torch.no_grad():
            row = {"name": v["name"], "psnr": round(psnr(render), 2), "ccPsnr": round(psnr(cc), 2),
                   "ssim": round(float(ssim(pt(cc), pt(photo))), 4), "lpips": round(float(lpips(pt(cc), pt(photo))), 4),
                   "seeThroughPct": round(100 * float((a[valid] < 0.5).mean()), 2), "validPct": round(100 * float(valid.mean()), 1)}
        rows.append(row)
        if save_dir and k < save:
            pair = np.concatenate([cc, photo], 1)
            cv2.imwrite(str(Path(save_dir) / f"{k:02d}_{Path(v['name']).stem}.jpg"),
                        cv2.cvtColor((pair * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not rows:
        return {"views": 0}
    mean = lambda key: round(float(np.mean([r[key] for r in rows])), 4)  # noqa: E731
    return {"views": len(rows), "shDegree": s["degree"], "splats": int(len(s["means"])),
            **{key: mean(key) for key in ("psnr", "ccPsnr", "ssim", "lpips", "seeThroughPct")}, "perView": rows}
