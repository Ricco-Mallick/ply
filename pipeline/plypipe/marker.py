# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Printed anchor markers: true scale for the solve, and a fixed point the phone can lock onto for AR.

The sheet (`plypipe marker-sheet`) is an ArUco 4x4 marker of a known printed size. Film it in the first seconds of a
capture (it can stay up: it is one more thing on the wall). After the camera solve:

    detect      every solved, undistorted frame is searched for markers (OpenCV ArUco, Apache-2.0)
    locate      each corner is triangulated from the frames that saw it (linear least squares on the solved poses),
                frames whose reprojection is off by more than MAX_REPROJ_PX dropped and the corner solved again
    check       at least MIN_VIEWS frames, the four sides within SIDE_TOLERANCE of each other, diagonals equal, flat
    moved       a sheet that slipped or was re-hung mid-walk is seen at more than one spot. Sightings are split into
                passes (frame order), each pass placed on its own, passes at the same spot joined; the spot with the
                most views is the marker and the others are reported and left out (pooling them gives a wrong square)
    scale       printed side / triangulated side = metres per model unit

The align stage ranks a marker above the camera-height guess and monocular depth (it is measured), below a length the
team typed in (stages/align.py). scene.json "anchors" carries each marker's corners and pose in the twin's metres,
for the AR coverage overlay and AR navigation (the phone finds the same sheet in its camera and so knows where it is).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from plypipe import colmap_txt, geometry

DICT = "DICT_4X4_50"
SIZE_M = 0.18             # printed black square, outer edge; the sheet says so in print
MIN_VIEWS = 4
MAX_REPROJ_PX = 3.0
SIDE_TOLERANCE = 0.06     # the four triangulated sides within 6 % of their mean
MAX_LONG_SIDE = 1600      # frames are searched at most this size (a 4K frame is shrunk; the corners scaled back)
PASS_GAP = 20             # a sighting more than this many solved frames after the last one starts a new pass
SAME_SPOT = 0.25          # two passes are one placement when their centres are within this share of the side ...
SAME_SPOT_DEG = 10.0      # ... and their faces within this angle


def _detector():
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, p)


def detect_image(img: np.ndarray, det=None) -> dict[int, np.ndarray]:
    """{marker id: 4x2 corner pixels (OpenCV order: top-left, top-right, bottom-right, bottom-left of the printed square)}."""
    import cv2
    det = det or _detector()
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = min(1.0, MAX_LONG_SIDE / max(g.shape[:2]))
    if k < 1:
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    corners, ids, _ = det.detectMarkers(g)
    if ids is None:
        return {}
    return {int(i): (c.reshape(4, 2) / k).astype(np.float64) for i, c in zip(ids.ravel(), corners)}


def _intrinsics(model: colmap_txt.Model) -> np.ndarray:
    cam = [ln.split() for ln in model.cameras_lines if ln and not ln.startswith("#")][0]
    if cam[1] == "PINHOLE":
        fx, fy, cx, cy = map(float, cam[4:8])
    elif cam[1] == "SIMPLE_PINHOLE":
        fx = fy = float(cam[4])
        cx, cy = float(cam[5]), float(cam[6])
    else:
        raise ValueError(f"marker needs the undistorted PINHOLE solve, got {cam[1]}")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def _triangulate(Ps: list[np.ndarray], uv: np.ndarray) -> np.ndarray:
    A = []
    for P, (u, v) in zip(Ps, uv):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    X = np.linalg.svd(np.asarray(A))[2][-1]
    return X[:3] / X[3]


def _reproj(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    x = P @ np.r_[X, 1.0]
    return x[:2] / x[2]


def locate(obs: list[tuple[np.ndarray, np.ndarray]]) -> dict | None:
    """obs: (3x4 projection, 4x2 corner pixels) per frame. Corners in the model frame, or None when they do not hold."""
    if len(obs) < MIN_VIEWS:
        return None
    keep = np.ones(len(obs), bool)
    for _ in range(3):
        if keep.sum() < MIN_VIEWS:
            return None
        Ps = [o[0] for o, k in zip(obs, keep) if k]
        C = np.array([_triangulate(Ps, np.array([o[1][j] for o, k in zip(obs, keep) if k])) for j in range(4)])
        err = np.array([max(np.linalg.norm(_reproj(P, C[j]) - uv[j]) for j in range(4)) for P, uv in obs])
        new = err <= MAX_REPROJ_PX
        if (new == keep).all():
            break
        keep = new
    if keep.sum() < MIN_VIEWS:
        return None
    return {"corners": C, "views": int(keep.sum()), "reprojPx": round(float(np.median(err[keep])), 2)}


def check(C: np.ndarray) -> tuple[bool, dict]:
    sides = np.linalg.norm(C - np.roll(C, -1, axis=0), axis=1)
    diag = np.linalg.norm(C[2] - C[0]), np.linalg.norm(C[3] - C[1])
    n = np.cross(C[1] - C[0], C[3] - C[0])
    n /= max(np.linalg.norm(n), 1e-12)
    flat = float(np.abs((C - C.mean(0)) @ n).max() / sides.mean())
    q = {"sideSpread": round(float(np.ptp(sides) / sides.mean()), 3), "diagRatio": round(float(min(diag) / max(diag)), 3),
         "flatness": round(flat, 3)}
    ok = q["sideSpread"] <= SIDE_TOLERANCE and q["diagRatio"] >= 1 - SIDE_TOLERANCE and flat <= 0.05
    return ok, q


def pose(C: np.ndarray) -> dict:
    """Centre, rotation and normal of a located marker: x along the top edge (left to right as printed), y up the
    sheet, normal x cross y, out of the printed face toward whoever reads it."""
    x = (C[1] - C[0]) + (C[2] - C[3])
    y = (C[0] - C[3]) + (C[1] - C[2])
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    n = np.cross(x, y)
    R = np.stack([x, y, n], 1)
    return {"position": [round(float(v), 4) for v in C.mean(0)], "quaternion": [round(float(v), 6) for v in geometry.mat_to_quat(R)],
            "normal": [round(float(v), 4) for v in n]}


def _same_spot(A: np.ndarray, B: np.ndarray) -> bool:
    side = float(np.mean(np.linalg.norm(A - np.roll(A, -1, axis=0), axis=1)))
    na, nb = np.cross(A[1] - A[0], A[3] - A[0]), np.cross(B[1] - B[0], B[3] - B[0])
    cos = abs(float(na @ nb)) / max(np.linalg.norm(na) * np.linalg.norm(nb), 1e-12)
    return bool(np.linalg.norm(A.mean(0) - B.mean(0)) <= SAME_SPOT * side and cos >= np.cos(np.radians(SAME_SPOT_DEG)))


def _fits(C: np.ndarray, obs: list) -> bool:
    return all(max(np.linalg.norm(_reproj(P, C[j]) - uv[j]) for j in range(4)) <= MAX_REPROJ_PX for P, uv in obs)


def placements(items: list[tuple[int, np.ndarray, np.ndarray]]) -> list[dict]:
    """items: (frame order, 3x4 projection, 4x2 corner pixels) for one marker id. The spots it was seen at, most views
    first, each {"obs", "loc", "first"}: passes of consecutive frames are placed alone and joined when they agree,
    and passes too short to place alone join the spot their corners reproject onto."""
    items = sorted(items, key=lambda t: t[0])
    passes, cur = [], [items[0]]
    for it in items[1:]:
        if it[0] - cur[-1][0] > PASS_GAP:
            passes.append(cur)
            cur = []
        cur.append(it)
    passes.append(cur)
    spots, short = [], []
    for p in passes:
        obs = [(P, uv) for _, P, uv in p]
        loc = locate(obs)
        if loc is None:
            short.append((p[0][0], obs))
            continue
        for sp in spots:
            if _same_spot(sp["loc"]["corners"], loc["corners"]):
                sp["obs"] += obs
                sp["loc"] = locate(sp["obs"]) or sp["loc"]
                break
        else:
            spots.append({"obs": obs, "loc": loc, "first": p[0][0]})
    unplaced = 0
    for first, obs in short:
        for sp in spots:
            if _fits(sp["loc"]["corners"], obs):
                sp["obs"] += obs
                sp["loc"] = locate(sp["obs"]) or sp["loc"]
                break
        else:
            unplaced += len(obs)
    if not spots:   # no pass holds alone (a few photos per pass): all sightings together, as one placement
        obs = [(P, uv) for _, P, uv in items]
        loc = locate(obs)
        spots = [{"obs": obs, "loc": loc, "first": items[0][0]}] if loc else []
    spots.sort(key=lambda sp: (-sp["loc"]["views"], sp["first"]))
    if spots:
        spots[0]["unplaced"] = unplaced
    return spots


def find(model: colmap_txt.Model, images: Path, size_m: float = SIZE_M, log=None) -> list[dict]:
    """Every marker that holds, in the model's frame, with its metres-per-model-unit scale. Strongest (most views) first.
    A marker seen at more than one spot (the sheet moved) keeps the spot with the most views; "moved" lists the rest."""
    import cv2
    K = _intrinsics(model)
    det = _detector()
    order = {im.name: i for i, im in enumerate(sorted(model.images, key=lambda im: im.name))}
    per: dict[int, list] = {}
    for im in model.images:
        p = images / im.name
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        found = detect_image(img, det)
        if not found:
            continue
        R = geometry.quat_to_mat(np.asarray(im.qvec))
        P = K @ np.c_[R, np.asarray(im.tvec)]
        for mid, uv in found.items():
            per.setdefault(mid, []).append((order[im.name], P, uv))
    out = []
    for mid, items in per.items():
        spots = placements(items)
        if not spots:
            if log:
                log(f"marker {mid}: seen in {len(items)} frame(s), could not be placed")
            continue
        got = spots[0]["loc"]
        ok, q = check(got["corners"])
        side = float(np.mean(np.linalg.norm(got["corners"] - np.roll(got["corners"], -1, axis=0), axis=1)))
        scale = size_m / side
        moved = [{"views": sp["loc"]["views"], "offsetM": round(float(np.linalg.norm(sp["loc"]["corners"].mean(0)
                                                                                     - got["corners"].mean(0))) * scale, 3)}
                 for sp in spots[1:]]
        rec = {"id": mid, "sizeM": size_m, "frames": len(items), "views": got["views"], "reprojPx": got["reprojPx"], **q,
               "sideModel": round(side, 6), "scale": round(scale, 6), "ok": ok, "cornersModel": got["corners"].round(6).tolist(),
               "moved": moved, "unplaced": spots[0].get("unplaced", 0)}
        if log:
            log(f"marker {mid}: {got['views']} views, {got['reprojPx']} px, sides within {q['sideSpread'] * 100:.1f} %"
                + ("" if ok else " (rejected: not square or not flat)"))
            for m in moved:
                log(f"marker {mid}: also seen {m['offsetM']:.2f} m away in {m['views']} views (the sheet moved): left out")
            if rec["unplaced"]:
                log(f"marker {mid}: {rec['unplaced']} more sighting(s) fit neither this spot nor another one (moved, or a "
                    "badly placed frame): left out")
        out.append(rec)
    out.sort(key=lambda r: (-r["ok"], -r["views"]))
    return out


def scale_from(markers: list[dict]) -> tuple[float, dict] | None:
    """Metres per model unit from the markers that hold (their median), with what it rests on; None without one."""
    good = [m for m in markers if m["ok"]]
    if not good:
        return None
    s = np.array([m["scale"] for m in good])
    spread = float(np.ptp(s) / np.median(s)) if len(s) > 1 else 0.0
    return float(np.median(s)), {"markers": [m["id"] for m in good], "spread": round(spread, 4)}


def anchors(markers: list[dict], T: np.ndarray) -> list[dict]:
    """scene.json anchors: each good marker's corners and pose after the align transform T (the twin's metres)."""
    out = []
    for m in markers:
        if not m["ok"]:
            continue
        C = geometry.apply(T, np.asarray(m["cornersModel"]))
        out.append({"id": m["id"], "kind": "aruco-4x4", "sizeM": m["sizeM"], "corners": C.round(4).tolist(), **pose(C),
                    "views": m["views"], "reprojPx": m["reprojPx"]})
    return out


def cells(marker_id: int) -> np.ndarray:
    """The marker as a 6x6 grid of booleans (True = black), border included."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    img = cv2.aruco.generateImageMarker(d, marker_id, 60)
    return img.reshape(6, 10, 6, 10)[:, 5, :, 5] < 128


def sheet(path: Path, marker_id: int = 0, size_m: float = SIZE_M) -> Path:
    """An A4 vector PDF with marker `marker_id` at exactly `size_m` (print at 100 %, no "fit to page")."""
    pt = 72 / 0.0254                      # PDF points per metre
    W, H = 595.28, 841.89                 # A4
    side = size_m * pt
    cell = side / 6
    x0, y0 = (W - side) / 2, H - 100 - side
    g = cells(marker_id)
    ops = ["0 g"]
    for r in range(6):
        for c in range(6):
            if g[r, c]:
                ops.append(f"{x0 + c * cell:.3f} {y0 + (5 - r) * cell:.3f} {cell + 0.05:.3f} {cell + 0.05:.3f} re f")
    lines = [f"Ply anchor #{marker_id}   black square {size_m * 100:.1f} cm", "Print at 100 % (no fit to page). Check the square with a ruler.",
             "Tape it flat at the room's entrance, about chest height.", "Film it for 3-4 seconds at the start, from a couple of steps away."]
    ops.append("BT /F1 13 Tf")
    for i, t in enumerate(lines):
        t = t.replace("\\", "").replace("(", "[").replace(")", "]")
        ops.append(f"1 0 0 1 60 {y0 - 40 - i * 22:.2f} Tm ({t}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W} {H}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".encode(),
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    Path(path).write_bytes(bytes(out))
    return Path(path)


def main(args) -> int:
    p = sheet(args.out, args.id, args.size)
    print(json.dumps({"sheet": str(p), "id": args.id, "sizeM": args.size, "dictionary": DICT}))
    return 0
