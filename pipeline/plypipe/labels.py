# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""labels: SAM 3 detections -> one box and one name per physical object (merging, boxes, rooms and names of the label stage).

Pure numpy and no model, so the same code runs in the label stage (before training, lifted on the camera solve's points),
in export (after training, lifted on the splat's rendered depth, see `lift_depth`) and as a post-hoc pass over a
places.json that is already published (`consolidate`).

What it answers, measured on the classroom block (job 6efa: 286 places from 112 frames):

* one blackboard was 3-4 places. A wide dark board gives the camera solve few points, and those sit on its frame and its
  chalk ledge; each view sees a different part, so the parts share no points, their centres are more than 40 cm apart and
  the old merge kept them apart. Here a same-class pair is one object when the boxes overlap (intersection over the
  smaller box), or, for flat things on a wall, when they lie in one plane and touch (gap <= ADJ_FLAT). In the frames
  every true same-object pair overlapped and every wrong pair had a gap of 22-45 cm (a whiteboard next to the
  blackboard, a notice board next to it), hence a tolerance of 12 cm.
* "bench" and "pew" (and "desk"/"table", "blackboard"/"whiteboard") are SAM 3 naming the same planks two ways. Synonyms
  (GROUP) merge on overlap only, never on adjacency: a whiteboard 22 cm from a blackboard is a second board.
* a row of benches seen in parts: long furniture merges along its own line (COLINEAR_GAP), never across rows, and
  never longer than MAX_EXTENT.
* windows found 11 m outside the building (the street through the glass): objects whose centre is outside the scene
  bounds are dropped, boxes are clipped to them.
* boxes 10 cm thick from a handful of points: flagged `thin`; floor-standing furniture is extended to the floor, flat
  things are a thin slab on their wall plane.
* names: "Room 2 · Blackboard" when a room has one, "Room 2 · Bench 7" (front to back) when it has many. Rooms are the
  viewer's own (app/src/walk/rooms.ts, ported in `rooms` and checked against it), so the name matches the room chip. A
  merged object keeps the id of its most confident part, so links to it still work.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque

import numpy as np

# ---- classes ------------------------------------------------------------------------------------------------------

CATEGORY = {"door": "Exits", "staircase": "Exits", "chair": "Furniture", "table": "Furniture", "desk": "Furniture",
            "bench": "Furniture", "pew": "Furniture", "bed": "Furniture", "sofa": "Furniture", "podium": "Furniture",
            "altar": "Furniture", "shelf": "Storage", "cabinet": "Storage"}
# shown as pins straight away; the rest are searchable and appear in the AI views
PINNED = {"door", "staircase", "whiteboard", "blackboard", "projector screen", "altar", "statue", "podium", "stained glass window"}
# SAM 3 calls one thing by several names: these merge with each other, but only where their boxes overlap
GROUP = {"bench": "seat", "pew": "seat", "sofa": "seat", "desk": "table", "table": "table", "blackboard": "board",
         "whiteboard": "board", "projector screen": "board", "window": "window", "stained glass window": "window",
         "cabinet": "storage", "shelf": "storage"}
# flat things on a wall: one plane, a thin box
FLAT = {"door", "window", "stained glass window", "blackboard", "whiteboard", "projector screen", "sign", "clock", "television"}
# stand on the floor: the box goes down to it (the camera solve's points sit on tops and edges, not on legs)
FLOOR_STANDING = {"bench", "pew", "desk", "table", "chair", "sofa", "bed", "podium", "altar", "cabinet", "shelf"}
# long furniture: parts in one line are one piece
LONG = {"bench", "pew", "desk", "table", "sofa"}
BOARDS = {"blackboard", "whiteboard", "projector screen"}
# largest horizontal extent one object may have, metres (a merge that would pass it is refused)
MAX_EXTENT = {"bench": 3.2, "pew": 5.0, "desk": 3.2, "table": 3.2, "sofa": 3.0, "chair": 1.0, "door": 2.4, "window": 3.0,
              "stained glass window": 3.0, "blackboard": 5.0, "whiteboard": 3.5, "projector screen": 3.5, "cabinet": 2.5,
              "shelf": 3.0, "ceiling fan": 1.6, "lamp": 1.6, "clock": 0.6, "sign": 1.5, "potted plant": 1.2}
DEFAULT_EXTENT = 3.0

CLAMP = 0.05          # the old lift's floor on a half-size: a box at it on two axes was fit to a handful of points
FLAT_HALF = 0.03      # a flat thing's half-thickness
CONTAIN = 0.5         # intersection over the smaller box: the same object (any class of its GROUP)
ADJ_FLAT = 0.12       # same-class flat things in one plane closer than this along the wall are one object
PLANE_TOL = 0.10      # ...and "one plane" means their plane offsets differ by less than this
COLINEAR_GAP = 0.25   # long furniture: parts on one line closer than this are one piece
COLINEAR_TOL = 0.10   # ...on one line: across-the-line offsets within this, heights within 1.5x it
DOORWAY_GAP = 1.3    # door parts this close are one doorway: two leaves open at the jambs of a 1.2-1.6 m doorway (MAX_EXTENT: 2.4 m)
OUTSIDE = 0.3         # an object whose centre is this far outside the scene bounds was seen through a window
PARTIAL_BOARD = 0.25  # a board box lower than this is its ledge or frame: the board itself had too few points
MAX_PLACES = 400      # the API takes 500 places; leave room for people's own tags


def group(cls: str) -> str:
    return GROUP.get(cls, cls)


def extent_cap(cls: str) -> float:
    return MAX_EXTENT.get(cls, DEFAULT_EXTENT)


# ---- boxes --------------------------------------------------------------------------------------------------------

def _rot(yaw: float) -> np.ndarray:
    """Rotation about +y by yaw (the viewer's convention for an object's local x/z)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def aabb(o: dict) -> tuple[np.ndarray, np.ndarray]:
    """World axis-aligned bounds of an object {center, half, yaw?}."""
    c, h = np.asarray(o["center"], float), np.asarray(o["half"], float)
    yaw = float(o.get("yaw") or 0.0)
    if abs(yaw) > 1e-6:
        h = np.abs(_rot(yaw)) @ h
    return c - h, c + h


def _floored(lo: np.ndarray, hi: np.ndarray, m: float = CLAMP) -> tuple[np.ndarray, np.ndarray]:
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, m)
    return c - h, c + h


def containment(a: dict, b: dict) -> float:
    """Intersection volume over the smaller box (half-sizes floored at CLAMP so thin boxes still have a volume)."""
    la, ha = _floored(*aabb(a))
    lb, hb = _floored(*aabb(b))
    d = np.clip(np.minimum(ha, hb) - np.maximum(la, lb), 0, None)
    return float(d.prod() / max(1e-9, min((ha - la).prod(), (hb - lb).prod())))


def gaps(a: dict, b: dict) -> np.ndarray:
    """Per-axis gap between two boxes (negative = overlap)."""
    la, ha = aabb(a)
    lb, hb = aabb(b)
    return np.maximum(la, lb) - np.minimum(ha, hb)


def thin_axis(o: dict, ratio: float = 1.5) -> int | None:
    """0 (x) or 2 (z): the horizontal axis a flat or long box is thin along, None when it cannot tell."""
    lo, hi = aabb(o)
    hx, hz = (hi - lo)[[0, 2]] / 2
    if hx * ratio <= hz:
        return 0
    if hz * ratio <= hx:
        return 2
    return None


# ---- merging ------------------------------------------------------------------------------------------------------

def _relation(a: dict, b: dict, plane_axis: dict[int, int | None]) -> float:
    """How strongly a and b are one object (0 = not): overlap for anything of one GROUP, plus coplanar touching for
    same-class flat things, collinear for long furniture, any overlap for compact same-class things."""
    ca, cb = a["cls"], b["cls"]
    if group(ca) != group(cb):
        return 0.0
    k = containment(a, b)
    if k >= CONTAIN:
        return k
    g = gaps(a, b)
    if ca == cb == "door" and max(g[0], g[2]) <= DOORWAY_GAP and g[1] <= DOORWAY_GAP:
        return 0.25  # the leaves of one doorway (a double door open inwards is two boxes 0.8-1 m apart)
    if ca in FLAT and ca == cb:
        ax = plane_axis[id(a)] if plane_axis[id(a)] is not None else plane_axis[id(b)]
        if ax is None or (plane_axis[id(b)] is not None and plane_axis[id(b)] != ax):
            return 0.0
        along = 2 - ax  # 0 <-> 2
        off = abs(float(a["center"][ax]) - float(b["center"][ax]))
        if off <= PLANE_TOL and g[along] <= ADJ_FLAT and g[1] <= ADJ_FLAT:
            return 0.4
        return 0.0
    if ca in LONG and cb in LONG:
        ta, tb = thin_axis(a), thin_axis(b)
        ax = ta if ta is not None else tb
        if ax is None or (tb is not None and tb != ax):
            return 0.0
        along = 2 - ax
        off = abs(float(a["center"][ax]) - float(b["center"][ax]))
        if off <= COLINEAR_TOL and abs(float(a["center"][1]) - float(b["center"][1])) <= 1.5 * COLINEAR_TOL and g[along] <= COLINEAR_GAP:
            return 0.3
        return 0.0
    if ca == cb and ca not in LONG and (g <= 0).all():
        return 0.2 + 0.1 * k
    return 0.0


def merge(objs: list[dict]) -> list[list[int]]:
    """Group indices of objs ({cls, conf, center, half, yaw?}) that are one physical object. Pairs are joined
    strongest first, and a join that would make an object longer than its class's MAX_EXTENT (or 3 m tall) is
    refused, so a chain of touching parts cannot grow across a room."""
    n = len(objs)
    plane_axis = {id(o): (thin_axis(o) if o["cls"] in FLAT else None) for o in objs}
    _flat_axes_from_neighbours(objs, plane_axis)
    lo = np.array([aabb(o)[0] for o in objs]).reshape(-1, 3)
    hi = np.array([aabb(o)[1] for o in objs]).reshape(-1, 3)
    pairs = []
    for i in range(n):
        # cheap prefilter: boxes farther apart on any axis than the widest rule allows are never one object
        reach = max(ADJ_FLAT, COLINEAR_GAP, DOORWAY_GAP) + 0.05
        near = np.where(((lo[i + 1:] - hi[i] <= reach) & (lo[i] - hi[i + 1:] <= reach)).all(axis=1))[0] + i + 1
        for j in near:
            s = _relation(objs[i], objs[j], plane_axis)
            if s > 0:
                pairs.append((s, i, int(j)))
    parent = list(range(n))
    box = {i: (lo[i].copy(), hi[i].copy()) for i in range(n)}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s, i, j in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        a, b = find(i), find(j)
        if a == b:
            continue
        l, h = np.minimum(box[a][0], box[b][0]), np.maximum(box[a][1], box[b][1])
        cap = min(extent_cap(objs[i]["cls"]), extent_cap(objs[j]["cls"]))
        if max(h[0] - l[0], h[2] - l[2]) > cap or h[1] - l[1] > 3.0:
            continue
        parent[b] = a
        box[a] = (l, h)
    out: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        out[find(i)].append(i)
    return [sorted(v, key=lambda k: -objs[k]["conf"]) for v in out.values()]


def _flat_axes_from_neighbours(objs: list[dict], plane_axis: dict[int, int | None]) -> None:
    """A flat box too small to tell its wall from (a 10 x 10 cm patch) takes the axis of a same-group flat neighbour
    whose plane it lies in: on the classroom's front wall the patches sit within 4 cm of the board's plane."""
    known = [o for o in objs if o["cls"] in FLAT and plane_axis[id(o)] is not None]
    for o in objs:
        if o["cls"] not in FLAT or plane_axis[id(o)] is not None:
            continue
        best = None
        for k in known:
            if group(k["cls"]) != group(o["cls"]):
                continue
            ax = plane_axis[id(k)]
            off = abs(float(k["center"][ax]) - float(o["center"][ax]))
            g = gaps(k, o)
            if off <= PLANE_TOL and g[2 - ax] <= 0.5 and g[1] <= 0.5 and (best is None or off < best[0]):
                best = (off, ax)
        if best:
            plane_axis[id(o)] = best[1]


def combine(objs: list[dict], members: list[int], floor_y: float = 0.0) -> dict:
    """One object from its parts: the union of their boxes (each part is a percentile box of what one set of views saw,
    so the union is the whole thing), the class with the most confidence behind it, the most confident part's id."""
    parts = [objs[k] for k in members]
    best = parts[0]
    score: Counter = Counter()
    for p in parts:
        score[p["cls"]] += p["conf"]
    cls = score.most_common(1)[0][0]
    lo = np.min([aabb(p)[0] for p in parts], axis=0)
    hi = np.max([aabb(p)[1] for p in parts], axis=0)
    flags = {f for p in parts for f in p.get("flags", [])} - {"thin"}
    o = {"cls": cls, "conf": round(max(p["conf"] for p in parts), 3), "center": ((lo + hi) / 2).tolist(), "half": ((hi - lo) / 2).tolist(),
         "id": best.get("id"), "merged": [p.get("id") for p in parts[1:] if p.get("id")], "flags": sorted(flags),
         "frames": sum(int(p.get("frames") or 0) for p in parts) or None}
    if is_thin(o):  # still a sliver after the union: too few points behind every part
        o["flags"] = sorted(flags | {"thin"})
    if cls in FLAT:
        ax = thin_axis({"center": o["center"], "half": o["half"]})
        if ax is not None:
            w = np.array([p["conf"] for p in parts])
            planes = np.array([p["center"][ax] for p in parts])
            o["center"][ax] = float(_weighted_median(planes, w))
            o["half"][ax] = FLAT_HALF
    if cls in BOARDS and 2 * o["half"][1] < PARTIAL_BOARD:
        o["flags"] = sorted(set(o["flags"]) | {"partial"})  # a chalk ledge or a frame edge: where it is, not how big
    if cls in FLOOR_STANDING and lo[1] < 1.0 and lo[1] > floor_y:
        o["half"][1] = (hi[1] - floor_y) / 2
        o["center"][1] = (hi[1] + floor_y) / 2
    return o


def _weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, cw[-1] / 2)])


def is_thin(o: dict) -> bool:
    """Fit to too few points: two half-sizes at the old lift's floor (a flat thing's own thin axis not counted)."""
    h = np.asarray(o["half"], float)
    at = h <= CLAMP + 1e-3
    if o["cls"] in FLAT:
        ax = thin_axis(o)
        if ax is not None:
            at[ax] = False
    return int(at.sum()) >= 2


def inside(o: dict, bounds: dict | None, margin: float = OUTSIDE) -> bool:
    if not bounds:
        return True
    c = np.asarray(o["center"], float)
    lo, hi = np.asarray(bounds["min"], float) - margin, np.asarray(bounds["max"], float) + margin
    return bool(((c >= lo) & (c <= hi)).all())


def clip(o: dict, bounds: dict | None, margin: float = 0.1) -> dict:
    """The box cut to the scene bounds (axis-aligned boxes only; a yawed box is left as it is)."""
    if not bounds or abs(float(o.get("yaw") or 0)) > 1e-6:
        return o
    lo, hi = aabb(o)
    blo, bhi = np.asarray(bounds["min"], float) - margin, np.asarray(bounds["max"], float) + margin
    lo, hi = np.clip(lo, blo, bhi), np.clip(hi, blo, bhi)
    hi = np.maximum(hi, lo + 2 * FLAT_HALF)
    return {**o, "center": ((lo + hi) / 2).tolist(), "half": ((hi - lo) / 2).tolist()}


# ---- rooms (app/src/walk/rooms.ts findRooms, cell for cell) -------------------------------------------------------

MIN_ROOM_M2, WIDE_OPENING_M = 1.5, 1.5


def _chamfer(free: np.ndarray) -> np.ndarray:
    """rooms.ts distance(): two-pass chamfer (1, sqrt 2) to the nearest non-free cell, the grid's edge counting as 1."""
    h, w = free.shape
    INF, a, b = 1e9, 1.0, math.sqrt(2)
    d = np.where(free, INF, 0.0).tolist()
    for j in range(h):
        row, up = d[j], d[j - 1] if j > 0 else None
        for i in range(w):
            if not row[i]:
                continue
            v = row[i]
            v = min(v, row[i - 1] + a if i > 0 else 1, up[i] + a if up else 1, up[i - 1] + b if up and i > 0 else 1,
                    up[i + 1] + b if up and i < w - 1 else 1)
            row[i] = v
    for j in range(h - 1, -1, -1):
        row, dn = d[j], d[j + 1] if j < h - 1 else None
        for i in range(w - 1, -1, -1):
            if not row[i]:
                continue
            v = row[i]
            v = min(v, row[i + 1] + a if i < w - 1 else 1, dn[i] + a if dn else 1, dn[i + 1] + b if dn and i < w - 1 else 1,
                    dn[i - 1] + b if dn and i > 0 else 1)
            row[i] = v
    return np.array(d, np.float64)


def _nbrs(k: int, w: int, h: int):
    i, j = k % w, k // w
    if i > 0:
        yield k - 1
    if i < w - 1:
        yield k + 1
    if j > 0:
        yield k - w
    if j < h - 1:
        yield k + w


def rooms(blocked: np.ndarray, cell: float) -> tuple[np.ndarray, int]:
    """The viewer's rooms on a walking grid (rows = z, columns = x, True = blocked, which in the viewer is every pixel
    darker than 128: blocked and unknown): an (h, w) array of room ids (-1 elsewhere) numbered as the viewer numbers
    them (largest first, "Room 1" is id 0), and their count. A line-for-line port of findRooms in app/src/walk/rooms.ts
    (cores at the largest clearance that splits the floor, grown breadth-first, joined across openings wider than 1.5 m,
    rooms under 1.5 m2 given to the neighbour they touch most); tests/test_labels.py checks it against the app's own."""
    h, w = blocked.shape
    n = w * h
    data = blocked.reshape(-1).astype(bool)
    outside = np.zeros(n, bool)
    q = deque()
    for i in range(w):
        for k in (i, (h - 1) * w + i):
            if data[k] and not outside[k]:
                outside[k] = True
                q.append(k)
    for j in range(h):
        for k in (j * w, j * w + w - 1):
            if data[k] and not outside[k]:
                outside[k] = True
                q.append(k)
    while q:
        k = q.popleft()
        for nk in _nbrs(k, w, h):
            if data[nk] and not outside[nk]:
                outside[nk] = True
                q.append(nk)
    free = ~outside
    d = _chamfer(free.reshape(h, w)).reshape(-1)
    min_cells = max(4, int(math.floor(MIN_ROOM_M2 / (cell * cell) + 0.5)))
    label, cores = np.full(n, -1, np.int64), 0
    for m in (1.2, 1.0, 0.85, 0.7, 0.55, 0.45, 0.35):
        t = m / cell
        lab = np.full(n, -1, np.int64)
        c = 0
        for s in np.flatnonzero(d >= t):
            if lab[s] != -1:
                continue
            qq, lab[s] = [s], c
            qh = 0
            while qh < len(qq):
                k = qq[qh]
                qh += 1
                for nk in _nbrs(k, w, h):
                    if lab[nk] < 0 and d[nk] >= t:
                        lab[nk] = c
                        qq.append(nk)
            if len(qq) * cell * cell < 0.25:
                lab[qq] = -2
                continue
            c += 1
        lab[lab == -2] = -1
        if c >= 1:
            label, cores = lab, c
            if c >= 2 or m <= 0.55:
                break
    if not cores:
        return label.reshape(h, w), 0
    q = deque(int(k) for k in np.flatnonzero(label >= 0))
    while q:
        k = q.popleft()
        for nk in _nbrs(k, w, h):
            if free[nk] and label[nk] < 0:
                label[nk] = label[k]
                q.append(nk)
    L = label.reshape(h, w)
    for _ in range(4):
        border: dict[tuple[int, int], int] = {}
        for j in range(h):
            for i in range(w):
                a = L[j, i]
                if a < 0:
                    continue
                for b in ((L[j, i + 1] if i < w - 1 else -1), (L[j + 1, i] if j < h - 1 else -1)):
                    if b < 0 or b == a:
                        continue
                    key = (min(a, b), max(a, b))
                    border[key] = border.get(key, 0) + 1
        merged = False
        for (a, b), ln in border.items():
            if ln * cell > WIDE_OPENING_M:
                L[L == b] = a
                merged = True
                break
        if not merged:
            break
    label = L.reshape(-1)
    for _ in range(3):
        size = np.bincount(label[label >= 0], minlength=cores)
        changed = False
        for r in range(cores):
            if not size[r] or size[r] >= min_cells:
                continue
            touch: dict[int, int] = {}
            for k in np.flatnonzero(label == r):
                for nk in _nbrs(int(k), w, h):
                    if label[nk] >= 0 and label[nk] != r:
                        touch[int(label[nk])] = touch.get(int(label[nk]), 0) + 1
            to = sorted(touch.items(), key=lambda kv: -kv[1])[0][0] if touch else -1
            label[label == r] = to
            size[r] = 0
            changed = True
        if not changed:
            break
    size = np.bincount(label[label >= 0], minlength=cores)
    order = sorted([r for r in range(cores) if size[r] >= min_cells], key=lambda r: -size[r])
    re = np.full(cores + 1, -1, np.int64)
    for i, r in enumerate(order):
        re[r] = i
    label = np.where(label >= 0, re[np.maximum(label, 0)], -1)
    return label.reshape(h, w), len(order)


def grid_from_png(png: np.ndarray) -> np.ndarray:
    """occupancy.png (grey or BGR) -> blocked mask as the viewer reads it: every pixel darker than 128."""
    g = png if png.ndim == 2 else png[..., 0]
    return g < 128


def room_at(p, label: np.ndarray, cell: float, origin, reach: float = 1.0) -> int:
    """Room id at a world point: its cell, else the nearest room cell within `reach` (a board on a wall sits on a blocked
    cell; the room it faces is the nearer one). -1 when none."""
    h, w = label.shape
    i, j = int(math.floor((p[0] - origin[0]) / cell)), int(math.floor((p[2] - origin[1]) / cell))
    if 0 <= i < w and 0 <= j < h and label[j, i] >= 0:
        return int(label[j, i])
    r = int(math.ceil(reach / cell))
    j0, j1, i0, i1 = max(0, j - r), min(h, j + r + 1), max(0, i - r), min(w, i + r + 1)
    sub = label[j0:j1, i0:i1]
    ys, xs = np.nonzero(sub >= 0)
    if not len(ys):
        return -1
    d = (ys + j0 - j) ** 2 + (xs + i0 - i) ** 2
    k = int(np.argmin(d))
    return int(sub[ys[k], xs[k]]) if d[k] <= r * r else -1


# ---- names --------------------------------------------------------------------------------------------------------

def display(cls: str) -> str:
    return cls[:1].upper() + cls[1:]


def name_objects(objs: list[dict], room_ids: list[int], n_rooms: int) -> None:
    """Sets o["name"] in place: "Room 2 · Blackboard" when the room has one, "Room 2 · Bench 7" when it has several,
    numbered front to back (z, then x, in 25 cm steps; a `secondary` board after the main ones). The number stays last, so the viewer's pins still stack
    same-kind neighbours ("Room 2 · Bench ×6", Places.tsx clusterPlaces). With one room or no grid there is no prefix."""
    by: dict[tuple[int, str], list[int]] = defaultdict(list)
    for k, (o, r) in enumerate(zip(objs, room_ids)):
        by[(r, o["cls"])].append(k)
    for (r, cls), ks in by.items():
        ks.sort(key=lambda k: ("secondary" in objs[k].get("flags", []), round(objs[k]["center"][2] / 0.25),
                               round(objs[k]["center"][0] / 0.25), -objs[k]["conf"]))
        prefix = f"Room {r + 1} · " if n_rooms > 1 and r >= 0 else ""
        for n, k in enumerate(ks, 1):
            objs[k]["name"] = prefix + display(cls) + (f" {n}" if len(ks) > 1 else "")
            objs[k]["room"] = r if r >= 0 else None


def _pins(objs: list[dict], room_ids: list[int]) -> None:
    """Pinned: the PINNED classes at conf >= 0.5, except a board a third the size of the biggest one of its class in its
    room (on the classroom block those were notice boards SAM 3 called blackboards)."""
    area = lambda o: 4 * float(np.prod(sorted(o["half"])[1:]))
    big: dict[tuple[int, str], float] = defaultdict(float)
    for o, r in zip(objs, room_ids):
        if o["cls"] in BOARDS:
            big[(r, o["cls"])] = max(big[(r, o["cls"])], area(o))
    for o, r in zip(objs, room_ids):
        o["pinned"] = o["cls"] in PINNED and o["conf"] >= 0.5 and "thin" not in o.get("flags", [])
        if o["cls"] in BOARDS and area(o) < big[(r, o["cls"])] / 3:
            o["pinned"] = False
            o["flags"] = sorted(set(o.get("flags", [])) | {"secondary"})


def _slug(cls: str) -> str:
    return cls.replace(" ", "-")


def to_places(objs: list[dict]) -> list[dict]:
    """Objects -> the viewer's places. ids: the object's own when it has one (a re-run keeps links), else class-n;
    unique either way."""
    used: set[str] = set()
    n: dict[str, int] = defaultdict(int)
    out = []
    for o in sorted(objs, key=lambda o: (o["cls"], o.get("name", ""), -o["conf"])):
        pid = o.get("id")
        if not pid or pid in used:
            while True:
                n[o["cls"]] += 1
                pid = f"{_slug(o['cls'])}-{n[o['cls']]}"[:41]
                if pid not in used:
                    break
        used.add(pid)
        ai = {"cls": o["cls"], "conf": o["conf"], "half": [round(float(v), 3) for v in o["half"]]}
        for k in ("frames", "points", "views"):
            if o.get(k):
                ai[k] = o[k]
        if o.get("merged"):
            ai["merged"] = o["merged"]
        if o.get("flags"):
            ai["flags"] = o["flags"]
        if o.get("room") is not None:
            ai["room"] = f"Room {o['room'] + 1}"
        if abs(float(o.get("yaw") or 0)) > 1e-6:
            ai["yaw"] = round(float(o["yaw"]), 4)
        pl = {"id": pid, "name": o.get("name") or display(o["cls"]), "cat": CATEGORY.get(o["cls"], "Things"),
              "p": [round(float(v), 3) for v in o["center"]], "pinned": bool(o.get("pinned")), "ai": ai}
        out.append(pl)
    return out


# ---- the pass -----------------------------------------------------------------------------------------------------

def finish(objs: list[dict], *, bounds: dict | None = None, grid: tuple[np.ndarray, dict] | None = None, floor_y: float = 0.0,
           max_places: int = MAX_PLACES) -> tuple[list[dict], dict]:
    """Objects ({cls, conf, center, half, yaw?, id?, frames?}) -> places and a record of what was done: drop what lies
    outside the scene, merge the parts of one thing, box them, find their rooms, name and pin them, keep at most
    `max_places` (pinned classes first, then by confidence). `grid`: (blocked mask rows=z, occupancy.json meta)."""
    rep: dict = {"in": len(objs), "byClassIn": dict(Counter(o["cls"] for o in objs)), "dropped": defaultdict(list)}
    kept = []
    for o in objs:
        o = {**o, "flags": list(o.get("flags", []))}
        if not inside(o, bounds):
            rep["dropped"]["outside"].append(o.get("id") or o["cls"])
            continue
        o = clip(o, bounds)
        if is_thin(o):
            o["thin"] = True
            o["flags"].append("thin")
        kept.append(o)
    groups = merge(kept)
    merged = [combine(kept, g, floor_y) for g in groups]
    rep["merges"] = sum(len(g) - 1 for g in groups)
    # what one part on its own cannot back: a thin box, from one part, below 0.6
    out = []
    for o in merged:
        if "thin" in o["flags"] and not o["merged"] and o["conf"] < 0.6:
            rep["dropped"]["thin"].append(o.get("id") or o["cls"])
            continue
        out.append(o)
    if len(out) > max_places:
        out.sort(key=lambda o: (o["cls"] not in PINNED, -o["conf"]))
        rep["dropped"]["cap"] = [o.get("id") or o["cls"] for o in out[max_places:]]
        out = out[:max_places]
    room_ids, n_rooms = [-1] * len(out), 0
    if grid is not None:
        blocked, meta = grid
        cell = float(meta.get("cellSize") or meta.get("cell"))
        label, n_rooms = rooms(blocked, cell)
        room_ids = [room_at(o["center"], label, cell, meta["origin"]) for o in out]
        rep["rooms"] = {f"Room {r + 1}": round(float((label == r).sum()) * cell * cell, 1) for r in range(n_rooms)}
    _pins(out, room_ids)
    name_objects(out, room_ids, n_rooms)
    places = to_places(out)
    rep["out"] = len(places)
    rep["byClassOut"] = dict(Counter(p["ai"]["cls"] for p in places))
    rep["thin"] = sum("thin" in (p["ai"].get("flags") or []) for p in places)
    rep["dropped"] = {k: v for k, v in rep["dropped"].items()}
    return places, rep


def from_places(places: list[dict]) -> list[dict]:
    """A published places.json's AI places as objects for `finish` (people's own tags have no `ai` and are left out)."""
    out = []
    for p in places:
        ai = p.get("ai") or {}
        if not ai.get("cls") or not ai.get("half"):
            continue
        out.append({"cls": ai["cls"], "conf": float(ai.get("conf", 0.5)), "center": [float(v) for v in p["p"]],
                    "half": [float(v) for v in ai["half"]], "yaw": float(ai.get("yaw") or 0.0), "id": p.get("id"),
                    "frames": ai.get("frames")})
    return out


def consolidate(places: list[dict], **kw) -> tuple[list[dict], dict]:
    """The post-hoc pass over a published places.json: its AI places merged, boxed, named and pinned again by `finish`;
    places a person tagged (no `ai`) are kept exactly as they are."""
    own = [p for p in places if not (p.get("ai") or {}).get("cls")]
    out, rep = finish(from_places(places), **kw)
    taken = {p["id"] for p in own}
    out = [p for p in out if p["id"] not in taken]
    rep["kept_tags"] = len(own)
    return own + out, rep


# ---- detections: what SAM 3 saw, kept next to places.json so lifting and merging can run again without it ---------

DETECTIONS = "label_detections.jsonl.gz"
MASK_SIDE = 512       # masks are kept (and lifted) at this long side


def rle_encode(mask: np.ndarray) -> dict:
    """Row-major run lengths of a boolean mask, the first run counting False (0 when the mask starts True)."""
    m = np.asarray(mask, bool)
    flat = m.reshape(-1)
    if not flat.size:
        return {"size": list(m.shape), "counts": []}
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate([[0], edges, [flat.size]])).tolist()
    return {"size": list(m.shape), "counts": ([0] + runs) if flat[0] else runs}


def rle_decode(r: dict) -> np.ndarray:
    h, w = r["size"]
    counts = np.asarray(r["counts"], np.int64)
    vals = (np.arange(len(counts)) % 2).astype(bool)
    return np.repeat(vals, counts).reshape(h, w)


def small_size(width: int, height: int, side: int = MASK_SIDE) -> tuple[int, int]:
    """(w, h) of a frame scaled so its long side is `side` (never up)."""
    s = min(1.0, side / max(width, height))
    return max(1, int(round(width * s))), max(1, int(round(height * s)))


def write_detections(path, frame: str, size: tuple[int, int], dets: list[dict]) -> None:
    """Append one frame's detections ({cls, score, box (full-size pixels xyxy), mask (bool at small_size)}) as one JSON
    line, so a stage that stops half way keeps what it saw."""
    import gzip
    import json
    rec = {"frame": frame, "size": list(size), "dets": [{"cls": d["cls"], "score": round(float(d["score"]), 4),
                                                          "box": [round(float(v), 1) for v in d["box"]], "mask": rle_encode(d["mask"])}
                                                         for d in dets]}
    with gzip.open(path, "at") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def read_detections(path) -> list[dict]:
    """Every saved detection as {frame, size (full w, h), cls, score, box, mask (RLE)}: masks stay encoded until lifted."""
    import gzip
    import json
    out = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            for d in rec["dets"]:
                out.append({"frame": rec["frame"], "size": rec["size"], **d})
    return out


# ---- lifting a mask into 3D ---------------------------------------------------------------------------------------

def erode(mask: np.ndarray, frac: float = 0.03, min_px: int = 1) -> np.ndarray:
    """Shrink a mask by `frac` of its box's short side (at least min_px): its rim is where SAM 3 bleeds onto the wall or
    floor behind the object. A mask that would vanish is returned as it was."""
    import cv2
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return mask
    r = max(min_px, int(round(frac * min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    out = cv2.erode(mask.astype(np.uint8), k) > 0
    return out if out.sum() >= 12 else mask


def front_cluster(depth: np.ndarray, bin_rel: float = 0.03, min_share: float = 0.2) -> np.ndarray:
    """Which of these depths (metres) belong to the object: they are cut into runs at jumps of more than ~3 % of the depth
    (a continuous surface, even one seen at a slant, has no jump; the wall seen past the object's edge does), and the
    nearest run holding at least `min_share` of them wins (the object is in front of what its mask bleeds onto).
    Returns a boolean array over `depth`."""
    d = np.asarray(depth, float)
    if len(d) < 3:
        return np.ones(len(d), bool)
    o = np.argsort(d)
    s = d[o]
    cut = np.flatnonzero(np.diff(s) > np.maximum(0.05, bin_rel * s[:-1])) + 1
    runs = np.split(np.arange(len(s)), cut)
    pick = next((r for r in runs if len(r) >= min_share * len(s)), max(runs, key=len))
    keep = np.zeros(len(d), bool)
    keep[o[pick]] = True
    return keep


def lift_depth(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, max_points: int = 2000,
               rng: np.random.Generator | None = None) -> np.ndarray:
    """World points of a mask from a depth map of the same size (0 = unusable): eroded mask, front run of its depths
    (`front_cluster`), back-projected (pixel centres at +0.5, camera x right, y down, z forward; world = R^T (p - t)).
    At most `max_points`, drawn evenly."""
    m = erode(mask) & (depth > 0)
    v, u = np.nonzero(m)
    if len(v) < 12:
        return np.zeros((0, 3))
    d = depth[v, u].astype(float)
    keep = front_cluster(d)
    u, v, d = u[keep], v[keep], d[keep]
    if len(d) > max_points:
        sel = (rng or np.random.default_rng(0)).choice(len(d), max_points, replace=False)
        u, v, d = u[sel], v[sel], d[sel]
    cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], 1)
    return (cam - t) @ R  # rows: R^T (p - t)


def lift_sparse(mask: np.ndarray, uv: np.ndarray, ids: np.ndarray, scale: float) -> set[int]:
    """The camera solve's point ids observed inside an eroded mask (uv: the frame's observations in full-size pixels,
    scale: mask pixels per full-size pixel). The fallback when there is no depth."""
    m = erode(mask)
    q = np.floor(uv * scale).astype(int)
    h, w = m.shape
    ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w) & (q[:, 1] < h)
    q, ids = q[ok], ids[ok]
    return set(ids[m[q[:, 1], q[:, 0]]].tolist())


# ---- detections -> objects ----------------------------------------------------------------------------------------

VOXEL = 0.10          # detections whose points share this share of 10 cm cells are one object
SHARE = 0.3


def _keys(p: np.ndarray, v: float = VOXEL) -> set:
    q = np.floor(np.asarray(p) / v).astype(np.int64)
    return set(map(tuple, q.tolist()))


def cluster(dets: list[dict], voxel: float = VOXEL, share: float = SHARE) -> list[list[int]]:
    """Detections ({cls, score, frame, points (n, 3)}) that are one object: union-find over pairs of one GROUP whose
    10 cm cells overlap by `share` of the smaller set, strongest first, refusing a join that would pass the class's
    MAX_EXTENT. Detections across frames of one physical thing land here; adjacent parts that share no cells are left
    to `finish`."""
    keys = [_keys(d["points"], voxel) if len(d["points"]) else set() for d in dets]
    where: dict[tuple, list[int]] = defaultdict(list)
    for i, ks in enumerate(keys):
        for k in ks:
            where[k].append(i)
    pairs: dict[tuple[int, int], int] = defaultdict(int)
    for ids in where.values():
        if len(ids) > 400:  # a cell every detection touches (a floor cell under a bench row) says nothing
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                if group(dets[i]["cls"]) == group(dets[j]["cls"]):
                    pairs[(i, j)] += 1
    scored = sorted(((n / max(1, min(len(keys[i]), len(keys[j]))), i, j) for (i, j), n in pairs.items()), reverse=True)
    parent = list(range(len(dets)))
    lo = [d["points"].min(0) if len(d["points"]) else np.zeros(3) for d in dets]
    hi = [d["points"].max(0) if len(d["points"]) else np.zeros(3) for d in dets]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s, i, j in scored:
        if s < share:
            break
        a, b = find(i), find(j)
        if a == b:
            continue
        l, h = np.minimum(lo[a], lo[b]), np.maximum(hi[a], hi[b])
        if max(h[0] - l[0], h[2] - l[2]) > 1.25 * min(extent_cap(dets[i]["cls"]), extent_cap(dets[j]["cls"])):
            continue  # loose: the raw points still carry some bleed, fit_box trims it
        parent[b] = a
        lo[a], hi[a] = l, h
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(dets)):
        if len(dets[i]["points"]):
            groups[find(i)].append(i)
    return list(groups.values())


def fit_box(points: np.ndarray, cls: str, axis: float = 0.0, lo_pct: float = 5, hi_pct: float = 95,
            snap_deg: float = 15.0, floor_y: float = 0.0) -> dict | None:
    """A gravity-aligned box around an object's points: outliers past 3 robust sigmas dropped, yaw from the points'
    principal direction in plan (PCA on x/z), snapped to the building's axis (`axis`, radians; walls at axis + k*90 deg)
    when within `snap_deg`, extents the lo_pct..hi_pct percentiles in the box's own frame. A yaw that lands on the scene's
    own axes is folded into the half-sizes (yaw 0), which is what the viewer draws. Flat things become a FLAT_HALF slab on
    their plane; floor-standing ones reach down to the floor."""
    p = np.asarray(points, float)
    if len(p) < 4:
        return None
    med = np.median(p, 0)
    mad = np.median(np.abs(p - med), 0) + 1e-3
    p = p[(np.abs(p - med) <= 3 * 1.4826 * mad).all(1)]
    if len(p) < 4:
        return None
    xz = p[:, [0, 2]] - p[:, [0, 2]].mean(0)
    w, v = np.linalg.eigh(np.cov(xz.T) + 1e-9 * np.eye(2))
    major = v[:, 1]
    yaw = math.atan2(-major[1], major[0])  # the box's local +x along the major direction (rotation about +y)
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2  # a box is the same turned half round: keep yaw in [-90, 90) deg
    if w[1] < 1.3 * w[0]:  # round in plan: no direction of its own, take the building's
        yaw = axis
    rel = (yaw - axis) % (math.pi / 2)
    if min(rel, math.pi / 2 - rel) <= math.radians(snap_deg):
        yaw = axis + round((yaw - axis) / (math.pi / 2)) * (math.pi / 2)
    local = (p - med) @ _rot(yaw)  # world -> local: R^T applied to rows is p @ R
    lo, hi = np.percentile(local, lo_pct, 0), np.percentile(local, hi_pct, 0)
    c_local, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, CLAMP)
    c = med + _rot(yaw) @ c_local
    k = round(yaw / (math.pi / 2))
    if abs(yaw - k * math.pi / 2) < 1e-6:  # on the scene's axes: fold the turn into the half-sizes
        if k % 2:
            h = h[[2, 1, 0]]
        yaw = 0.0
    o = {"cls": cls, "center": c.tolist(), "half": h.tolist(), "yaw": float((yaw + math.pi / 2) % math.pi - math.pi / 2) if yaw else 0.0}
    if cls in FLAT:
        lh = np.asarray(o["half"])
        ax = 0 if lh[0] < lh[2] else 2
        lh[ax] = FLAT_HALF
        o["half"] = lh.tolist()
    if cls in FLOOR_STANDING:
        bottom, top = c[1] - h[1], c[1] + h[1]
        if floor_y < bottom < 1.0:
            o["center"][1], o["half"][1] = (top + floor_y) / 2, (top - floor_y) / 2
    return o


def project(R: np.ndarray, t: np.ndarray, K: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (u, v) and depths of world points in a camera (world-to-camera R, t; K at the size the pixels are wanted)."""
    q = np.asarray(X, float) @ R.T + t
    z = q[:, 2]
    zs = np.where(np.abs(z) > 1e-6, z, 1e-6)
    return np.stack([K[0, 0] * q[:, 0] / zs + K[0, 2], K[1, 1] * q[:, 1] / zs + K[1, 2]], 1), z


def support(center, frames_seen: set[str], cams: dict[str, tuple], size: tuple[int, int], depth: dict[str, np.ndarray] | None = None,
            near: float = 0.3, far: float = 10.0, margin: float = 0.05) -> tuple[int, int]:
    """(views that should see the object, views that detected it) over the frames SAM 3 looked at. A view should see
    it when its centre projects inside the frame (`margin` in from the edge), between `near` and `far` metres, and, where a
    depth map of that view is given, nothing nearer than 85 % of its depth covers that pixel."""
    w, h = size
    should = 0
    for name, (R, t, K) in cams.items():
        uv, z = project(R, t, K, np.asarray(center, float)[None])
        u, v, z = uv[0, 0], uv[0, 1], z[0]
        if not (near < z < far and margin * w <= u < (1 - margin) * w and margin * h <= v < (1 - margin) * h):
            continue
        if depth is not None and name in depth:
            D = depth[name]
            dv, du = int(v * D.shape[0] / h), int(u * D.shape[1] / w)
            if 0 <= dv < D.shape[0] and 0 <= du < D.shape[1] and 0 < D[dv, du] < 0.85 * z:
                continue
        should += 1
    return max(should, len(frames_seen)), len(frames_seen)


def objects_from(dets: list[dict], *, axis: float = 0.0, dense: bool = False, cams: dict | None = None, size=None,
                 depth: dict | None = None, min_frames: int = 2, solo_score: float = 0.85, min_support: float = 0.1,
                 floor_y: float = 0.0) -> tuple[list[dict], dict]:
    """Lifted detections ({cls, score, frame, points}) -> objects for `finish`. One object per `cluster`; it needs two
    frames or one very confident one (as before), and with `cams` (the views SAM 3 looked at: name -> (R, t, K)) it also
    needs to have been found in `min_support` of the views that should have seen it (`support`): a notice board SAM 3
    called a blackboard in 3 of 40 views goes. Boxes from `fit_box` (5-95 % with dense points, 10-90 % with the camera
    solve's)."""
    rep = {"detections": len(dets), "lifted": sum(1 for d in dets if len(d["points"])), "clusters": 0, "few": 0, "unsupported": 0}
    out = []
    for g in cluster(dets):
        rep["clusters"] += 1
        members = [dets[i] for i in g]
        frames = {d["frame"] for d in members}
        scores = sorted((d["score"] for d in members), reverse=True)
        if len(frames) < min_frames and scores[0] < solo_score:
            rep["few"] += 1
            continue
        score_by: Counter = Counter()
        for d in members:
            score_by[d["cls"]] += d["score"]
        cls = score_by.most_common(1)[0][0]
        pts = np.concatenate([d["points"] for d in members])
        box = fit_box(pts, cls, axis, *((5, 95) if dense else (10, 90)), floor_y=floor_y)
        if box is None:
            continue
        if cams:
            should, seen = support(box["center"], frames, cams, size, depth)
            box["views"] = should
            if seen < min_support * should and scores[0] < 0.95:
                rep["unsupported"] += 1
                continue
        conf = float(np.mean(scores[:5])) * min(1.0, 0.6 + 0.2 * len(frames))
        out.append({**box, "conf": round(conf, 3), "frames": len(frames), "points": int(len(pts))})
    return out, rep


# ---- which frames SAM 3 looks at -----------------------------------------------------------------------------------

def plan_frames(per_frame_s: float, budget_s: float, cap: int, available: int) -> int:
    """How many frames fit: the time budget over the measured (or assumed) cost of one frame, within [24, cap]."""
    return int(max(min(24, available), min(cap, available, budget_s // max(per_frame_s, 1e-3))))


def coverage_order(centers: np.ndarray, obs_img: np.ndarray, obs_xyz: np.ndarray, *, cell: float = 0.5, need: int = 3,
                   dirs: int = 8, min_pts: int = 3) -> list[int]:
    """Frames in the order SAM 3 should look at them: greedy cover of the surface. The camera solve's points are cut into
    `cell`-metre regions; a frame sees a region when it observes `min_pts` of its points, from the direction bin (one of
    `dirs` in plan) its centre lies in. A frame is worth what it adds: regions seen by fewer than `need` frames so far, plus
    a direction a region has not been seen from (a board seen only straight on, a bench only from one end). Frames that
    add nothing follow, in capture order spread evenly, so any prefix of the list is a good choice for a time budget.
    centers: (N, 3) camera centres; obs_img, obs_xyz: one row per observation (frame index, world point)."""
    N = len(centers)
    if not len(obs_img):
        return list(range(N))
    reg = np.floor(obs_xyz / cell).astype(np.int64)
    rid, inv = np.unique(reg, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    centre = (rid + 0.5) * cell
    pair, n = np.unique(np.stack([obs_img, inv], 1), axis=0, return_counts=True)
    pair = pair[n >= min_pts]
    seen: list[list[tuple[int, int]]] = [[] for _ in range(N)]
    for f, r in pair:
        d = centers[f, [0, 2]] - centre[r, [0, 2]]
        b = int((math.atan2(d[1], d[0]) + math.pi) / (2 * math.pi) * dirs) % dirs
        seen[f].append((int(r), b))
    count = np.zeros(len(rid), np.int64)
    bins: list[set] = [set() for _ in range(len(rid))]

    def gain(f: int) -> float:
        return sum((1.0 if count[r] < need else 0.0) + (0.5 if b not in bins[r] and len(bins[r]) < 3 else 0.0) for r, b in seen[f])

    import heapq
    heap = [(-gain(f), f) for f in range(N)]
    heapq.heapify(heap)
    order, taken = [], np.zeros(N, bool)
    while heap:
        g, f = heapq.heappop(heap)
        g2 = gain(f)
        if g2 <= 0:  # adds nothing now (and never will: gains only fall); it goes to the even spread below
            continue
        if heap and -g2 > heap[0][0] + 1e-9:  # stale: put it back with its true gain (lazy greedy)
            heapq.heappush(heap, (-g2, f))
            continue
        order.append(f)
        taken[f] = True
        for r, b in seen[f]:
            count[r] += 1
            bins[r].add(b)
    rest = [f for f in range(N) if not taken[f]]
    # what is left: evenly spread, coarse to fine (every 16th, then every 8th...), so a longer budget fills the gaps
    step, filled = 16, []
    used = set()
    while step >= 1:
        for f in rest[::step]:
            if f not in used:
                used.add(f)
                filled.append(f)
        step //= 2
    return order + filled
