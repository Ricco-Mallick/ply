# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""labels v2 without the model: merging, boxes, rooms, names, masks, lifting and the frame order (plypipe.labels)."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from plypipe import labels


def obj(cls, c, h, conf=0.9, oid=None, **kw):
    return {"cls": cls, "conf": conf, "center": list(map(float, c)), "half": list(map(float, h)), "id": oid or f"{cls}-{abs(hash(tuple(c))) % 997}", **kw}


# the classroom block's front wall (job 6efa, places.json as published): one blackboard seen as three parts, a notice
# board SAM 3 also called a blackboard 45 cm to its right, a whiteboard (two parts) 22 cm to its left
WALL = [obj("blackboard", [-1.17, 1.612, 1.734], [1.22, 0.486, 0.05], .95, "blackboard-1"),
        obj("blackboard", [-0.238, 1.273, 1.728], [0.303, 0.178, 0.05], .85, "blackboard-3"),
        obj("blackboard", [0.82, 1.463, 1.704], [0.318, 0.246, 0.05], .82, "blackboard-4"),
        obj("blackboard", [-2.001, 1.132, 1.726], [0.353, 0.05, 0.05], .79, "blackboard-5"),
        obj("whiteboard", [-3.334, 1.143, 1.776], [0.72, 0.05, 0.05], .97, "whiteboard-1"),
        obj("whiteboard", [-2.621, 1.152, 1.788], [0.074, 0.05, 0.05], .76, "whiteboard-2")]


def ids_of(groups, objs):
    return sorted(sorted(objs[i]["id"] for i in g) for g in groups)


def test_one_board_from_its_parts_but_not_its_neighbours():
    assert ids_of(labels.merge(WALL), WALL) == [["blackboard-1", "blackboard-3", "blackboard-5"], ["blackboard-4"],
                                                ["whiteboard-1", "whiteboard-2"]]
    places, rep = labels.finish([dict(o) for o in WALL])
    board = next(p for p in places if p["id"] == "blackboard-1")
    assert board["ai"]["merged"] == ["blackboard-3", "blackboard-5"] and board["pinned"]
    assert board["ai"]["half"][2] == labels.FLAT_HALF and abs(board["p"][2] - 1.734) < 0.02  # a slab on the wall
    notice = next(p for p in places if p["id"] == "blackboard-4")
    assert not notice["pinned"] and "secondary" in notice["ai"]["flags"]   # a third of the board's size: no pin
    assert [p["name"] for p in places if p["ai"]["cls"] == "blackboard"] == ["Blackboard 1", "Blackboard 2"]
    assert notice["name"] == "Blackboard 2"                                # the main board is numbered first
    white = next(p for p in places if p["ai"]["cls"] == "whiteboard")
    assert "partial" in white["ai"]["flags"] and white["pinned"]          # its ledge: right place, too low a box


def test_synonyms_merge_on_overlap_only():
    bench = obj("bench", [0, 0.45, 0], [1.0, 0.05, 0.15])
    pew = obj("pew", [0.1, 0.47, 0.02], [0.8, 0.06, 0.15])                 # the same planks, the other name
    desk = obj("desk", [0, 0.75, 0.0], [1.0, 0.05, 0.25])                  # above them: another group
    assert len(labels.merge([bench, pew, desk])) == 2


def test_a_row_merges_along_its_line_and_rows_stay_apart():
    parts = [obj("bench", [-1.0, 0.45, 2.0], [0.5, 0.05, 0.12], oid="b1"), obj("pew", [0.15, 0.46, 2.03], [0.45, 0.05, 0.12], oid="b2"),
             obj("bench", [-0.6, 0.45, 2.35], [0.6, 0.05, 0.12], oid="next-row"),     # 35 cm behind: the next bench
             obj("bench", [2.5, 0.45, 2.0], [0.6, 0.05, 0.12], oid="other-column")]  # across the aisle
    assert ids_of(labels.merge(parts), parts) == [["b1", "b2"], ["next-row"], ["other-column"]]
    long = [obj("bench", [x, 0.45, 0], [0.5, 0.05, 0.1], oid=f"p{x}") for x in np.arange(0, 6, 1.1)]  # a 6 m chain
    assert max(len(g) for g in labels.merge(long)) * 1.1 <= labels.MAX_EXTENT["bench"] + 1.1


def test_the_leaves_of_a_doorway_are_one_door():
    leaves = [obj("door", [1.93, 1.0, -3.5], [0.17, 0.83, 0.14], .94, "door-3"), obj("door", [1.83, 1.36, -4.6], [0.2, 0.55, 0.2], .9, "door-7"),
              obj("door", [1.68, 0.88, -8.23], [0.05, 0.72, 0.33], .95, "door-2")]      # 3.3 m on: the next door
    places, _ = labels.finish(leaves)
    assert sorted(p["id"] for p in places) == ["door-2", "door-3"]
    d = next(p for p in places if p["id"] == "door-3")
    assert d["ai"]["merged"] == ["door-7"] and d["ai"]["half"][0] == labels.FLAT_HALF and 2 * d["ai"]["half"][2] < 2.4


def test_outside_the_scene_is_dropped_and_boxes_are_clipped():
    bounds = {"min": [-6.3, -0.27, -11.43], "max": [4.5, 4.33, 8.77]}
    seen_through_glass = obj("window", [0, 1.5, -22.5], [0.5, 0.6, 0.05])
    poking_out = obj("cabinet", [4.3, 1.0, 0], [0.6, 0.4, 0.3])
    places, rep = labels.finish([seen_through_glass, poking_out], bounds=bounds)
    assert rep["dropped"]["outside"] == [seen_through_glass["id"]]
    (cab,) = places
    assert cab["p"][0] + cab["ai"]["half"][0] <= 4.5 + 0.1 + 1e-6


def test_floor_standing_boxes_reach_the_floor_and_slivers_go():
    seat = obj("bench", [0, 0.45, 0], [0.9, 0.05, 0.15])
    sliver = obj("lamp", [3, 2.6, 0], [0.05, 0.05, 0.05], .55)
    places, rep = labels.finish([seat, sliver])
    (b,) = places
    assert abs(b["p"][1] - b["ai"]["half"][1]) < 1e-6 and abs(2 * b["ai"]["half"][1] - 0.5) < 1e-6   # floor to seat top
    assert rep["dropped"]["thin"] == [sliver["id"]]


def plan(w, h, wall):
    return np.array([[wall(i, j) for i in range(w)] for j in range(h)], bool)


TWO_ROOMS = plan(84, 44, lambda i, j: i < 2 or j < 2 or i > 81 or j > 41 or (52 <= i < 55 and not (18 <= j < 27)))


def test_rooms_like_the_viewer():
    lab, n = labels.rooms(TWO_ROOMS, 0.1)  # app/test/rooms.test.mts's two rooms: 20 m2 and 10.8 m2, the bigger first
    areas = [float((lab == r).sum()) * 0.01 for r in range(n)]
    assert n == 2 and abs(areas[0] - 20) < 1.5 and abs(areas[1] - 10.8) < 1.5
    assert lab[20, 20] == 0 and lab[20, 70] == 1 and lab[0, 0] == -1


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the viewer's rooms.ts")
def test_rooms_cell_for_cell_with_rooms_ts(tmp_path):
    ts = Path(__file__).resolve().parents[2] / "app" / "src" / "walk" / "rooms.ts"
    if not ts.exists():
        pytest.skip("no app checkout next to the pipeline")
    rng = np.random.default_rng(3)
    pillars = TWO_ROOMS.copy()
    for _ in range(12):  # furniture and pillars inside the rooms
        i, j = rng.integers(4, 78), rng.integers(4, 38)
        pillars[j:j + 3, i:i + 4] = True
    hall = plan(120, 60, lambda i, j: i < 2 or j < 2 or i > 117 or j > 57 or (40 <= i < 43 and not (25 <= j < 33))
                or (80 <= i < 83 and not (10 <= j < 40)))  # three rooms, one joined by a wide opening
    script = tmp_path / "r.mts"
    script.write_text("import { readFileSync } from 'node:fs';\n"
                      f"import {{ findRooms }} from '{ts.as_posix()}';\n"
                      "const g = JSON.parse(readFileSync(process.argv[2], 'utf8'));\n"
                      "console.log(JSON.stringify(Array.from(findRooms({ data: Uint8Array.from(g.data), meta: g.meta }).label)));\n")
    for grid in (TWO_ROOMS, pillars, hall):
        f = tmp_path / "g.json"
        f.write_text(json.dumps({"data": grid.reshape(-1).astype(int).tolist(),
                                 "meta": {"origin": [0, 0], "cell": 0.1, "width": grid.shape[1], "height": grid.shape[0]}}))
        r = subprocess.run(["node", "--experimental-strip-types", "--no-warnings", str(script), str(f)], capture_output=True, text=True)
        if r.returncode:
            pytest.skip(f"node could not run rooms.ts: {r.stderr[-200:]}")
        assert (np.array(json.loads(r.stdout)).reshape(grid.shape) == labels.rooms(grid, 0.1)[0]).all()


def test_names_carry_the_room_and_keep_the_number_last():
    meta = {"origin": [0.0, 0.0], "cellSize": 0.1}
    objs = [obj("blackboard", [2.5, 1.5, 0.21], [1.0, 0.4, 0.05], .95, "bb-a"),     # on room 1's wall (it faces in)
            obj("blackboard", [6.8, 1.5, 0.21], [0.8, 0.4, 0.05], .9, "bb-b"),      # room 2's
            obj("door", [6.0, 1.0, 1.2], [0.05, 1.0, 0.45], .9, "d1"), obj("door", [6.0, 1.0, 3.0], [0.05, 1.0, 0.45], .9, "d2")]
    places, rep = labels.finish(objs, grid=(TWO_ROOMS, meta))
    names = {p["id"]: p["name"] for p in places}
    assert names == {"bb-a": "Room 1 · Blackboard", "bb-b": "Room 2 · Blackboard", "d1": "Room 2 · Door 1", "d2": "Room 2 · Door 2"}
    assert rep["rooms"] == {"Room 1": pytest.approx(20.2, abs=1.5), "Room 2": pytest.approx(10.8, abs=1.5)}
    assert all(p["ai"]["room"].startswith("Room ") for p in places)


def test_consolidate_keeps_peoples_tags_and_unique_ids():
    tagged = {"id": "blackboard-1", "name": "Main board", "cat": "Things", "p": [0, 1, 0]}
    ai = [{"id": f"door-{k}", "name": "Door", "cat": "Exits", "p": [k * 5.0, 1, 0], "ai": {"cls": "door", "conf": .9, "half": [0.4, 1, 0.05]}}
          for k in range(3)] + [{"id": "blackboard-1", "name": "Blackboard", "cat": "Things", "p": [9, 1.5, 3], "ai": {"cls": "blackboard", "conf": .9, "half": [1, .4, .05]}}]
    out, rep = labels.consolidate([tagged] + ai)
    assert out[0] == tagged and rep["kept_tags"] == 1
    assert len({p["id"] for p in out}) == len(out) == 4  # the AI board whose id a person's tag took is dropped, not duplicated


def test_masks_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    for m in (rng.random((37, 51)) > 0.6, np.ones((4, 5), bool), np.zeros((3, 3), bool)):
        assert (labels.rle_decode(labels.rle_encode(m)) == m).all()
    p = tmp_path / labels.DETECTIONS
    m = np.zeros((288, 512), bool)
    m[100:150, 200:300] = True
    labels.write_detections(p, "000001.jpg", (1715, 963), [{"cls": "door", "score": .9, "box": [1, 2, 3, 4], "mask": m}])
    labels.write_detections(p, "000002.jpg", (1715, 963), [])
    (d,) = labels.read_detections(p)
    assert d["frame"] == "000001.jpg" and d["cls"] == "door" and (labels.rle_decode(d["mask"]) == m).all()
    assert labels.small_size(1715, 963) == (512, 287)


def pinhole(w=160, h=120, f=100.0):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def test_depth_lift_keeps_the_object_not_the_wall_behind_it():
    K, R, t = pinhole(), np.eye(3), np.zeros(3)
    depth = np.full((120, 160), 5.0)          # a wall 5 m ahead
    depth[40:80, 50:110] = 2.0                 # a board 2 m ahead
    mask = np.zeros_like(depth, bool)
    mask[34:86, 44:116] = True                 # SAM 3's mask bleeds 6 px onto the wall all round
    p = labels.lift_depth(mask, depth, K, R, t)
    assert len(p) and np.allclose(p[:, 2], 2.0)
    assert p[:, 0].min() >= (50 - 80) / 100 * 2 - 1e-6 and p[:, 0].max() <= (110 - 80) / 100 * 2 + 1e-6
    slant = np.tile(np.linspace(2.0, 3.0, 160), (120, 1))   # a long bench seen end-on: one continuous surface
    assert len(labels.lift_depth(np.ones_like(mask), slant, K, R, t, max_points=10**6)) > 0.8 * 120 * 160


def test_sparse_lift_uses_the_eroded_mask():
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:8] = True
    uv = np.array([[45.0, 45.0], [21.0, 21.0], [95.0, 95.0], [61.0, 35.0]])  # full-size pixels, the mask is at a tenth
    assert labels.lift_sparse(mask, uv, np.array([7, 8, 9, 10]), 0.1) == {7, 10}  # (2, 2) is the rim, (9, 9) outside


def test_box_yaw_from_the_points():
    rng = np.random.default_rng(0)
    local = rng.uniform([-1.5, 0.4, -0.15], [1.5, 0.5, 0.15], (800, 3))
    for deg, want in ((30, 30), (5, 0), (86, 90)):
        a = math.radians(deg)
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        b = labels.fit_box(local @ R.T + [2, 0, 3], "bench", lo_pct=0, hi_pct=100)
        if want == 30:
            assert abs(abs(math.degrees(b["yaw"])) - 30) < 3 and abs(b["half"][0] - 1.5) < 0.1 and b["half"][2] < 0.2
        elif want == 0:
            assert b["yaw"] == 0 and b["half"][0] > 1.3 and b["half"][2] < 0.3     # snapped to the walls
        else:
            assert b["yaw"] == 0 and b["half"][2] > 1.3 and b["half"][0] < 0.3     # snapped and folded: long along z
        assert abs(b["center"][1] - b["half"][1]) < 1e-6                           # down to the floor


def test_clusters_follow_groups():
    rng = np.random.default_rng(1)
    plank = rng.uniform([0, 0.4, 0], [2, 0.5, 0.3], (300, 3))
    dets = [{"cls": "bench", "score": .9, "frame": "a", "points": plank[:200]}, {"cls": "pew", "score": .8, "frame": "b", "points": plank[100:]},
            {"cls": "desk", "score": .9, "frame": "a", "points": plank[:150]}]  # same points, another group: kept apart here
    assert sorted(map(sorted, labels.cluster(dets))) == [[0, 1], [2]]


def test_an_object_few_views_found_is_dropped():
    K = pinhole(200, 100, 100)
    cams = {}
    for k in range(40):  # 40 views on a line, all looking +z at the object 3 m ahead
        cams[f"{k:03d}"] = (np.eye(3), -np.array([k * 0.02 - 0.4, 0, 0]), K)
    pts = np.random.default_rng(2).uniform([-0.3, -0.2, 2.95], [0.3, 0.2, 3.05], (200, 3))
    found_twice = [{"cls": "blackboard", "score": .8, "frame": f, "points": pts} for f in ("000", "001")]
    found_often = [{"cls": "blackboard", "score": .8, "frame": f"{k:03d}", "points": pts} for k in range(0, 40, 2)]
    for dets, n in ((found_twice, 0), (found_often, 1)):
        objs, rep = labels.objects_from(dets, dense=True, cams=cams, size=(200, 100))
        assert len(objs) == n and rep["unsupported"] == 1 - n
    occluded = {name: np.full((25, 50), 1.0, np.float16) for name in cams}  # a wall 1 m ahead in every view hides it
    objs, rep = labels.objects_from(found_twice, dense=True, cams=cams, size=(200, 100), depth=occluded)
    assert len(objs) == 1  # nobody could have seen it, so two finds are enough


def test_coverage_order_sees_everything_first():
    rng = np.random.default_rng(4)
    regions = np.array([[0.25, 1.25, 0.25], [5.25, 1.25, 0.25], [10.25, 1.25, 0.25], [0.25, 1.25, 6.25]])  # 50 cm cells' middles
    centers, obs_img, obs_xyz = [], [], []
    for f in range(60):
        r = 0 if f < 45 else 1 + (f - 45) % 3   # most of the walk looks at region 0; a few frames at the others
        centers.append(regions[r] + [rng.normal() * 0.3, 0, -2.0 + (f % 2) * 4.0])  # from either side
        for p in regions[r] + rng.uniform(-0.2, 0.2, (12, 3)):
            obs_img.append(f)
            obs_xyz.append(p)
    order = labels.coverage_order(np.array(centers), np.array(obs_img), np.array(obs_xyz), need=2)
    assert sorted(order) == list(range(60))
    first = order[:8]
    seen = {0 if f < 45 else 1 + (f - 45) % 3 for f in first}
    assert seen == {0, 1, 2, 3}  # every region before the walk's tenth frame of region 0
    assert labels.plan_frames(1.33, 600, 800, 1447) == 451 and labels.plan_frames(8.8, 600, 800, 1447) == 68
    assert labels.plan_frames(1.0, 5, 800, 10) == 10


def test_relift_on_rendered_depth(tmp_path, monkeypatch):
    """export's re-lift end to end on the CPU: saved masks + a stand-in for the splat's depth -> places on the board."""
    from plypipe import dense
    from plypipe.stages import label
    from plypipe.log import Log
    from plypipe.util import Ctx

    K = pinhole(160, 120, 100)
    views = []
    for k in range(6):
        views.append(dense.View(K, np.eye(3), -np.array([0.1 * k - 0.25, 0, 0]), 160, 120, f"{k:06d}.jpg"))
    det = tmp_path / labels.DETECTIONS
    for v in views:
        m = np.zeros((120, 160), bool)
        m[30:90, 30:130] = True  # the board, bleeding onto the wall
        labels.write_detections(det, v.name, (160, 120), [{"cls": "blackboard", "score": .9, "box": [30, 30, 130, 90], "mask": m}])

    def render(ply, vs, *a, **k):
        for v in vs:
            d = np.full((120, 160), 4.0, np.float32)
            d[36:84, 36:124] = 2.0
            yield dense.View(v.K, v.R, v.t, v.width, v.height, v.name, depth=d, alpha=np.ones_like(d))
    monkeypatch.setattr(label, "label_views", lambda data_dir, names: [v for v in views if v.name in names])
    monkeypatch.setattr(dense, "render_views", render)
    (tmp_path / "places.json").write_text(json.dumps({"version": 1, "source": "sam3-sparse", "places": []}))
    ctx = Ctx(out=tmp_path, log=Log(tmp_path, quiet=True), opts={"label_v2": True})
    rep = label.relift(ctx, tmp_path / "scene.ply")
    assert rep["used"] == "depth" and rep["objects"] == 1, rep
    (p,) = json.loads((tmp_path / "places.json").read_text())["places"]
    assert p["ai"]["cls"] == "blackboard" and abs(p["p"][2] - 2.0) < 0.05 and p["ai"]["half"][2] == labels.FLAT_HALF
    assert (tmp_path / "places_sparse.json").exists()
    assert label.relift(Ctx(out=tmp_path, log=ctx.log, opts={}), tmp_path / "scene.ply") is None  # v2 off: nothing
