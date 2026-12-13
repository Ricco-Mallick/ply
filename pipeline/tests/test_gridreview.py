# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""plypipe.gridreview: spots where the grid refuses the walk, the frames that saw them, and edits applied to the grid."""
import json

import cv2
import numpy as np
import pytest

from plypipe import gridreview
from plypipe.geometry import mat_to_quat
from plypipe.stages.occupancy import BLOCKED, FREE, UNKNOWN


def _twin(tmp_path, cell=0.1):
    """A corridor 2 m wide and 8 m long, walked down its middle, with a false block across it at x = 4 that leaves a
    0.3 m gap: the walker (0.44 m) cannot pass, the person did."""
    W, H = int(8 / cell), int(4 / cell)
    g = np.full((H, W), UNKNOWN, np.uint8)
    g[int(1 / cell):int(3 / cell), :] = FREE
    g[int(1 / cell):int(2.7 / cell), int(3.9 / cell):int(4.2 / cell)] = BLOCKED
    meta = {"version": 1, "image": "occupancy.png", "cellSize": cell, "origin": [0.0, 0.0], "width": W, "height": H,
            "values": {"free": 255, "blocked": 0, "unknown": 127}, "stats": {}}
    cv2.imwrite(str(tmp_path / "occupancy.png"), g)
    (tmp_path / "occupancy.json").write_text(json.dumps(meta))
    x = np.linspace(0.5, 7.5, 36)
    frames = [{"frame": f"{i:06d}.jpg", "clip": "a", "c": [float(v), 1.45, 2.0 + 0.04 * np.sin(v)]} for i, v in enumerate(x)]
    (tmp_path / "live-sparse.json").write_text(json.dumps({"frames": frames}))
    (tmp_path / "scene.json").write_text(json.dumps({"spawn": {"position": [0.5, 1.6, 2.0]},
                                                     "occupancy": {"image": "occupancy.png", "meta": "occupancy.json"}}))
    return g, meta


@pytest.mark.parametrize("cell", [0.1, 0.05])
def test_a_false_block_across_the_walk_is_found_and_an_edit_clears_it(tmp_path, cell):
    _twin(tmp_path, cell)
    doc = gridreview.find(tmp_path, out=tmp_path / "review")
    c = doc["check"]
    assert c["steps"] >= 1 and c["outside"] == 0 and c["spots"] == 1
    s = doc["spots"][0]
    assert abs(s["centre"][0] - 4.05) < 0.4 and s["blocked"] > 0 and s["kind"] == "cut" and s["route"] is None
    assert (tmp_path / "review" / s["card"]).exists()
    edits = json.loads((tmp_path / "review/edits.json").read_text())
    assert edits["edits"][0]["decide"] == "?"
    # undecided edits change nothing
    r0 = gridreview.apply(tmp_path, tmp_path / "review/edits.json", out=tmp_path / "noop")
    assert r0["applied"] == [] and r0["after"]["steps"] == c["steps"]
    edits["edits"][0]["decide"] = "yes"
    (tmp_path / "review/edits.json").write_text(json.dumps(edits))
    r = gridreview.apply(tmp_path, tmp_path / "review/edits.json")
    assert r["after"]["steps"] == 0 and r["after"]["pairsUnreachable"] == 0 and r["walk"]["cameras"] == 1.0
    meta = json.loads((tmp_path / "occupancy.json").read_text())
    assert meta["edits"][0]["id"] == s["id"] and meta["edits"][0]["changed"] > 0
    assert (tmp_path / "occupancy.orig.png").exists()
    g = cv2.imread(str(tmp_path / "occupancy.png"), cv2.IMREAD_GRAYSCALE)
    assert (g == BLOCKED).sum() > 0          # only the cells that kept the walker off the walk were freed


def test_a_block_the_walker_only_grazes_is_told_apart_from_one_that_cuts_the_walk(tmp_path):
    """A post 0.2 m beside the walk: the walker's rim touches it where the person walked, but the corridor is 2 m wide
    and the walker goes round it. It is a spot, of kind "graze", listed after the cut."""
    g, meta = _twin(tmp_path)
    g[22, 59:61] = BLOCKED                                  # x 5.9-6.1, z 2.2-2.3
    cv2.imwrite(str(tmp_path / "occupancy.png"), g)
    doc = gridreview.find(tmp_path, out=tmp_path / "review")
    assert [s["kind"] for s in doc["spots"]] == ["cut", "graze"]
    graze = doc["spots"][1]
    assert abs(graze["centre"][0] - 6.0) < 0.4 and graze["route"] < 1.2 * graze["walked"]


def test_a_real_narrow_door_is_reported_but_not_freed_without_a_decision(tmp_path):
    """The tool never changes the grid by itself: a spot is a question for a person, the edit is theirs."""
    g, meta = _twin(tmp_path)
    before = (tmp_path / "occupancy.png").read_bytes()
    gridreview.find(tmp_path, out=tmp_path / "review")
    assert (tmp_path / "occupancy.png").read_bytes() == before


def test_edit_shapes():
    meta = {"cellSize": 0.1, "origin": [0.0, 0.0]}
    shape = (40, 40)
    assert gridreview.edit_mask(meta, shape, {"rect": [1.0, 1.0, 2.0, 1.5]}).sum() == 10 * 5
    assert gridreview.edit_mask(meta, shape, {"cells": [[3, 4], [3, 4], [50, 1]]}).sum() == 1
    c = gridreview.edit_mask(meta, shape, {"circle": [2.0, 2.0, 0.5]}).sum()
    assert abs(c * 0.01 - np.pi * 0.25) < 0.05
    p = gridreview.edit_mask(meta, shape, {"path": [[0.5, 2.0], [3.5, 2.0]], "width": 0.4}).sum()
    assert 3.0 * 0.4 / 0.01 * 0.9 < p < (3.0 + 0.4) * 0.4 / 0.01 * 1.1


def _model(tmp_path, cams, T=None):
    """A COLMAP text model of PINHOLE views at scene-frame poses (R scene->camera, centre), written in the model frame
    that `T` (scene = T @ model) maps to the scene frame."""
    d = tmp_path / "model"
    d.mkdir()
    (d / "cameras.txt").write_text("# cams\n1 PINHOLE 640 480 500 500 320 240\n")
    T = np.eye(4) if T is None else T
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    Rs, t0 = T[:3, :3] / s, T[:3, 3]
    lines = ["# images"]
    for k, (Rsc, C) in enumerate(cams):
        Cm = Rs.T @ (np.asarray(C) - t0) / s          # centre in the model frame
        Rm = Rsc @ Rs                                  # model -> camera
        t = -Rm @ Cm
        lines += [f"{k + 1} {' '.join(map(str, mat_to_quat(Rm)))} {' '.join(map(str, t))} 1 {k:06d}.jpg", ""]
    (d / "images.txt").write_text("\n".join(lines) + "\n")
    return d


def _look(C, at):
    """Camera rotation (scene -> camera, x right, y down, z forward) at C looking at `at`, scene +Y up."""
    f = np.asarray(at, float) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f])


@pytest.mark.parametrize("scaled", [False, True])
def test_the_frames_that_see_a_spot_are_found_through_the_solve_transform(tmp_path, scaled):
    spot = np.array([2.0, 0.0, 3.0])
    C1, C2, C3 = np.array([2.0, 1.5, 0.5]), np.array([4.5, 1.5, 3.0]), np.array([2.0, 1.5, 0.5])
    cams = [(_look(C1, spot), C1), (_look(C2, spot), C2), (_look(C3, C3 + [0, 0, -1.0]), C3)]   # the third looks away
    T = None
    if scaled:
        a = 0.4
        T = np.eye(4)
        T[:3, :3] = 1.63 * np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        T[:3, 3] = [0.3, 1.5, -2.0]
    d = _model(tmp_path, cams, T)
    poses, K, wh = gridreview.read_poses(d, T)
    assert np.allclose(poses["000000.jpg"][1], C1, atol=1e-6) and np.allclose(poses["000001.jpg"][0], cams[1][0], atol=1e-6)
    views = gridreview.seeing(poses, K, wh, spot[0], spot[2])
    assert sorted(v["frame"] for v in views) == ["000000.jpg", "000001.jpg"]
    for v in views:                                     # the spot is in the middle of a camera looking straight at it
        assert np.allclose(v["floor"], [320, 240], atol=1e-3)


def test_a_frame_that_sees_the_spot_through_a_wall_comes_last(tmp_path):
    from plypipe.floorvote import Obstacles
    spot = np.array([2.0, 0.0, 3.0])
    C1, C2 = np.array([2.0, 1.5, 0.5]), np.array([4.5, 1.5, 3.0])
    d = _model(tmp_path, [(_look(C1, spot), C1), (_look(C2, spot), C2)])
    poses, K, wh = gridreview.read_poses(d)
    rng = np.random.default_rng(1)
    wall = np.c_[np.full(4000, 3.5), rng.uniform(0, 2.5, 4000), rng.uniform(1.5, 4.5, 4000)]  # between C2 and the spot
    views = gridreview.seeing(poses, K, wh, spot[0], spot[2], obstacles=Obstacles(wall))
    assert [v["frame"] for v in views] == ["000000.jpg", "000001.jpg"] and views[1]["through"] and "through" not in views[0]
    assert len(gridreview.seeing(poses, K, wh, spot[0], spot[2], k=1, obstacles=Obstacles(wall))) == 1
