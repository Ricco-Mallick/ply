# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""plypipe.pieces: every piece of a split camera solve registered onto a laser scan and merged into one model."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).parent))

from pieces_scene import build, office, split_solve, walk, write_scan, similarity  # noqa: E402
from plypipe import colmap_txt, geometry, pieces  # noqa: E402


@pytest.fixture(scope="module")
def solve():
    return split_solve()


def _centres_by_name(model) -> dict:
    ims = sorted(model.images, key=lambda im: im.name)
    c, _, _ = model.cameras()
    return {im.name: ci for im, ci in zip(ims, c)}


def test_merge_offsets_ids_and_keeps_tracks_consistent(tmp_path):
    pycolmap = pytest.importorskip("pycolmap")
    rng = np.random.default_rng(0)
    room = office(rng, step=0.08)
    c1, r1 = walk((2.0, 2.0), 0.5, 12, -0.3, seed=1)
    c2, r2 = walk((5.0, 4.0), 0.5, 10, -0.3, seed=2)
    m1, _ = build(room, c1, r1, np.eye(4), [f"a_{i}.jpg" for i in range(12)], max_points=800)
    m2, _ = build(room, c2, r2, np.eye(4), [f"b_{i}.jpg" for i in range(10)], max_points=600)
    m2.cameras_lines = ["# c", "1 PINHOLE 160 120 90 90 80 60"]    # its own intrinsics
    merged = colmap_txt.merge([m1, m2])
    colmap_txt.write_model(merged, tmp_path / "m")
    rec = pycolmap.Reconstruction(str(tmp_path / "m"))            # refuses dangling or inconsistent references
    assert rec.num_reg_images() == 22 and rec.num_points3D() == m1.num_points + m2.num_points
    assert len(rec.cameras) == 2
    by_name = {im.name: im for im in rec.images.values()}
    assert rec.cameras[by_name["b_3.jpg"].camera_id].params[0] == 90
    for pid, p in list(rec.points3D.items())[::50]:                # every track points at an image that sees it
        for el in p.track.elements:
            assert rec.images[el.image_id].points2D[el.point2D_idx].point3D_id == pid
    got = _centres_by_name(merged)
    assert np.allclose(got["b_3.jpg"], c2[3], atol=1e-6)
    colmap_txt.write_model_bin(merged, tmp_path / "b")             # gsplat's reader path
    assert pycolmap.Reconstruction(str(tmp_path / "b")).num_points3D() == rec.num_points3D()


@pytest.mark.slow
def test_pieces_register_onto_the_scan_and_a_blank_ceiling_is_refused(solve):
    ref = pieces.view_distance(colmap_txt.transformed(solve["models"]["main"], np.linalg.inv(solve["T"]["main"])))
    out = {}
    for k in ("a", "b", "ceiling"):
        m = solve["models"][k]
        T_lev, info = pieces.level(m, 1.45, ref)
        lev = colmap_txt.transformed(m, T_lev)
        c, _, _ = lev.cameras()
        scales = pieces.scale_range(info)
        T, rep = pieces.register_piece(pieces.good_points(lev), c, solve["room"], scales)
        out[k] = (T, rep, T_lev, info)
    for k in ("a", "b"):
        T, rep, T_lev, _ = out[k]
        assert T is not None, (k, rep.get("refused"))
        got, _, _ = colmap_txt.transformed(solve["models"][k], T @ T_lev).cameras()
        assert np.abs(got - solve["centres"][k]).max() < 0.05, k
    T, rep, _, info = out["ceiling"]
    assert info["scaleSource"] == "view-distance"                 # no floor under a ceiling-only clip
    assert T is None and rep["refused"]


@pytest.mark.slow
def test_a_blank_floor_piece_slides_and_is_refused_as_ambiguous(solve):
    """Cameras looking down at plain floor: every turn and offset fits the scan's floor alike, so no pose is taken."""
    rng = np.random.default_rng(3)
    floor = rng.uniform([2.6, -0.01, 1.6], [4.4, 0.01, 2.9], (30000, 3))   # clear of the desks
    c, R = walk((3.5, 2.25), 0.4, 24, -1.25, seed=5)
    m, _ = build(floor, c, R, similarity(rng, 0.6), [f"f_{i}.jpg" for i in range(24)], seed=4)
    T_lev, info = pieces.level(m, 1.45, None)
    assert info["scaleSource"] == "camera-height-prior"
    lev = colmap_txt.transformed(m, T_lev)
    cl, _, _ = lev.cameras()
    T, rep = pieces.register_piece(pieces.good_points(lev), cl, solve["room"], pieces.SCALES_LEVELLED)
    assert T is None and rep.get("ambiguous"), rep.get("refused")


@pytest.mark.slow
def test_align_merges_every_piece_into_one_model(tmp_path, solve):
    """align end to end with --scan on a split solve: main + two pieces merged in the scan's frame, the blank
    ceiling piece refused, every merged view undistorted and given scan depth."""
    pycolmap = pytest.importorskip("pycolmap")
    import cv2
    from plypipe.log import Log
    from plypipe.stages import align
    from plypipe.util import Ctx
    out = tmp_path / "job"
    models = solve["models"]
    colmap_txt.write_model(models["main"], out / "dense" / "sparse_txt")
    (out / "dense" / "images").mkdir(parents=True)
    (out / "frames").mkdir()
    for i, k in enumerate(("main", "a", "b", "ceiling")):
        colmap_txt.write_model(models[k], out / "colmap" / "sparse_all" / str(i))
        for im in models[k].images:
            cv2.imwrite(str(out / "frames" / im.name), np.full((120, 160, 3), 90 + 30 * i, np.uint8))
            if k == "main":  # sfm undistorted the main model's frames already
                cv2.imwrite(str(out / "dense" / "images" / im.name), np.full((120, 160, 3), 90, np.uint8))
    write_scan(solve["room"], tmp_path / "scan.npz")
    ctx = Ctx(out=out, log=Log(out, quiet=True), opts={"height_cam": 1.45, "scan": str(tmp_path / "scan.npz")})
    rep = align.run_stage(ctx)
    sc = rep["scan"]
    assert sc["used"], sc
    used = [p for p in sc["pieces"] if p["used"]]
    refused = [p for p in sc["pieces"] if not p["used"]]
    assert len(used) == 2 and len(refused) == 1 and refused[0]["refused"], sc["pieces"]
    n = sum(len(models[k].images) for k in ("main", "a", "b"))
    assert sc["registeredMain"] == 50 and sc["registeredMerged"] == n and sc["images"] == n + 30

    rec = pycolmap.Reconstruction(str(out / "data" / "sparse" / "0"))
    assert rec.num_reg_images() == n
    merged = colmap_txt.read_model(out / "data" / "sparse" / "0")
    got = _centres_by_name(merged)
    # the scan's scene frame vs the room: fixed by the main model's cameras, then the pieces must agree with it
    main_names = sorted(im.name for im in models["main"].images)
    s, R, t = geometry.umeyama(solve["centres"]["main"], np.array([got[nm] for nm in main_names]))
    assert abs(s - 1) < 0.02
    for k in ("a", "b"):
        names = sorted(im.name for im in models[k].images)
        truth = (s * (R @ solve["centres"][k].T)).T + t
        err = np.linalg.norm(np.array([got[nm] for nm in names]) - truth, axis=1)
        assert err.max() < 0.05, (k, err.max())
    images = {p.name for p in (out / "data" / "images").iterdir()}
    assert {im.name for im in merged.images} <= images and not any(nm.startswith("ceiling") for nm in images)
    depth = json.loads((out / "scandepth.json").read_text())["frames"]
    assert any(nm.startswith("a_") for nm in depth) and any(nm.startswith("b_") for nm in depth)

    # a re-run with the merge off goes back to the main model alone and takes the pieces' frames back out
    for f in (out / "scan").glob("*.json"):
        f.unlink()
    ctx.opts["no_scan_merge"] = True
    rep = align.run_stage(ctx)
    assert pycolmap.Reconstruction(str(out / "data" / "sparse" / "0")).num_reg_images() == 50
    assert not any(p.name.startswith(("a_", "b_")) for p in (out / "dense" / "images").iterdir())


def test_a_tight_scan_fit_allows_more_tilt_than_a_loose_one():
    from plypipe import pieces
    assert pieces.MAX_TILT < pieces.MAX_TILT_GOOD_FIT <= 10.0
    # the 29 Nov office test piece: 2.8 cm median, 61% within 5 cm, tilted 7.2 deg -> accepted under the relaxed gate
    assert 0.0281 <= pieces.GOOD_FIT_MEDIAN_M and 0.611 >= pieces.GOOD_FIT_SHARE and 7.16 <= pieces.MAX_TILT_GOOD_FIT
