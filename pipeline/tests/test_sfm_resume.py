"""No camera solve thrown away (plypipe.sfm_resume) and the video cut again where frames failed (plypipe.refill)."""

import json
import os
import shutil
import signal
import subprocess
import threading
from pathlib import Path

import pytest

from plypipe import refill, sfm_resume
from plypipe.util import Ctx, Paused


class _Log:
    def emit(self, *a, **k):
        pass


# ---- refill: pure parts ---------------------------------------------------------------------------------------------

def _index(n, clip="a.mp4", step=0.5, start=0):
    return {f"{start + i:06d}.jpg": {"frame": f"{start + i:06d}.jpg", "clip": clip, "t": i * step} for i in range(n)}


def test_refill_names_sort_between_their_original_and_the_next_one():
    names = ["000011.jpg", "000012.jpg", refill.refill_name("000011.jpg", 0.25), refill.refill_name("000011.jpg", 0.05)]
    assert sorted(names) == ["000011.jpg", "000011_000050.jpg", "000011_000250.jpg", "000012.jpg"]
    assert refill.is_refill("000011_000250.jpg") and not refill.is_refill("000011.jpg")


def test_a_run_of_failed_frames_becomes_one_window_between_its_registered_neighbours():
    idx = _index(10)
    names = sorted(idx)
    reg = set(names) - {"000003.jpg", "000004.jpg", "000005.jpg"}
    (g,) = refill.gaps(names, reg, idx)
    assert g["missing"] == ["000003.jpg", "000004.jpg", "000005.jpg"]
    assert (g["before"], g["after"], g["t0"], g["t1"]) == ("000002.jpg", "000006.jpg", 1.0, 3.0)


def test_gaps_stay_inside_their_clip_and_a_clip_that_never_joined_is_left_alone():
    idx = {**_index(6, "a.mp4"), **_index(6, "b.mp4", start=6)}
    names = sorted(idx)
    reg = {f"{i:06d}.jpg" for i in (0, 1, 2, 3)}  # a: 4 and 5 lost at its end; b: never joined
    gaps = refill.gaps(names, reg, idx)
    assert [(g["clip"], g["missing"], g["after"]) for g in gaps] == [("a.mp4", ["000004.jpg", "000005.jpg"], None)]
    assert gaps[0]["t0"] == 1.5 and gaps[0]["t1"] == 2.5


def test_planned_times_skip_frames_the_clip_already_has_and_spans_marked_to_skip():
    g = {"t0": 1.0, "t1": 3.0}
    times = refill.plan_times(g, 2.0, have=[1.0, 2.0, 3.0])
    assert times == [1.5, 2.5]
    assert refill.plan_times(g, 4.0, have=[1.0, 2.0, 3.0], skip=[(2.2, 3.0)]) == [1.25, 1.5, 1.75]


def test_pairs_join_each_new_frame_to_its_neighbours_in_the_same_clip_only(tmp_path):
    names = ["000001.jpg", "000002.jpg", "000002_000300.jpg", "000003.jpg", "000004.jpg"]
    clip_of = {n: ("a" if n < "000004" else "b") for n in names}
    n = refill.write_pairs(tmp_path / "p.txt", ["000002_000300.jpg"], names, clip_of, k=2)
    pairs = {tuple(line.split()) for line in (tmp_path / "p.txt").read_text().splitlines()}
    assert n == 3 and pairs == {("000002.jpg", "000002_000300.jpg"), ("000001.jpg", "000002_000300.jpg"),
                                ("000002_000300.jpg", "000003.jpg")}


def test_the_index_takes_new_frames_in_name_order_and_forgets_failed_ones(tmp_path):
    (tmp_path / "frames_index.json").write_text(json.dumps(list(_index(3).values())))
    refill.update_index(tmp_path, [{"frame": "000000_000250.jpg", "clip": "a.mp4", "t": 0.25, "refill": True},
                                   {"frame": "000001_000250.jpg", "clip": "a.mp4", "t": 0.75, "refill": True}],
                        {"000001_000250.jpg"})
    assert [r["frame"] for r in json.loads((tmp_path / "frames_index.json").read_text())] == \
        ["000000.jpg", "000000_000250.jpg", "000001.jpg", "000002.jpg"]


# ---- the database is kept when the settings match -------------------------------------------------------------------

def _ctx(tmp_path, **opts):
    (tmp_path / ".done").mkdir(exist_ok=True)
    (tmp_path / ".done" / "frames.json").write_text('{"source": "video", "kept": 30}')
    return Ctx(out=tmp_path, log=_Log(), opts=opts)


def test_a_database_is_kept_only_with_the_settings_it_was_made_with(tmp_path):
    ctx = _ctx(tmp_path)
    cdir = tmp_path / "colmap"
    sig = sfm_resume.signature(ctx, "sift", None, False)
    sfm_resume.write_signature(cdir, sig)
    assert sfm_resume.kept_database(cdir, sig) is None  # no database yet
    (cdir / "database.db").write_bytes(b"x")
    assert sfm_resume.kept_database(cdir, sig) == "partial"
    (cdir / "matching.json").write_text("{}")
    assert sfm_resume.kept_database(cdir, sig) == "matched"
    assert sfm_resume.kept_database(cdir, sfm_resume.signature(_ctx(tmp_path, loop_period=1), "sift", None, False)) is None
    assert sfm_resume.kept_database(cdir, sfm_resume.signature(ctx, "aliked", None, False)) is None
    (tmp_path / ".done" / "frames.json").write_text('{"source": "video", "kept": 31}')  # frames were cut again
    assert sfm_resume.kept_database(cdir, sfm_resume.signature(ctx, "sift", None, False)) is None


# ---- the worker carries a stopped solve -----------------------------------------------------------------------------

def test_a_checkpoint_of_a_stopped_solve_carries_the_frames_and_colmap(tmp_path):
    from plypipe import worker
    out = tmp_path
    for d in ("frames", "colmap", "train", ".done"):
        (out / d).mkdir()
    (out / "colmap" / "database.db").write_bytes(b"x")
    assert worker.sfm_partial(out)
    assert {p.name for p in worker._ckpt_files(out)} >= {"frames", "colmap"}
    assert "train" not in {p.name for p in worker._ckpt_files(out)}
    (out / ".done" / "sfm.json").write_text("{}")
    assert not worker.sfm_partial(out)
    assert not {"frames", "colmap"} & {p.name for p in worker._ckpt_files(out)}


# ---- on a real solve ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def matched_scene(tmp_path_factory):
    """40 views of the synthetic room, SIFT features and exhaustive matches in a database."""
    pycolmap = pytest.importorskip("pycolmap")
    import cv2
    import test_sfm_e2e as e2e
    from synth import camera_loop
    e2e.W_IMG, e2e.H_IMG, e2e.F = 640, 480, 467.0
    root = tmp_path_factory.mktemp("resume")
    (root / "frames").mkdir()
    fcs = e2e.faces()
    for i, (c, R) in enumerate(zip(*camera_loop(40, inward=True))):
        cv2.imwrite(str(root / "frames" / f"{i:06d}.jpg"), e2e.render(R, c, fcs), [cv2.IMWRITE_JPEG_QUALITY, 92])
    db = root / "colmap" / "database.db"
    db.parent.mkdir()
    pycolmap.extract_features(db, root / "frames", camera_mode=pycolmap.CameraMode.SINGLE,
                              extraction_options=pycolmap.FeatureExtractionOptions(pycolmap.FeatureExtractorType.SIFT),
                              device=pycolmap.Device("cpu"))
    pycolmap.match_exhaustive(db, matching_options=pycolmap.FeatureMatchingOptions(pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE),
                              device=pycolmap.Device("cpu"))
    return root


@pytest.mark.slow
def test_a_stopped_solve_saves_and_the_next_one_carries_on_from_it(matched_scene, tmp_path):
    import pycolmap
    root = tmp_path / "s"
    shutil.copytree(matched_scene, root)
    cdir, said = root / "colmap", []
    log = lambda msg, **kw: said.append((msg, kw))
    solve = lambda: sfm_resume.solve_incremental(pycolmap, cdir / "database.db", root / "frames", cdir / "out",
                                                 pycolmap.IncrementalPipelineOptions(), cdir=cdir, tag="incremental",
                                                 log=log, n_images=40, every_s=0)
    threading.Timer(2.0, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
    with pytest.raises(Paused):
        solve()
    st = sfm_resume.snapshot_state(cdir / "progress" / "incremental")
    assert st and not st["complete"] and 2 <= st["registered"] < 40
    models = solve()
    assert any("carrying on" in m and kw.get("resumed") == st["registered"] for m, kw in said)
    assert max(m.num_reg_images() for m in models.values()) == 40
    assert sfm_resume.snapshot_state(cdir / "progress" / "incremental")["complete"]
    said.clear()
    assert max(m.num_reg_images() for m in solve().values()) == 40  # finished: kept, not solved again
    assert any("finished in an earlier run" in m for m, _ in said)


@pytest.mark.slow
def test_refill_cuts_the_video_again_where_blurred_frames_lost_the_solve(tmp_path):
    pytest.importorskip("pycolmap")
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg")
    import cv2
    import test_sfm_e2e as e2e
    from synth import camera_loop
    from plypipe import cli
    e2e.W_IMG, e2e.H_IMG, e2e.F = 640, 480, 467.0
    raw, vin, job = tmp_path / "raw", tmp_path / "in", tmp_path / "job"
    raw.mkdir(), vin.mkdir()
    fcs = e2e.faces()
    for i, (c, R) in enumerate(zip(*camera_loop(480, inward=True))):
        cv2.imwrite(str(raw / f"{i:05d}.png"), e2e.render(R, c, fcs))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", str(raw / "%05d.png"), "-c:v", "libx264",
                    "-crf", "16", "-pix_fmt", "yuv420p", str(vin / "walk.mp4")], check=True)
    base = ["run", str(vin), "--out", str(job), "--device-profile", "off", "--quiet"]
    assert cli.main([*base, "--until", "frames", "--fps", "1.5"]) == 0
    for p in sorted((job / "frames").glob("*.jpg"))[12:17]:  # a fast turn: five frames smeared past use
        cv2.imwrite(str(p), cv2.blur(cv2.imread(str(p)), (61, 61)))
    assert cli.main([*base, "--until", "sfm", "--features", "sift", "--device", "cpu", "--mapper", "incremental",
                     "--no-people-mask"]) == 0
    rep = json.loads((job / ".done" / "sfm.json").read_text())
    r = rep["refill"]
    assert r["before"] <= 25 and r["kept"] >= 8 and r["after"] == rep["registered"] > r["before"]
    assert rep["trajectoryJumps"] == 0 and rep["meanReprojErrorPx"] < 0.5
    import pycolmap
    assert len(pycolmap.Reconstruction(job / "colmap" / "sparse" / "0").cameras) == 1  # the phone's one camera
    idx = json.loads((job / "frames_index.json").read_text())
    new = [e for e in idx if e.get("refill")]
    assert len(new) == r["kept"] and all((job / "frames" / e["frame"]).is_file() for e in new)
    assert all(6.0 < e["t"] < 13.0 for e in new)  # inside the blurred stretch (frames 11-17 at 1.5/s)
