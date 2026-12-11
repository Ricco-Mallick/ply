import json
import shutil
import sqlite3
import subprocess

import pytest

from plypipe import lens
from plypipe.log import Log
from plypipe.stages import frames
from plypipe.util import Ctx

# ffprobe's answer for a real DJI Osmo Action 5 Pro clip (DJI_20261128142819_0086_D.MP4, 4K 120 fps), to the query
# lens.probe sends: the encoder tag, DJI's "djmd" metadata track, and a video track whose handler name says nothing
DJI_PROBE = {"programs": [], "stream_groups": [], "streams": [
    {"codec_tag_string": "hvc1", "tags": {"handler_name": "VideoHandler"}},
    {"codec_tag_string": "mp4a", "tags": {"handler_name": "SoundHandler"}},
    {"codec_tag_string": "djmd", "tags": {"handler_name": "DJI meta"}},
    {"codec_tag_string": "tmcd", "tags": {"handler_name": "TimeCodeHandler"}},
    {"codec_tag_string": "[0][0][0][0]"}], "format": {"tags": {"encoder": "DJI OsmoAction5 Pro"}}}
IPHONE_PROBE = {"streams": [{"codec_tag_string": "hvc1", "tags": {"handler_name": "Core Media Video"}},
                            {"codec_tag_string": "mebx", "tags": {"handler_name": "Core Media Metadata"}}],
                "format": {"tags": {}}}
APP_NAME = "clip-01-DJI_20261128142819_0086_D.MP4"  # the capture app's name for an uploaded DJI clip


def ctx_at(tmp_path, lens_rec=None, **opts):
    if lens_rec is not None:
        (tmp_path / ".done").mkdir(parents=True, exist_ok=True)
        (tmp_path / ".done" / "frames.json").write_text(json.dumps({"source": "video", "lens": lens_rec}))
    return Ctx(out=tmp_path, log=Log(tmp_path, quiet=True), opts=opts)


def test_a_real_dji_clip_is_known_by_its_encoder_tag():
    tags = lens.tags_of(DJI_PROBE)
    assert tags == {"encoder": "DJI OsmoAction5 Pro", "handlers": ["VideoHandler", "SoundHandler", "DJI meta", "TimeCodeHandler"],
                    "codecTags": ["hvc1", "mp4a", "djmd", "tmcd", "[0][0][0][0]"]}
    assert lens.camera_of("anything.mp4", tags) == {"camera": "DJI OsmoAction5 Pro", "wide": True, "by": "encoder tag"}


def test_without_the_encoder_tag_the_dji_track_then_the_name_still_tell():
    remuxed = {**DJI_PROBE, "format": {"tags": {"encoder": "Lavf61.1.100"}}}      # re-muxed: encoder rewritten, tracks kept
    assert lens.camera_of("a.mp4", lens.tags_of(remuxed)) == {"camera": "DJI", "wide": True, "by": "DJI metadata track"}
    bare = lens.tags_of({})                                                       # tags stripped entirely
    assert lens.camera_of(APP_NAME, bare) == {"camera": "DJI", "wide": True, "by": "file name"}
    assert lens.camera_of("DJI_20261128142819_0086_D.MP4", bare)["wide"]
    assert lens.camera_of("dji_20261128142819_0086_d.mp4", bare)["wide"]          # a lower-cased copy
    for name in ("MYDJI_20261128.mp4", "DJI_clip.mp4", "IMG_6153.MOV", "walk.mp4"):  # look-alikes are not DJI
        assert not lens.camera_of(name, bare)["wide"], name


def test_gopro_by_its_metadata_track_or_name_and_a_phone_by_neither():
    gopro = {"streams": [{"codec_tag_string": "hvc1", "tags": {"handler_name": "GoPro H.265"}},
                         {"codec_tag_string": "gpmd", "tags": {"handler_name": "GoPro MET"}}], "format": {"tags": {}}}
    assert lens.camera_of("x.mp4", lens.tags_of(gopro)) == {"camera": "GoPro", "wide": True, "by": "GoPro metadata track"}
    assert lens.camera_of("clip-02-GX010042.MP4", lens.tags_of({}))["camera"] == "GoPro"
    assert lens.camera_of("IMG_6153.MOV", lens.tags_of(IPHONE_PROBE)) == {"camera": None, "wide": False, "by": None}


def test_any_action_camera_clip_makes_the_capture_opencv_and_mixed_ones_are_named():
    dji = lens.camera_of("a.mp4", lens.tags_of(DJI_PROBE))
    phone = lens.camera_of("IMG_1.MOV", lens.tags_of(IPHONE_PROBE))
    assert lens.choose({"IMG_1.MOV": phone, "IMG_2.MOV": phone})["model"] == "SIMPLE_RADIAL"
    both = lens.choose({"DJI_1.MP4": dji, "DJI_2.MP4": dji})
    assert both["model"] == "OPENCV" and "mixed" not in both
    assert both["why"] == "2 of 2 clips from a wide action camera (DJI OsmoAction5 Pro, by its encoder tag)"
    mixed = lens.choose({"DJI_1.MP4": dji, "IMG_1.MOV": phone})
    assert mixed["model"] == "OPENCV" and mixed["mixed"] == ["IMG_1.MOV"]


def test_an_explicit_model_wins_the_recorded_one_comes_next_then_the_default(tmp_path):
    dji = lens.choose({APP_NAME: lens.camera_of(APP_NAME, lens.tags_of({}))})
    assert lens.resolve(ctx_at(tmp_path / "a", dji)) == ("OPENCV", dji["why"])
    model, why = lens.resolve(ctx_at(tmp_path / "b", dji, camera_model="SIMPLE_RADIAL"))
    assert model == "SIMPLE_RADIAL" and why.startswith("--camera-model (the clips suggest OPENCV")
    assert lens.overruled(ctx_at(tmp_path / "b", dji, camera_model="SIMPLE_RADIAL"))
    assert not lens.overruled(ctx_at(tmp_path / "c", dji, camera_model="OPENCV_FISHEYE"))     # wider is a fair choice
    assert lens.resolve(ctx_at(tmp_path / "d", dji, camera_model="OPENCV")) == ("OPENCV", "--camera-model")
    assert lens.resolve(ctx_at(tmp_path / "e"))[0] == "SIMPLE_RADIAL"                          # photos, AR, an old job
    (tmp_path / "f" / ".done").mkdir(parents=True)
    (tmp_path / "f" / ".done" / "frames.json").write_text("{not json")
    assert lens.resolve(ctx_at(tmp_path / "f"))[0] == "SIMPLE_RADIAL"


def test_the_resume_signature_follows_the_resolved_model(tmp_path):
    from plypipe import sfm_resume
    dji = lens.choose({APP_NAME: lens.camera_of(APP_NAME, lens.tags_of({}))})
    assert sfm_resume.signature(ctx_at(tmp_path / "a", dji), "sift", None, False)["cameraModel"] == "OPENCV"
    assert sfm_resume.signature(ctx_at(tmp_path / "b"), "sift", None, False)["cameraModel"] == "SIMPLE_RADIAL"


needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed")


def clip(path, handler=None, seconds=3):
    tag = ["-metadata:s:v:0", f"handler_name={handler}"] if handler else []
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=10:duration={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", *tag, str(path)], check=True)
    return path


@needs_ffmpeg
def test_probe_reads_the_tracks_of_a_real_file(tmp_path):
    tags = lens.probe(clip(tmp_path / "a.mp4", handler="DJI meta"))
    assert "DJI meta" in tags["handlers"] and tags["encoder"].startswith("Lavf")
    assert lens.camera_of("a.mp4", tags)["by"] == "DJI metadata track"
    assert lens.probe(tmp_path / "missing.mp4") == {"encoder": None, "handlers": [], "codecTags": []}


@needs_ffmpeg
def test_the_frames_stage_records_the_lens_for_one_clip_and_for_several(tmp_path):
    one = Ctx(out=tmp_path / "o1", log=Log(tmp_path / "o1", quiet=True), opts={"fps": 2.5, "oversample": 2, "long_side": 160})
    rep = frames.run_stage(one, clip(tmp_path / APP_NAME))
    assert rep["source"] == "video" and rep["lens"]["model"] == "OPENCV" and rep["lens"]["clips"][APP_NAME]["by"] == "file name"
    src = tmp_path / "capture"
    src.mkdir()
    clip(src / "clip-01-walk.mp4")
    clip(src / "clip-02-walk.mp4")
    two = Ctx(out=tmp_path / "o2", log=Log(tmp_path / "o2", quiet=True), opts={"fps": 2.5, "oversample": 2, "long_side": 160})
    rep = frames.run_stage(two, src)
    assert rep["source"] == "videos" and rep["lens"]["model"] == "SIMPLE_RADIAL"
    clip(src / APP_NAME)
    three = Ctx(out=tmp_path / "o3", log=Log(tmp_path / "o3", quiet=True), opts={"fps": 2.5, "oversample": 2, "long_side": 160})
    rep = frames.run_stage(three, src)
    assert rep["lens"]["model"] == "OPENCV" and rep["lens"]["mixed"] == ["clip-01-walk.mp4", "clip-02-walk.mp4"]
    log = [json.loads(line) for line in (tmp_path / "o3" / "log.jsonl").read_text().splitlines()]
    assert any(e["event"] == "warn" and "different cameras" in e["msg"] for e in log)


def _db_models(db) -> set[int]:
    with sqlite3.connect(db) as con:
        return {m for (m,) in con.execute("SELECT model FROM cameras")}


@pytest.mark.slow
def test_a_dji_named_walk_solves_with_opencv_unless_told_otherwise(tmp_path, monkeypatch):
    """The whole path through the CLI: the frames stage reads the name, the solve builds and keeps an OPENCV camera,
    and the report says so. An explicit --camera-model still wins (checked on the database, after matching)."""
    pycolmap = pytest.importorskip("pycolmap")
    import cv2
    import test_sfm_e2e as e2e
    from synth import camera_loop
    from plypipe import cli
    # monkeypatch puts the renderer's size back afterwards: test_sfm_e2e's room test reads the same module globals
    for name, value in (("W_IMG", 640), ("H_IMG", 480), ("F", 467.0)):
        monkeypatch.setattr(e2e, name, value)
    raw, vin = tmp_path / "raw", tmp_path / "in"
    raw.mkdir(), vin.mkdir()
    fcs = e2e.faces()
    for i, (c, R) in enumerate(zip(*camera_loop(48, inward=True))):
        cv2.imwrite(str(raw / f"{i:03d}.png"), e2e.render(R, c, fcs))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", str(raw / "%03d.png"), "-c:v", "libx264",
                    "-crf", "16", "-pix_fmt", "yuv420p", str(vin / APP_NAME)], check=True)
    base = ["run", str(vin), "--device-profile", "off", "--quiet", "--fps", "2.5", "--features", "sift", "--device", "cpu",
            "--matcher", "exhaustive", "--no-people-mask", "--no-refill"]
    job = tmp_path / "job"
    assert cli.main([*base, "--out", str(job), "--until", "sfm"]) == 0
    sfm = json.loads((job / "report.json").read_text())["sfm"]
    assert sfm["cameraModel"] == "OPENCV" and "file name" in sfm["cameraModelWhy"] and sfm["registeredRatio"] > 0.9, sfm
    rec = pycolmap.Reconstruction(str(job / "colmap" / "sparse" / "0"))
    assert {c.model.name for c in rec.cameras.values()} == {"OPENCV"}
    assert _db_models(job / "colmap" / "database.db") == {4}                     # OPENCV's id in COLMAP
    told = tmp_path / "told"
    assert cli.main([*base, "--out", str(told), "--until", "sfm", "--camera-model", "SIMPLE_RADIAL",
                     "--sfm-part", "match", "--split-min", "1"]) == 0
    assert _db_models(told / "colmap" / "database.db") == {2}                    # SIMPLE_RADIAL
    log = [json.loads(line) for line in (told / "log.jsonl").read_text().splitlines()]
    assert any(e["stage"] == "sfm" and e["event"] == "warn" and "the clips suggest OPENCV" in e["msg"] for e in log)
