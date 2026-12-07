# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import json
import struct

import numpy as np
import pytest

pytest.importorskip("fast_simplification")
pytest.importorskip("xatlas")
trimesh = pytest.importorskip("trimesh")
Image = pytest.importorskip("PIL.Image")

from plypipe import meshweb, openmvs
from plypipe.cli import build_parser


def _write_chart_mesh(path, side=96, atlas_size=2048):
    # Every square is its own randomly placed two-face UV chart.
    chart_count = 4 * side**2
    pitch = atlas_size // (2 * side)
    assert pitch >= 5
    rng = np.random.default_rng(41)
    tiles = rng.permutation(chart_count)
    left, top = (tiles % (2 * side)) * pitch, (tiles // (2 * side)) * pitch
    atlas = np.full((atlas_size, atlas_size, 3), [255, 127, 39], dtype=np.uint8)
    bases = np.array([[162, 55, 78], [58, 143, 130], [55, 91, 174], [144, 131, 50]])
    patch, cell = np.divmod(np.arange(chart_count), side**2)
    y, x = np.divmod(cell, side)
    checker = ((x * 8 // side + y * 8 // side) % 2) * 62 - 31
    brightness = checker + (x + y) * (25 / side)
    dy, dx = np.mgrid[:pitch, :pitch]
    for start in range(0, chart_count, 8192):
        batch = slice(start, start + 8192)
        value = bases[patch[batch]] + brightness[batch, None]
        noise = rng.normal(0, 6, (len(value), pitch, pitch, 3))
        atlas[top[batch, None, None] + dy, left[batch, None, None] + dx] = (
            value[:, None, None] + noise).clip(0, 255).astype(np.uint8)

    u = (x[:, None] + [0, 1, 1, 0]) / side + (patch % 2)[:, None]
    v = (y[:, None] + [0, 0, 1, 1]) / side + (patch // 2)[:, None]
    z = 0.015 * np.sin(np.pi * u) * np.sin(np.pi * v)
    vertices = np.stack((u, v, z), axis=-1).reshape(-1, 3)
    s = (left[:, None] + [1.5, pitch - 1.5, pitch - 1.5, 1.5]) / atlas_size
    t = 1 - (top[:, None] + [1.5, 1.5, pitch - 1.5, pitch - 1.5]) / atlas_size
    uv = np.stack((s, t), axis=-1).reshape(-1, 2)
    faces = (4 * np.arange(chart_count)[:, None, None] + [[0, 1, 2], [0, 2, 3]]).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces,
                           visual=trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(atlas)), process=False)
    mesh.export(path)


def test_make_web_keeps_texture_across_uv_charts(tmp_path):
    original = tmp_path / "openmvs.glb"
    web = tmp_path / "openmvs-web.glb"
    _write_chart_mesh(original)
    target = 6_000
    report = meshweb.make_web(original, web, target_faces=target, atlas=512)
    assert report["facesIn"] == 4 * 96**2 * 2
    assert 0.85 * target <= report["facesOut"] <= 1.15 * target
    assert report["layout"] == "xatlas"
    assert set(report["seconds"]) == {"decimate", "layout", "bake", "write"}
    assert all(value > 0 for value in report["seconds"].values())
    assert report["bytes"] == web.stat().st_size < original.stat().st_size / 8
    assert report["atlasSize"] == 512
    assert report["textureMeanAbsoluteRgbError"] < 8

    data = web.read_bytes()
    json_size = struct.unpack_from("<I", data, 12)[0]
    manifest = json.loads(data[20:20 + json_size])
    assert len(manifest["images"]) == 1
    assert manifest["images"][0]["mimeType"] == "image/jpeg"
    assert "bufferView" in manifest["images"][0]
    actual, = meshweb._load_meshes(web)
    assert actual.visual.material.baseColorTexture.format == "JPEG"
    assert actual.visual.material.baseColorTexture.size == (512, 512)
    assert len(actual.faces) == report["facesOut"]
    assert len(actual.vertices) == report["verticesOut"]
    rng = np.random.default_rng(12)
    actual.visual.uv = rng.permutation(actual.visual.uv)
    assert meshweb._texture_error(meshweb._load_meshes(original), [actual]) > 25


@pytest.mark.parametrize("layout", ["xatlas", "triangle-pair-grid"])
def test_rebake_keeps_opposite_sides_of_thin_sheet(tmp_path, monkeypatch, layout):
    xy = np.array([[0, 0], [0.08, 0], [0.08, 0.08], [0, 0.08]])
    vertices = np.column_stack((np.tile(xy, (2, 1)), np.repeat([0, 0.01], 4)))
    faces = [[2, 1, 0], [3, 2, 0], [4, 5, 6], [4, 6, 7]]
    atlas = np.empty((32, 64, 3), dtype=np.uint8)
    blue, red = [30, 52, 216], [220, 48, 30]
    atlas[:, :32], atlas[:, 32:] = blue, red
    uv = np.tile([[0.05, 0.1], [0.45, 0.1], [0.45, 0.9], [0.05, 0.9]], (2, 1))
    uv[4:, 0] += 0.5
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(atlas)))
    original, web = tmp_path / "sheet.glb", tmp_path / "sheet-web.glb"
    mesh.export(original)

    decimate = meshweb._decimate

    def move_top_towards_bottom(*args):
        points, indices = decimate(*args)
        # The top is now closer to the blue underside than to the red source
        # surface. Even several nearest samples can all belong to the underside.
        points[points[:, 2] > 0, 2] = 0.002
        return points, indices

    monkeypatch.setattr(meshweb, "_decimate", move_top_towards_bottom)
    if layout == "triangle-pair-grid":
        monkeypatch.setattr(meshweb, "_LAYOUT_TIMEOUT", 0)
        with pytest.warns(RuntimeWarning, match="xatlas exceeded"):
            report = meshweb.make_web(original, web, target_faces=4, atlas=128)
    else:
        report = meshweb.make_web(original, web, target_faces=4, atlas=128)
    assert report["layout"] == layout
    actual, = meshweb._load_meshes(web)
    rng = np.random.default_rng(12)
    weights = rng.dirichlet([1, 1, 1], size=1000)
    for direction, colour in [(-1, blue), (1, red)]:
        side = actual.faces[actual.face_normals[:, 2] * direction > 0.99]
        assert len(side) == 2
        texcoords = np.einsum("ni,fij->fnj", weights, actual.visual.uv[side]).reshape(-1, 2)
        samples = meshweb._sample_atlas(actual.visual.material.baseColorTexture, texcoords)
        assert np.abs(samples - colour).mean() < 5


@pytest.mark.parametrize("web_faces", [0, 20])
def test_openmvs_build_web_flag(tmp_path, monkeypatch, web_faces):
    surface = tmp_path / "surface.ply"
    source = tmp_path / "textured.glb"
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]],
                           visual=trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [0, 1]],
                                                               image=Image.new("RGB", (8, 8), "green")))
    mesh.export(surface)
    mesh.export(source)
    monkeypatch.setattr(openmvs, "prepare_inputs", lambda *_: (2, False))
    for name in ("InterfaceCOLMAP", "TextureMesh"):
        tool = tmp_path / name
        tool.write_text("#!/bin/sh\nexit 0\n")
        tool.chmod(0o755)

    def pack_texture(_obj, glb):
        glb.write_bytes(source.read_bytes())
        return 1

    monkeypatch.setattr(openmvs, "pack_texture", pack_texture)
    out = tmp_path / "candidate"
    args = build_parser().parse_args(["openmvs", str(tmp_path), "--out", str(out), "--surface", str(surface),
                                      "--bin-dir", str(tmp_path), "--web-faces", str(web_faces), "--web-atlas", "16"])
    assert openmvs.main(args) == 0
    report = json.loads((out / "openmvs-report.json").read_text())
    assert (out / "openmvs.glb").read_bytes() == source.read_bytes()
    assert (out / "openmvs-web.glb").exists() == bool(web_faces)
    if web_faces:
        assert report["web"]["file"] == "openmvs-web.glb"
        assert report["web"]["atlasSize"] == 16
        assert report["web"]["facesOut"] == 1
    else:
        assert "web" not in report
