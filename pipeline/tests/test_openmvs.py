import json
import struct

import pytest

from plypipe import openmvs
from plypipe.cli import build_parser


def test_two_textures_travel_inside_one_glb(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("trimesh")
    for name, colour in (("red", "red"), ("green", "green")):
        Image.new("RGB", (2, 2), colour).save(tmp_path / f"{name}.png")
    (tmp_path / "two.mtl").write_text(
        "newmtl red\nmap_Kd red.png\nnewmtl green\nmap_Kd green.png\n")
    obj = tmp_path / "two.obj"
    obj.write_text("mtllib two.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
                   "vt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\n"
                   "usemtl red\nf 1/1 2/2 3/3\nusemtl green\nf 2/2 4/4 3/3\n")
    glb = tmp_path / "two.glb"
    assert openmvs.pack_texture(obj, glb) == 2
    contents = glb.read_bytes()
    size = struct.unpack_from("<I", contents, 12)[0]
    manifest = json.loads(contents[20:20 + size])
    assert len(manifest["images"]) == 2
    assert all("bufferView" in atlas and "uri" not in atlas for atlas in manifest["images"])
    assert all("uri" not in buf for buf in manifest["buffers"])


def test_rejected_surface_only_writes_a_report(tmp_path, monkeypatch):
    pytest.importorskip("trimesh")
    surface = tmp_path / "fragmented.ply"
    surface.write_text("ply\nformat ascii 1.0\nelement vertex 6\nproperty float x\nproperty float y\n"
                       "property float z\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n"
                       "0 0 0\n1 0 0\n0 1 0\n0 0 2\n1 0 2\n0 1 2\n3 0 1 2\n3 3 4 5\n")
    out = tmp_path / "candidate"
    args = build_parser().parse_args(["openmvs", str(tmp_path), "--out", str(out), "--surface", str(surface),
                                      "--max-components", "1", "--bin-dir", str(tmp_path)])
    tool = tmp_path / "InterfaceCOLMAP"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    monkeypatch.setattr(openmvs, "prepare_inputs", lambda *_: (5, False))
    assert openmvs.main(args) == 2
    report = json.loads((out / "openmvs-report.json").read_text())
    assert report["topology"]["components"] == 2
    assert report["topology"]["largestComponentTriangleShare"] == 0.5
    assert report["status"] == "rejected"
    assert not (out / "openmvs.glb").exists()
    assert openmvs.main(args) == 1
    assert json.loads((out / "openmvs-report.json").read_text()) == report
