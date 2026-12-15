"""Printed anchor markers: found in solved frames, placed in 3D, and turned into a scale and an AR anchor."""
import dataclasses

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV without aruco", allow_module_level=True)

from plypipe import colmap_txt, geometry, marker  # noqa: E402

W, H, F = 1280, 960, 900.0


def _look(c, target):
    f = target - c
    f /= np.linalg.norm(f)
    down = np.array([0.0, -1.0, 0.0])
    right = np.cross(down, f)
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    return R, -R @ c


def _scene(tmp_path, units_per_m=0.37, marker_id=3, n=8, centre_m=(0.3, 1.4, 2.0), start=0):
    """A marker 0.18 m wide on a wall (z = 2 m, facing -z), in a model whose units are 0.37 of a metre's;
    n cameras 1.2-2.5 m in front of it at assorted angles, frames named from `start`.
    Returns (model, images dir, true corners in model units)."""
    s = 0.18 * units_per_m
    centre = np.array(centre_m) * units_per_m
    C = centre + np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]])  # TL TR BR BL seen from -z
    C[:, 0] *= -1  # seen from -z, image-right is world -x
    C[:, 0] += 2 * centre[0]
    big = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, 600)
    big = cv2.copyMakeBorder(big, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)  # the sheet's white margin
    src = np.array([[100, 100], [700, 100], [700, 700], [100, 700]], np.float32)
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
    rng = np.random.default_rng(0)
    imgs = tmp_path / "images"
    imgs.mkdir(exist_ok=True)
    ims = []
    for i in range(n):
        a = np.radians(-35 + 70 * i / max(1, n - 1))
        d = (1.2 + 1.3 * (i % 3) / 2) * units_per_m
        cam = centre + np.array([np.sin(a) * d, 0.15 * units_per_m * ((i % 2) * 2 - 1), -np.cos(a) * d])
        R, t = _look(cam, centre + rng.normal(0, 0.05 * units_per_m, 3))
        uv = np.array([(K @ (R @ X + t))[:2] / (K @ (R @ X + t))[2] for X in C], np.float32)
        Hm = cv2.getPerspectiveTransform(src, uv)
        img = cv2.warpPerspective(big, Hm, (W, H), borderValue=200)
        img = np.clip(img.astype(float) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        name = f"{start + i:06d}.jpg"
        cv2.imwrite(str(imgs / name), img)
        ims.append(colmap_txt.Image(start + i + 1, geometry.mat_to_quat(R), t, 1, name, ""))
    model = colmap_txt.Model([f"1 PINHOLE {W} {H} {F} {F} {W / 2} {H / 2}"], ims, np.arange(0), np.zeros((0, 3)),
                             np.zeros((0, 3), np.uint8), np.zeros(0), np.zeros(0, np.int32), [])
    return model, imgs, C


def test_marker_gives_scale_and_corners(tmp_path):
    model, imgs, C = _scene(tmp_path)
    found = marker.find(model, imgs)
    assert len(found) == 1 and found[0]["id"] == 3 and found[0]["ok"], found
    m = found[0]
    assert m["views"] >= 6
    assert abs(m["scale"] - 1 / 0.37) / (1 / 0.37) < 0.01, m          # metres per model unit within 1 %
    got = np.asarray(m["cornersModel"])
    assert np.abs(got - C).max() < 0.004, (got, C)                      # each corner within 4 mm (model units ~ 1 cm)
    s, info = marker.scale_from(found)
    assert abs(s - 1 / 0.37) < 0.03 and info["markers"] == [3]


def test_anchor_pose_in_twin_metres(tmp_path):
    model, imgs, C = _scene(tmp_path)
    found = marker.find(model, imgs)
    T = np.diag([1 / 0.37, 1 / 0.37, 1 / 0.37, 1.0])                   # the align transform: model units -> metres
    a = marker.anchors(found, T)[0]
    assert np.allclose(a["position"], np.array([0.3, 1.4, 2.0]), atol=0.01), a
    assert np.allclose(a["normal"], [0, 0, -1], atol=0.05), a           # the printed face looks back at the cameras
    side = np.linalg.norm(np.asarray(a["corners"])[1] - np.asarray(a["corners"])[0])
    assert abs(side - 0.18) < 0.003


def test_moved_sheet_keeps_one_spot(tmp_path):
    """The sheet slipped 39 cm between two passes: the spot with more views is the marker, the other is reported,
    and the square is not a blend of the two."""
    a, imgs, C = _scene(tmp_path, n=8)
    b, _, _ = _scene(tmp_path, n=6, centre_m=(0.49, 1.06, 2.0), start=100)
    walk = [colmap_txt.Image(1000 + i, a.images[0].qvec, a.images[0].tvec, 1, f"{20 + i:06d}.jpg", "") for i in range(40)]
    model = dataclasses.replace(a, images=a.images + walk + b.images)   # the walk in between never sees the sheet
    found = marker.find(model, imgs)
    assert len(found) == 1 and found[0]["ok"], found
    m = found[0]
    assert m["frames"] == 14 and m["views"] >= 6, m
    assert np.abs(np.asarray(m["cornersModel"]) - C).max() < 0.004
    assert abs(m["scale"] - 1 / 0.37) / (1 / 0.37) < 0.01, m
    assert len(m["moved"]) == 1 and abs(m["moved"][0]["offsetM"] - 0.39) < 0.02, m["moved"]


def test_too_few_views_is_not_a_marker(tmp_path):
    model, imgs, _ = _scene(tmp_path, n=3)
    found = marker.find(model, imgs)
    assert not marker.scale_from(found)


def test_sheet_prints_the_right_size(tmp_path):
    p = marker.sheet(tmp_path / "m.pdf", 7, 0.18)
    b = p.read_bytes()
    assert b.startswith(b"%PDF") and b.rstrip().endswith(b"%%EOF")
    g = marker.cells(7)
    assert g.shape == (6, 6) and g[0].all() and g[-1].all() and g[:, 0].all() and g[:, -1].all()   # black border
