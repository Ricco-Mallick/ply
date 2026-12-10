"""Off-path scoring on dataset photos (plypipe.scannetpp): the pose maths and the colour fit, on the CPU."""

import numpy as np

from plypipe import geometry, mushroom, scannetpp


def _sim(scale=2.0, yaw=0.7, t=(1.0, -2.0, 0.5)):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return mushroom.Similarity(scale=scale, R=R, t=np.array(t), rms=0.0, median=0.0, inliers=np.ones(1, bool), n=1)


def _project(view, K, p):
    x = view[:3, :3] @ p + view[:3, 3]
    return (K @ (x / x[2]))[:2], x[2]


def test_a_laser_camera_sees_the_twin_point_where_it_saw_the_laser_point():
    sim = _sim()
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    Rwc = geometry.quat_to_mat(np.array([0.9, 0.1, -0.3, 0.2]))           # laser world-from-camera
    centre = np.array([0.3, 1.2, -0.4])
    laser_pt = centre + Rwc @ np.array([0.2, -0.1, 3.0])                    # 3 m in front of the camera
    view_laser = np.eye(4)
    view_laser[:3, :3], view_laser[:3, 3] = Rwc.T, -Rwc.T @ centre
    twin_pt = (sim.inverse() @ np.r_[laser_pt, 1.0])[:3]
    px_laser, z_laser = _project(view_laser, K, laser_pt)
    px_twin, z_twin = _project(scannetpp.laser_view_to_twin(sim, Rwc, centre), K, twin_pt)
    assert np.allclose(px_laser, px_twin, atol=1e-6)
    assert np.isclose(z_twin, z_laser / sim.scale)                         # twin units: the fit's scale is depth only


def test_colour_correction_undoes_an_exposure_and_white_balance_change():
    rng = np.random.default_rng(0)
    render = rng.random((20, 30, 3)).astype(np.float32) * 0.8
    M = np.array([[0.9, 0.05, 0.0], [0.0, 1.1, 0.05], [0.02, 0.0, 0.8]])
    photo = np.clip(render @ M + np.array([0.05, 0.02, 0.1]), 0, 1).astype(np.float32)
    valid = np.ones((20, 30), bool)
    assert np.abs(scannetpp.colour_correct(render, photo, valid) - photo).max() < 1e-4


def test_sh_bands_are_read_channel_by_channel(tmp_path):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", *[f"f_rest_{i}" for i in range(9)], "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    row = [0, 0, 0, 1, 2, 3, *range(10, 19), 0.0, 0, 0, 0, 1, 0, 0, 0]       # degree 1: 3 bands x 3 channels
    head = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n"
    p = tmp_path / "s.ply"
    p.write_bytes(head.encode() + np.array([row], "<f4").tobytes())
    s = scannetpp.read_splats_sh(p)
    assert s["degree"] == 1 and s["sh"].shape == (1, 4, 3)
    assert s["sh"][0, 0].tolist() == [1, 2, 3]                               # DC
    assert s["sh"][0, 1].tolist() == [10, 13, 16]                            # band 1: red, green, blue blocks
    assert s["sh"][0, 3].tolist() == [12, 15, 18]
    assert np.isclose(s["opacities"][0], 0.5) and np.allclose(s["scales"][0], 1.0)


def test_export_transform_is_undone_for_splats_and_views(tmp_path):
    """scene_clean.ply is written in scene.json's frame; scoring must map it back to the solve's frame."""
    import json
    from plypipe import geometry, scannetpp
    rng = np.random.default_rng(3)
    R = geometry.quat_to_mat(np.array([0.8, 0.3, -0.4, 0.33]) / np.linalg.norm([0.8, 0.3, -0.4, 0.33]))
    s, t = 0.79, np.array([0.35, 1.43, 0.19])
    T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
    (tmp_path / "scene.json").write_text(json.dumps({"transform": T.tolist()}))
    assert scannetpp.export_transform(tmp_path / "scene.ply") is None
    assert np.allclose(scannetpp.export_transform(tmp_path / "scene_clean.ply"), T)
    m = rng.normal(size=(5, 3)); q = rng.normal(size=(5, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True); ls = rng.normal(size=(5, 3))
    mp = s * m @ R.T + t
    qp = np.stack([geometry.mat_to_quat(R @ geometry.quat_to_mat(x)) for x in q])
    m2, q2, ls2 = scannetpp.splats_to_twin(mp, qp, ls + np.log(s), T)
    assert np.allclose(m2, m)
    assert np.allclose(np.abs(np.sum(q2 * q, 1)), 1.0, atol=1e-6)
    assert np.allclose(ls2, ls)
    # a view in the solve's frame and its PLY-frame version put the same point on the same pixel
    V = np.eye(4); V[:3, :3] = geometry.quat_to_mat(np.array([0.9, 0.1, 0.4, 0.1]) / np.linalg.norm([0.9, 0.1, 0.4, 0.1])); V[:3, 3] = [0.2, -0.1, 3.0]
    Vp = scannetpp.view_in_ply_frame(V, T)
    assert np.allclose(Vp[:3, :3] @ Vp[:3, :3].T, np.eye(3), atol=1e-9)
    for p in m:
        a = V @ np.r_[p, 1]; b = Vp @ np.r_[s * R @ p + t, 1]
        assert np.allclose(a[:2] / a[2], b[:2] / b[2])


# ---- dslr_pose_check: the solve against the dataset's own DSLR poses (the bench's gate before any training) -------

def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _fake_model(monkeypatch, centres, rotations):
    """A pycolmap stub holding one solved view per centre (world-from-camera rotation, OpenCV axes)."""
    import sys
    import types

    def view(i, c, Rwc):
        Rcw = Rwc.T
        cw = types.SimpleNamespace(rotation=types.SimpleNamespace(matrix=lambda: Rcw), translation=-Rcw @ c)
        return types.SimpleNamespace(name=f"{i:06d}.jpg", has_pose=True, cam_from_world=lambda: cw)

    images = {i: view(i, c, R) for i, (c, R) in enumerate(zip(centres, rotations))}
    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace(Reconstruction=lambda path: types.SimpleNamespace(images=images)))


def _dataset(tmp_path, centres, rotations):
    """transforms_undistorted.json for those views (nerfstudio: camera-to-world, OpenGL camera axes)."""
    import json
    frames = []
    for i, (c, R) in enumerate(zip(centres, rotations)):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R @ np.diag([1.0, -1.0, -1.0]), c
        frames.append({"file_path": f"images/DSC{i:05d}.JPG", "transform_matrix": T.tolist()})
    d = tmp_path / "raw" / "dslr" / "nerfstudio"
    d.mkdir(parents=True)
    (d / "transforms_undistorted.json").write_text(json.dumps({"frames": frames}))
    return tmp_path / "raw", [f"DSC{i:05d}" for i in range(len(centres))]


def _walk(n=120):
    rng = np.random.default_rng(3)
    centres = [np.array([0.05 * i, 0.3 * np.sin(i / 9), 1.5]) for i in range(n)]
    rotations = [_rot(2, 3 * i) @ _rot(0, 90 + rng.normal(0, 5)) for i in range(n)]
    return centres, rotations


def test_a_correct_solve_in_its_own_frame_and_scale_passes(tmp_path, monkeypatch):
    centres, rotations = _walk()
    raw, names = _dataset(tmp_path, centres, rotations)
    S, R, t = 0.37, _rot(2, 40) @ _rot(0, 17), np.array([4.0, -2.0, 9.0])     # the solve's own similarity frame
    _fake_model(monkeypatch, [S * R @ c + t for c in centres], [R @ Rw for Rw in rotations])
    got = scannetpp.dslr_pose_check(tmp_path / "model", raw, names)
    assert got["views"] == 120 and abs(got["scale"] - 1 / S) < 1e-3
    assert got["positionM"]["max"] < 1e-6 and got["rotationDeg"]["max"] < 1e-3 and got["over10cm"] == 0


def test_a_stretch_glued_on_metres_away_fails_even_with_every_window_right(tmp_path, monkeypatch):
    """A glued solve in miniature: stretches shifted 3 m with the right rotations, each one perfect on its own."""
    centres, rotations = _walk()
    raw, names = _dataset(tmp_path, centres, rotations)
    glued = [c + (np.array([0.0, 3.0, 0.0]) if (i // 20) % 2 else 0) for i, c in enumerate(centres)]
    _fake_model(monkeypatch, glued, rotations)
    got = scannetpp.dslr_pose_check(tmp_path / "model", raw, names)
    assert got["positionM"]["p95"] > 1.0 and got["over10cm"] > 60       # the bench gate trains only under 0.10 m p95
