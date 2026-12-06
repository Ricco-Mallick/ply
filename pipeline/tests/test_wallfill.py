"""Filling gaps in walls and ceilings (bench item F1): a missed patch of wall is filled; a door, a window with
something seen through it, and wall hidden behind a cupboard are not."""
import numpy as np

from plypipe import clean, wallfill

RNG = np.random.default_rng(0)


def _sheet(axis_thin, u_rng, v_rng, fixed, density=1600):
    """Flat splats on an axis-aligned rectangle: axis_thin is the normal axis (0 x, 1 y, 2 z) at `fixed`."""
    area = (u_rng[1] - u_rng[0]) * (v_rng[1] - v_rng[0])
    n = int(area * density)
    u, v = RNG.uniform(*u_rng, n), RNG.uniform(*v_rng, n)
    p = np.zeros((n, 3))
    others = [a for a in range(3) if a != axis_thin]
    p[:, axis_thin] = fixed
    p[:, others[0]], p[:, others[1]] = u, v
    s = np.full((n, 3), np.log(0.02))
    s[:, axis_thin] = np.log(0.002)
    return p, s


def write_room(path, holes=True):
    parts = []
    # box room x -3..3, z -2..2, y 0..3 ; walls along y
    parts.append(_sheet(1, (-3, 3), (-2, 2), 0.0))      # floor (u=x, v=z)
    parts.append(_sheet(1, (-3, 3), (-2, 2), 3.0))      # ceiling
    parts.append(_sheet(0, (0, 3), (-2, 2), 3.0))       # wall x=+3 (u=y, v=z)
    parts.append(_sheet(0, (0, 3), (-2, 2), -3.0))      # wall x=-3
    parts.append(_sheet(2, (-3, 3), (0, 3), 2.0))       # wall z=+2 (u=x, v=y)
    parts.append(_sheet(2, (-3, 3), (0, 3), -2.0))      # wall z=-2
    parts.append(_sheet(0, (0, 3), (-2, 2), -4.5))      # corridor wall seen through the door
    parts.append(_sheet(2, (-2, 0), (0.8, 2.6), -3.2))  # a building across the street, seen through the window
    parts.append(_sheet(2, (0.5, 1.5), (0, 2.0), 1.6))  # cupboard front, in front of wall z=+2
    p = np.concatenate([a for a, _ in parts])
    s = np.concatenate([b for _, b in parts])
    keep = np.ones(len(p), bool)
    if holes:
        x, y, z = p.T
        keep &= ~((np.abs(x - 3) < 1e-6) & (np.abs(z) < 0.25) & (np.abs(y - 1.5) < 0.25))          # missed patch: FILL
        keep &= ~((np.abs(x + 3) < 1e-6) & (np.abs(z) < 0.45) & (y < 2.0))                         # door: keep open
        keep &= ~((np.abs(z - 2) < 1e-6) & (np.abs(x - 1) < 0.2) & (np.abs(y - 1.0) < 0.2))       # behind the cupboard: keep
        keep &= ~((np.abs(z + 2) < 1e-6) & (np.abs(x + 1) < 0.5) & (np.abs(y - 1.6) < 0.4))       # window: keep open
        keep &= ~((np.abs(y - 3) < 1e-6) & (np.abs(x) < 0.25) & (np.abs(z) < 0.25))               # ceiling patch: FILL
    p, s = p[keep], s[keep]
    n = len(p)
    cols = {"x": p[:, 0], "y": p[:, 1], "z": p[:, 2], "f_dc_0": RNG.uniform(-1, 1, n), "f_dc_1": np.zeros(n), "f_dc_2": np.zeros(n),
            "opacity": np.full(n, 3.0), "scale_0": s[:, 0], "scale_1": s[:, 1], "scale_2": s[:, 2],
            "rot_0": np.ones(n), "rot_1": np.zeros(n), "rot_2": np.zeros(n), "rot_3": np.zeros(n)}
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(f"property float {k}\n" for k in cols) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode())
        np.stack([np.asarray(v, np.float32) for v in cols.values()], 1).tofile(f)
    return n


def cams():
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    return np.stack([1.8 * np.cos(t), np.full(60, 1.5), 1.0 * np.sin(t)], 1)


def count(cols, n0, box):
    x, y, z = cols["x"][n0:], cols["y"][n0:], cols["z"][n0:]
    (x0, x1), (y0, y1), (z0, z1) = box
    return int(((x > x0) & (x < x1) & (y > y0) & (y < y1) & (z > z0) & (z < z1)).sum())


def test_missed_wall_and_ceiling_are_filled_openings_are_not(tmp_path):
    n0 = write_room(tmp_path / "in.ply")
    rep = wallfill.fill_surfaces(tmp_path / "in.ply", tmp_path / "out.ply", cams())
    lvl = rep["levels"][0]
    assert abs(lvl["ceilingY"] - 3.0) < 0.03, lvl
    assert rep["added"] > 0 and rep["addedFrom"] == n0
    _, cols = clean.read_ply(tmp_path / "out.ply")
    assert count(cols, n0, ((2.9, 3.1), (1.3, 1.7), (-0.2, 0.2))) > 50, "the missed wall patch was not filled"
    assert count(cols, n0, ((-0.2, 0.2), (2.9, 3.1), (-0.2, 0.2))) > 50, "the ceiling patch was not filled"
    assert count(cols, n0, ((-3.1, -2.9), (0.0, 1.9), (-0.4, 0.4))) == 0, "the door was sealed"
    assert count(cols, n0, ((-1.4, -0.6), (1.3, 1.9), (-2.1, -1.9))) == 0, "the window was sealed"
    assert count(cols, n0, ((0.85, 1.15), (0.85, 1.15), (1.9, 2.1))) == 0, "wall hidden by the cupboard was filled"
    kept = {k for w in lvl["walls"] for k in w.get("kept", {})}
    assert {"surface seen behind it (door or window)", "hidden behind something"} <= kept or "door-shaped" in kept, lvl["walls"]


def test_a_whole_room_is_left_alone(tmp_path):
    write_room(tmp_path / "in.ply", holes=False)
    rep = wallfill.fill_surfaces(tmp_path / "in.ply", tmp_path / "out.ply", cams())
    assert rep["added"] == 0, rep


def test_selective_adam_without_fused_is_wrapped():
    import types
    from plypipe import train_launcher

    class SA:
        def __init__(self, params, eps, betas):
            self.ok = (params, eps, betas)
    st = types.SimpleNamespace(SelectiveAdam=SA)
    assert train_launcher.fix_selective_adam(st)
    assert st.SelectiveAdam([1], eps=1e-15, betas=(0.9, 0.999), fused=True).ok == ([1], 1e-15, (0.9, 0.999))
    assert not train_launcher.fix_selective_adam(st)  # the wrapper takes fused: left alone


def test_a_room_filmed_without_its_ceiling_still_gets_walls_filled_and_a_plain_ceiling(tmp_path):
    from plypipe import clean as cl
    n0 = write_room(tmp_path / "in.ply")
    _, cols = cl.read_ply(tmp_path / "in.ply")
    keep = ~(np.abs(cols["y"] - 3.0) < 1e-6)                    # no ceiling filmed at all
    sub = {k: v[keep] for k, v in cols.items()}
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(sub["x"]) + "".join(f"property float {k}\n" for k in sub) + "end_header\n"
    with open(tmp_path / "noceil.ply", "wb") as f:
        f.write(head.encode()); np.stack([np.asarray(v, np.float32) for v in sub.values()], 1).tofile(f)
    rep = wallfill.fill_surfaces(tmp_path / "noceil.ply", tmp_path / "out.ply", cams(), synth=True, synth_guess=True)
    lvl = rep["levels"][0]
    assert lvl["ceilingY"] is None and 2.8 < lvl["wallTopY"] <= 3.05, lvl
    assert any(w.get("added") for w in lvl["walls"]), "walls were not filled when the ceiling was missing"
    assert lvl["synthCeiling"]["synthM2"] > 15, lvl["synthCeiling"]


def test_carving_the_camera_path_spares_a_near_wall(tmp_path):
    from plypipe import clean as cl
    write_room(tmp_path / "in.ply", holes=False)
    _, cols = cl.read_ply(tmp_path / "in.ply")
    n0 = len(cols["x"])
    path = np.stack([np.linspace(-2, 2, 40), np.full(40, 1.5), np.full(40, 1.7)], 1)   # 30 cm from the wall at z = 2
    fog = np.stack([np.linspace(-2, 2, 300), np.full(300, 1.5), np.full(300, 1.6)], 1)  # floaters right on the path
    surf = np.stack([np.linspace(-3, 3, 200), np.full(200, 1.5), np.full(200, 2.0)], 1)  # the solve's points on the wall
    extra = {k: np.repeat(v[:1], 300) for k, v in cols.items()}
    extra["x"], extra["y"], extra["z"] = fog[:, 0], fog[:, 1], fog[:, 2]
    allc = {k: np.concatenate([cols[k], extra[k]]) for k in cols}
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(allc["x"]) + "".join(f"property float {k}\n" for k in allc) + "end_header\n"
    with open(tmp_path / "fog.ply", "wb") as f:
        f.write(head.encode()); np.stack([np.asarray(v, np.float32) for v in allc.values()], 1).tofile(f)
    rep = cl.carve_camera_path(tmp_path / "fog.ply", tmp_path / "out.ply", path, radius=0.5, surface=surf)
    _, out = cl.read_ply(tmp_path / "out.ply")
    on_wall = (np.abs(out["z"] - 2.0) < 1e-4) & (np.abs(out["x"]) < 2) & (np.abs(out["y"] - 1.5) < 0.3)
    assert rep["removed"] >= 300 and on_wall.sum() > 0.95 * ((np.abs(cols["z"] - 2.0) < 1e-4) & (np.abs(cols["x"]) < 2) & (np.abs(cols["y"] - 1.5) < 0.3)).sum()


def test_free_space_carving_clears_haze_in_front_of_a_wall_and_keeps_the_wall(tmp_path):
    import types
    from plypipe import clean as cl
    write_room(tmp_path / "in.ply", holes=False)
    _, cols = cl.read_ply(tmp_path / "in.ply")
    # haze: 400 splats 0.4-1.2 m in front of wall z = +2, where the cameras look
    hz = np.stack([RNG.uniform(-1.5, 0.2, 400), RNG.uniform(0.8, 2.2, 400), RNG.uniform(0.8, 1.5, 400)], 1)   # clear of the cupboard
    extra = {k: np.repeat(v[:1], 400) for k, v in cols.items()}
    extra["x"], extra["y"], extra["z"] = hz[:, 0], hz[:, 1], hz[:, 2]
    allc = {k: np.concatenate([cols[k], extra[k]]) for k in cols}
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(allc["x"]) + "".join(f"property float {k}\n" for k in allc) + "end_header\n"
    with open(tmp_path / "haze.ply", "wb") as f:
        f.write(head.encode()); np.stack([np.asarray(v, np.float32) for v in allc.values()], 1).tofile(f)
    # a solve: 5 cameras at z = -1 (identity rotation, looking +z), sparse points on the wall z = 2, each seen by all
    images, tails = [], []
    for i, x in enumerate(np.linspace(-1.5, 1.5, 5)):
        images.append(types.SimpleNamespace(image_id=i + 1, qvec=np.array([1.0, 0, 0, 0]), tvec=-np.array([x, 1.5, -1.0])))
    wall = np.stack([RNG.uniform(-2.5, 2.5, 4000), RNG.uniform(0.3, 2.7, 4000), np.full(4000, 2.0)], 1)
    tails = ["128 128 128 0.5 " + " ".join(f"{i + 1} 0" for i in range(5)) for _ in wall]
    model = types.SimpleNamespace(images=images, xyz=wall, point_tails=tails)
    rep = cl.carve_free_space(tmp_path / "haze.ply", tmp_path / "out.ply", model)
    _, out = cl.read_ply(tmp_path / "out.ply")
    haze_left = ((out["z"] > 0.7) & (out["z"] < 1.55) & (out["x"] > -1.6) & (out["x"] < 0.3) & (out["y"] > 0.7) & (out["y"] < 2.3)).sum()
    wall_before = ((np.abs(cols["z"] - 2) < 1e-4) & (np.abs(cols["x"]) < 2)).sum()
    wall_after = ((np.abs(out["z"] - 2) < 1e-4) & (np.abs(out["x"]) < 2)).sum()
    assert haze_left < 60, (haze_left, rep)
    assert wall_after > 0.99 * wall_before, (wall_after, wall_before)


def test_a_half_filmed_ceiling_is_completed_at_its_own_height(tmp_path):
    from plypipe import clean as cl
    write_room(tmp_path / "in.ply", holes=False)
    _, cols = cl.read_ply(tmp_path / "in.ply")
    keep = ~((np.abs(cols["y"] - 3.0) < 1e-6) & (cols["x"] > 0))          # half the ceiling never filmed
    sub = {k: v[keep] for k, v in cols.items()}
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(sub["x"]) + "".join(f"property float {k}\n" for k in sub) + "end_header\n"
    with open(tmp_path / "half.ply", "wb") as f:
        f.write(head.encode()); np.stack([np.asarray(v, np.float32) for v in sub.values()], 1).tofile(f)
    rep = wallfill.fill_surfaces(tmp_path / "half.ply", tmp_path / "out.ply", cams(), synth=True)
    lvl = rep["levels"][0]
    assert abs(lvl["ceilingY"] - 3.0) < 0.03
    assert 1.5 < lvl["synthCeiling"]["synthM2"] < 9, lvl["synthCeiling"]     # 0.75 m out from the seen half and the wall tops
    _, out = cl.read_ply(tmp_path / "out.ply")
    new_y = out["y"][rep["addedFrom"]:]
    assert np.all(np.abs(new_y[new_y > 2] - 3.0) < 0.03)
