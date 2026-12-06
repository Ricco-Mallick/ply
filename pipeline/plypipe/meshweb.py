# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Decimate OpenMVS geometry and re-bake its colour onto a new web atlas."""

from __future__ import annotations

from functools import partial
from io import BytesIO
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import cv2
import fast_simplification
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh


_BATCH = 131_072
_WORKERS = min(8, os.cpu_count() or 1)
_NORMAL_DOT = 0.3
_LAYOUT_TIMEOUT = 165
_NO_FACE = np.iinfo(np.uint64).max


def _load_meshes(file, **kwargs) -> list:
    scene = trimesh.load_scene(file, process=False, **kwargs)
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError("Expected textured triangle geometry.")
        uv = getattr(mesh.visual, "uv", None)
        image = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
        if uv is None or uv.shape != (len(mesh.vertices), 2) or image is None:
            raise ValueError("Every mesh primitive needs UVs and a base colour atlas.")
        if not np.isfinite(mesh.vertices).all() or not np.isfinite(uv).all():
            raise ValueError("Expected finite vertices and UVs.")
        if not np.array_equal(transform, np.eye(4)):
            mesh = mesh.copy()
            mesh.apply_transform(transform)
        meshes.append(mesh)
    if not meshes:
        raise ValueError("Expected textured triangle geometry.")
    return meshes


def _closest_surface(triangles, points):
    """Return closest triangle indices and barycentric weights without an R-tree."""
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    # Separate large triangles so their bounding spheres don't widen every query.
    _, bins = np.unique(np.frexp(radii)[1], return_inverse=True)
    groups = np.split(np.argsort(bins, kind="stable"), np.cumsum(np.bincount(bins))[:-1])
    indexes = [(ids, cKDTree(centers[ids]), radii[ids].max()) for ids in groups]
    face_ids = np.empty(len(points), dtype=np.int64)
    weights = np.empty((len(points), 3))
    tolerance = np.finfo(float).eps * max(1, np.abs(triangles).max()) * 16

    for start in range(0, len(points), 256):
        batch = points[start:start + 256]
        best_sq = np.full(len(batch), np.inf)
        best_face = np.empty(len(batch), dtype=np.int64)

        def consider(rows, ids):
            local = triangles[ids]
            nearest = np.einsum("ni,nij->nj", _closest_weights(local, batch[rows]), local)
            sq = np.sum((nearest - batch[rows]) ** 2, axis=1)
            np.minimum.at(best_sq, rows, sq)
            wins = sq == best_sq[rows]
            best_face[rows[wins]] = ids[wins]

        # Seed upper bounds with actual triangle distances, then test every
        # sphere that can contain a closer point.
        rows = np.arange(len(batch))
        for ids, tree, _ in indexes:
            consider(rows, ids[tree.query(batch)[1]])
        for ids, tree, radius in indexes:
            bound = np.sqrt(best_sq)
            nearby = tree.query_ball_point(batch, bound + radius + tolerance)
            counts = np.fromiter(map(len, nearby), dtype=int, count=len(batch))
            if not counts.any():
                continue
            rows = np.repeat(np.arange(len(batch)), counts)
            candidates = ids[np.concatenate(nearby[counts > 0])]
            distance = np.linalg.norm(centers[candidates] - batch[rows], axis=1)
            possible = distance <= bound[rows] + radii[candidates] + tolerance
            if possible.any():
                consider(rows[possible], candidates[possible])

        stop = start + len(batch)
        face_ids[start:stop] = best_face
        weights[start:stop] = _closest_weights(triangles[best_face], batch)
    return face_ids, weights


def _rgb_atlas(image):
    return np.asarray(image if image.mode == "RGB" else image.convert("RGB"))


def _sample_atlas(image, uv):
    return _sample_rgb(_rgb_atlas(image), uv)


def _sample_rgb(rgb, uv):
    h, w = rgb.shape[:2]
    scale = np.array([w, -h], dtype=uv.dtype)
    xy = (uv * scale) % np.abs(scale) - 0.5
    x, y = np.floor(xy).astype(int).T
    u, v = (xy - np.floor(xy)).T[:, :, None]
    top = (1 - u) * rgb[y % h, x % w] + u * rgb[y % h, (x + 1) % w]
    bot = (1 - u) * rgb[(y + 1) % h, x % w] + u * rgb[(y + 1) % h, (x + 1) % w]
    return (1 - v) * top + v * bot


def _texture_error(source, web):
    """Mean absolute RGB error at 50,000 deterministic source surface samples."""
    rng = np.random.default_rng(0)
    areas = []
    for mesh in source:
        area = np.empty(len(mesh.faces))
        for batch in _batches(len(mesh.faces)):
            area[batch] = np.linalg.norm(_cross(mesh.vertices[mesh.faces[batch]]), axis=1) / 2
        areas.append(area)
    totals = np.array([area.sum() for area in areas])
    counts = rng.multinomial(50_000, totals / totals.sum())
    points, colours = [], []
    for mesh, area, count in zip(source, areas, counts):
        if not count:
            continue
        ids = rng.choice(len(area), size=count, p=area / area.sum())
        root, along = rng.random((2, count))
        root = np.sqrt(root)
        weights = np.column_stack((1 - root, root * (1 - along), root * along))
        corners = mesh.faces[ids]
        points.append(np.einsum("ni,nij->nj", weights, mesh.vertices[corners]))
        uv = np.einsum("ni,nij->nj", weights, mesh.visual.uv[corners])
        colours.append(_sample_atlas(mesh.visual.material.baseColorTexture, uv))

    face, weights = _closest_surface(np.concatenate([mesh.triangles for mesh in web]), np.concatenate(points))
    expected = np.concatenate(colours)
    error = 0.0
    offset = 0
    for mesh in web:
        local = face - offset
        mask = (local >= 0) & (local < len(mesh.faces))
        if mask.any():
            uv = np.einsum("ni,nij->nj", weights[mask], mesh.visual.uv[mesh.faces[local[mask]]])
            rgb = _sample_atlas(mesh.visual.material.baseColorTexture, uv)
            error += np.abs(rgb - expected[mask]).sum()
        offset += len(mesh.faces)
    return float(error / expected.size)


def _batches(count):
    for start in range(0, count, _BATCH):
        yield slice(start, min(start + _BATCH, count))


def _cross(triangles):
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def _decimate(meshes, target):
    vertices = np.concatenate([mesh.vertices for mesh in meshes]) if len(meshes) > 1 else meshes[0].vertices
    # Exact position weld, including coincident vertices from different source atlases.
    order = np.lexsort(vertices.T[::-1])
    sorted_vertices = vertices[order]
    unique = np.r_[True, np.any(sorted_vertices[1:] != sorted_vertices[:-1], axis=1)]
    remap = np.empty(len(vertices), dtype=np.int32)
    remap[order] = np.cumsum(unique, dtype=np.int32) - 1
    points = sorted_vertices[unique]
    del sorted_vertices, order
    offsets = np.cumsum([0, *(len(mesh.vertices) for mesh in meshes)])
    faces = np.concatenate([remap[start:stop][mesh.faces]
                            for mesh, start, stop in zip(meshes, offsets, offsets[1:])])
    keep = np.empty(len(faces), dtype=bool)
    for batch in _batches(len(faces)):
        keep[batch] = np.any(_cross(points[faces[batch]]) != 0, axis=1)
    faces = faces[keep]
    if not len(faces):
        raise ValueError("The input mesh has no nondegenerate triangles.")
    if len(faces) > target:
        for count in sorted({target, min(len(faces), max(target, 4))}):
            reduced_points, reduced_faces = fast_simplification.simplify(points, faces, target_count=count)
            if len(reduced_faces):
                points, faces = reduced_points, reduced_faces
                break
    # GLB stores positions as float32. Rasterize the geometry the viewer gets,
    # excluding faces that collapse when those positions are quantized.
    points = points.astype(np.float32).astype(np.float64)
    keep = np.empty(len(faces), dtype=bool)
    for batch in _batches(len(faces)):
        keep[batch] = np.any(_cross(points[faces[batch]]) != 0, axis=1)
    faces = faces[keep]
    if not len(faces):
        raise ValueError("The web mesh has no nondegenerate triangles after position quantization.")
    used, indices = np.unique(faces, return_inverse=True)
    return points[used], indices.reshape(-1, 3)


def _unwrap_xatlas(folder, size):
    """Run in a subprocess so a long native unwrap can be stopped."""
    import xatlas

    folder = Path(folder)
    points = np.load(folder / "points.npy")
    faces = np.load(folder / "faces.npy")
    atlas = xatlas.Atlas()
    atlas.add_mesh(points, faces)
    pack = xatlas.PackOptions()
    pack.resolution = max(1, size - 4)
    pack.padding = 3
    pack.max_chart_size = max(1, size - 6)
    atlas.generate(pack_options=pack)
    mapping, indices, uv = atlas[0]
    extent = np.array([atlas.width, atlas.height])
    if atlas.atlas_count != 1 or np.any(extent == 0) or extent.max() > 2 * size + 8:
        raise ValueError("xatlas could not fit a single atlas at the requested resolution.")
    # xatlas can return a rectangular or oversized atlas with automatic texel
    # density. Fit it uniformly in the square texture and reserve an outer gutter.
    span = max(0.5, size - 4) if size > 4 else 0.75 * size
    uv = 0.5 + (uv - 0.5) * (extent / extent.max()) * (span / size)
    np.savez(folder / "layout.npz", mapping=mapping, faces=indices, uv=uv)


def _grid_layout(faces, size):
    """Pair adjacent faces on square diagonals, then pack the leftover faces."""
    adjacent, edges = trimesh.graph.face_adjacency(faces=faces, return_edges=True)
    paired = np.zeros(len(faces), dtype=bool)
    pairs, diagonals = [], []
    for (a, b), edge in zip(adjacent, edges):
        if not paired[a] and not paired[b]:
            paired[a] = paired[b] = True
            pairs.append((a, b))
            diagonals.append(edge)
    shared = np.array(pairs, dtype=int).reshape(-1, 2)
    singles = np.flatnonzero(~paired)
    order = np.r_[shared.ravel(), singles]
    cells = np.arange(len(faces)) // 2
    side = int(np.ceil(np.sqrt(cells[-1] + 1)))
    width = size / side
    gutter = min(2, width / 5)
    low, high = gutter, width - gutter
    a, b, c, d = (low, low), (high, low), (high, high), (low, high)
    corners = np.empty((len(faces), 3, 2))
    indices = np.arange(faces.size).reshape(-1, 3)
    if len(shared):
        # Match both endpoints of the diagonal across the original edge.
        edge_ends = np.repeat(np.asarray(diagonals), 2, axis=0)
        shared_faces = faces[shared.ravel()]
        other_corner = np.tile([b, d], (len(shared), 1))[:, None]
        corners[:shared.size] = np.where((shared_faces == edge_ends[:, :1])[..., None], a,
                                         np.where((shared_faces == edge_ends[:, 1:])[..., None], c, other_corner))
        # Reuse both atlas vertices on the shared diagonal.
        paired_indices = indices[:shared.size].reshape(-1, 2, 3)
        rows = np.arange(len(shared))
        for edge in range(2):
            ends = (shared_faces == edge_ends[:, edge:edge + 1]).argmax(axis=1)
            paired_indices[rows, 1, ends[1::2]] = paired_indices[rows, 0, ends[::2]]
    # Leave a gap along the diagonal where the faces do not share an edge.
    gap = min(1.5, (high - low) / 4)
    corners[shared.size::2] = [(low + gap, low), b, (high, high - gap)]
    corners[shared.size + 1::2] = [(high - gap, high), d, (low, low + gap)]
    cell_origins = np.column_stack((cells % side, cells // side)) * width
    uv = (corners + cell_origins[:, None]) / size
    used, packed = np.unique(indices, return_inverse=True)
    return faces[order].ravel()[used], packed.reshape(-1, 3), uv.reshape(-1, 2)[used]


def _layout(points, faces, size, folder):
    np.save(folder / "points.npy", (points - points[0]).astype(np.float32))
    np.save(folder / "faces.npy", faces.astype(np.uint32))
    command = ("import sys; from plypipe.meshweb import _unwrap_xatlas; "
               "_unwrap_xatlas(sys.argv[1], int(sys.argv[2]))")
    try:
        subprocess.run([sys.executable, "-c", command, str(folder.resolve()), str(size)],
                       cwd=Path(__file__).resolve().parents[1], check=True, timeout=_LAYOUT_TIMEOUT,
                       capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        reason = f"xatlas exceeded {_LAYOUT_TIMEOUT} seconds"
    except subprocess.CalledProcessError as exc:
        reason = exc.stderr.strip().splitlines()[-1] if exc.stderr.strip() else f"xatlas exited with {exc.returncode}"
    else:
        with np.load(folder / "layout.npz") as result:
            mapping, indices, uv = result["mapping"], result["faces"], result["uv"]
        packed = uv[indices]
        edge1, edge2 = packed[:, 1] - packed[:, 0], packed[:, 2] - packed[:, 0]
        area = edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]
        if np.isfinite(uv).all() and np.all(area != 0):
            return points[mapping], indices, uv, "xatlas"
        reason = "xatlas produced degenerate UV triangles"

    warnings.warn(f"{reason}. Using the triangle-pair grid layout.", RuntimeWarning, stacklevel=2)
    mapping, indices, uv = _grid_layout(faces, size)
    return points[mapping], indices, uv, "triangle-pair-grid"


def _closest_weights(triangles, points):
    """Barycentric weights of the orthogonal projection onto each triangle."""
    ab = triangles[:, 1] - triangles[:, 0]
    ac = triangles[:, 2] - triangles[:, 0]
    offset = points - triangles[:, 0]
    normal = np.cross(ab, ac)
    norm_sq = np.einsum("ij,ij->i", normal, normal)
    b = np.einsum("ij,ij->i", np.cross(offset, ac), normal) / norm_sq
    c = np.einsum("ij,ij->i", np.cross(ab, offset), normal) / norm_sq
    weights = np.column_stack((1 - b - c, b, c))

    # For points outside, the closest point is on one of the three segments.
    outside = np.flatnonzero(np.any(weights < 0, axis=1))
    if len(outside):
        boundary = triangles[outside]
        edge = np.roll(boundary, -1, axis=1) - boundary
        delta = points[outside, None] - boundary
        along = (np.einsum("ijk,ijk->ij", delta, edge) / np.einsum("ijk,ijk->ij", edge, edge)).clip(0, 1)
        residual = delta - along[..., None] * edge
        side = np.einsum("ijk,ijk->ij", residual, residual).argmin(axis=1)
        fraction = along[np.arange(len(side)), side]
        weights[outside] = 0
        weights[outside, side] = 1 - fraction
        weights[outside, (side + 1) % 3] = fraction
    return weights


class _SourceSurface:
    def __init__(self, meshes, origin):
        self.meshes = meshes
        self.offsets = np.cumsum([0, *(len(mesh.faces) for mesh in meshes)])
        count = self.offsets[-1]
        self.triangles = np.empty((count, 3, 3), dtype=np.float32)
        self.normals = np.zeros((count, 3), dtype=np.float32)
        areas = np.empty(count, dtype=np.float64)
        for mesh, offset in zip(meshes, self.offsets):
            for batch in _batches(len(mesh.faces)):
                target = slice(offset + batch.start, offset + batch.stop)
                triangles = self.triangles[target]
                triangles[:] = mesh.vertices[mesh.faces[batch]] - origin
                normal = _cross(triangles)
                lengths = np.linalg.norm(normal, axis=1)
                areas[target] = lengths
                np.divide(normal, lengths[:, None], out=self.normals[target], where=lengths[:, None] > 0)
        cumulative = np.cumsum(areas)
        if cumulative[-1] <= 0:
            raise ValueError("The input mesh has no surface area.")
        count = min(12_000_000, max(32_768, 4 * count))
        samples = np.empty((count, 3), dtype=np.float64)
        self.sample_faces = np.empty(count, dtype=np.int32)
        rng = np.random.default_rng(0)
        for batch in _batches(count):
            # Stratify by cumulative area, so even modest faces get samples.
            positions = (np.arange(batch.start, batch.stop) + rng.random(batch.stop - batch.start))
            ids = np.searchsorted(cumulative, positions * (cumulative[-1] / count), side="right")
            self.sample_faces[batch] = ids
            root, along = rng.random((2, len(ids)), dtype=np.float32)
            root = np.sqrt(root)
            weights = np.column_stack((1 - root, root * (1 - along), root * along))
            samples[batch] = np.einsum("ni,nij->nj", weights, self.triangles[ids])
        self.tree = cKDTree(samples, leafsize=24)
        self.directions = None
        self.images = [_rgb_atlas(mesh.visual.material.baseColorTexture) for mesh in meshes]
        factors = [mesh.visual.material.baseColorFactor for mesh in meshes]
        self.factors = None if all(np.array_equal(factors[0], factor) for factor in factors) else factors

    def _aligned(self, ids, normals):
        return np.einsum("...i,...i->...", self.normals[ids], normals) > _NORMAL_DOT

    def _directional_indexes(self):
        # Assign samples to six cones around the signed coordinate axes.
        cones = np.empty(len(self.sample_faces), dtype=np.uint8)
        for batch in _batches(len(cones)):
            normals = self.normals[self.sample_faces[batch]]
            axes = np.abs(normals).argmax(axis=1)
            cones[batch] = axes * 2 + (normals[np.arange(len(axes)), axes] < 0)
        indexes = []
        for cone in range(6):
            ids = np.flatnonzero(cones == cone).astype(np.int32)
            if len(ids):
                indexes.append((cone, ids, cKDTree(self.tree.data[ids], leafsize=24)))
        return indexes

    def _source_ids(self, points, normals):
        nearest = self.sample_faces[self.tree.query(points, workers=_WORKERS)[1]]
        rows = np.flatnonzero(~self._aligned(nearest, normals))
        if not len(rows):
            return nearest
        k = min(12, self.tree.n)
        candidates = self.sample_faces[self.tree.query(points[rows], k=k, workers=_WORKERS)[1]]
        agrees = self._aligned(candidates, normals[rows, None])
        match = agrees.any(axis=1)
        nearest[rows[match]] = candidates[match, agrees[match].argmax(axis=1)]
        rows = rows[~match]
        if not len(rows):
            return nearest

        # A dense opposite sheet can consume all the nearest slots. Search
        # oriented subsets so that the matching sheet can still be found.
        if self.directions is None:
            self.directions = self._directional_indexes()
        best = np.full(len(rows), np.inf)
        query_normals = normals[rows]
        for cone, samples, tree in self.directions:
            axial = query_normals[:, cone // 2] * (1 if cone % 2 == 0 else -1)
            # The cone has half-angle acos(1/sqrt(3)). Skip it if no member
            # could meet the dot threshold.
            possible = (axial >= 1 / np.sqrt(3)) | (
                axial / np.sqrt(3) + np.sqrt(np.maximum(0, (1 - axial**2) * (2 / 3))) > _NORMAL_DOT)
            local = np.flatnonzero(possible)
            if not len(local):
                continue
            distances, ids = tree.query(points[rows[local]], k=list(range(1, min(12, tree.n) + 1)), workers=_WORKERS)
            candidates = self.sample_faces[samples[ids]]
            agrees = self._aligned(candidates, query_normals[local, None])
            best_column = agrees.argmax(axis=1)
            distance = distances[np.arange(len(local)), best_column]
            update = agrees.any(axis=1) & (distance < best[local])
            best[local[update]] = distance[update]
            nearest[rows[local[update]]] = candidates[update, best_column[update]]
        return nearest

    def colours(self, points, normals):
        ids = self._source_ids(points, normals)
        weights = _closest_weights(self.triangles[ids], points)
        rgb = np.empty((len(ids), 3), dtype=np.uint8)
        for index, mesh in enumerate(self.meshes):
            start, stop = self.offsets[index:index + 2]
            mask = (ids >= start) & (ids < stop)
            if mask.any():
                corners = mesh.faces[ids[mask] - start]
                uv = np.einsum("ni,nij->nj", weights[mask], mesh.visual.uv[corners].astype(np.float32))
                colours = _sample_rgb(self.images[index], uv)
                if self.factors is not None and self.factors[index] is not None:
                    colours *= self.factors[index][:3] / 255
                rgb[mask] = np.rint(colours).astype(np.uint8)
        return rgb


def _expand(counts):
    """Yield bounded batches of indices and offsets into consecutive ranges."""
    stops = np.cumsum(counts, dtype=np.int64)
    starts = np.r_[0, stops[:-1]]
    for batch in _batches(stops[-1]):
        i = np.arange(batch.start, batch.stop)
        owners = np.searchsorted(stops, i, side="right")
        yield owners, i - starts[owners]


def _scan_edge(a, b, y):
    height = b[:, 1] - a[:, 1]
    t = np.divide(y - a[:, 1], height, out=np.zeros(len(y)), where=height != 0)
    return a[:, 0] + t * (b[:, 0] - a[:, 0])


def _scan_span(bottom, middle, top, y):
    line = y.clip(bottom[:, 1], top[:, 1])
    long = _scan_edge(bottom, top, line)
    short = np.where((line < middle[:, 1]) | (middle[:, 1] == top[:, 1]),
                     _scan_edge(bottom, middle, line), _scan_edge(middle, top, line))
    return np.minimum(long, short), np.maximum(long, short)


def _pixel_weights(origin, inverse, x, y):
    offset = np.column_stack((x, y)) - origin
    b, c = np.einsum("nij,nj->ni", inverse, offset).T
    return np.column_stack((1 - b - c, b, c))


def _rasterize(triangles, inverse, size):
    """Rasterize texel centres and a one-pixel fringe for chart edges."""
    owner = np.full(size * size, _NO_FACE, dtype=np.uint64)
    by_height = np.take_along_axis(triangles, np.argsort(triangles[:, :, 1], axis=1)[..., None], axis=1)
    bottom, middle, top = by_height.transpose(1, 0, 2)
    first = np.floor(bottom[:, 1]).astype(int).clip(0, size - 1)
    last = np.ceil(top[:, 1]).astype(int).clip(0, size - 1)
    # A negative barycentric weight times the opposite altitude is the
    # signed distance outside the face. Interior texels always win.
    gradients = np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)
    altitudes = 1 / np.linalg.norm(gradients, axis=2)
    for face, dy in _expand(last - first + 1):
        y = first[face] + dy
        low, mid, high = bottom[face], middle[face], top[face]
        # A texel can contribute bilinearly anywhere within one row
        # above or below its centre, including at a subpixel triangle tip.
        left1, right1 = _scan_span(low, mid, high, y - 1)
        left2, right2 = _scan_span(low, mid, high, y + 1)
        left, right = np.minimum(left1, left2), np.maximum(right1, right2)
        includes_tip = np.abs(y - mid[:, 1]) <= 1
        left = np.where(includes_tip, np.minimum(left, mid[:, 0]), left)
        right = np.where(includes_tip, np.maximum(right, mid[:, 0]), right)
        left = np.floor(left).astype(int).clip(0, size - 1)
        right = np.ceil(right).astype(int).clip(0, size - 1)
        for row, dx in _expand(right - left + 1):
            ids = face[row]
            x = left[row] + dx
            weights = _pixel_weights(triangles[ids, 0], inverse[ids], x, y[row])
            distance = np.maximum((-weights * altitudes[ids]).max(axis=1), 0).astype(np.float32)
            priority = (distance.view(np.uint32).astype(np.uint64) << 32) | ids.astype(np.uint64)
            np.minimum.at(owner, size * y[row] + x, priority)
    return owner


def _dilate(rgb, seeds, missing, size):
    distances, labels = cv2.distanceTransformWithLabels(
        missing.reshape(size, size).view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    labels, distances = labels.ravel(), distances.ravel()
    palette = np.empty((len(seeds) + 1, 3), dtype=np.uint8)
    for batch in _batches(len(seeds)):
        pixels = seeds[batch]
        palette[labels[pixels]] = rgb[pixels]
    for batch in _batches(len(rgb)):
        mask = missing[batch] & (distances[batch] <= 4)
        rgb[batch][mask] = palette[labels[batch][mask]]


def _bake(source, points, faces, uv, size):
    # Integer coordinates are pixel centres, with PIL's top-down image axis.
    texcoords = uv[faces] * [size, -size] + [-0.5, size - 0.5]
    inverse = np.linalg.inv((texcoords[:, 1:] - texcoords[:, :1]).transpose(0, 2, 1))
    owner = _rasterize(texcoords, inverse, size)
    missing = owner == _NO_FACE
    seeds = np.flatnonzero(~missing)
    origin = points[0]
    triangles = (points[faces] - origin).astype(np.float32)
    normals = _cross(triangles)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    rgb = np.empty((size * size, 3), dtype=np.uint8)
    surface = _SourceSurface(source, origin)
    for batch in _batches(len(seeds)):
        pixels = seeds[batch]
        ids = owner[pixels].astype(np.uint32)
        y, x = np.divmod(pixels, size)
        weights = _pixel_weights(texcoords[ids, 0], inverse[ids], x, y).astype(np.float32)
        weights = weights.clip(0, 1)
        weights /= weights.sum(axis=1, keepdims=True)
        position = np.einsum("ni,nij->nj", weights, triangles[ids])
        rgb[pixels] = surface.colours(position, normals[ids])
    del surface, owner
    background = rgb[seeds[::128]].mean(axis=0)
    for batch in _batches(len(rgb)):
        rgb[batch][missing[batch]] = background
    if len(seeds) < len(rgb):
        _dilate(rgb, seeds, missing, size)
    return Image.fromarray(rgb.reshape(size, size, 3))


def make_web(glb_in: Path, glb_out: Path, target_faces=300_000, atlas=4096, jpeg_quality=85) -> dict:
    """Write the re-baked web GLB and report size and mean absolute RGB error (0–255)."""
    if target_faces < 1 or atlas < 1 or not 1 <= jpeg_quality <= 100:
        raise ValueError("Expected a positive face target and atlas size, with JPEG quality from 1 to 100.")
    seconds = {}
    start = perf_counter()
    source = _load_meshes(glb_in)
    faces_in = sum(len(mesh.faces) for mesh in source)
    points, faces = _decimate(source, target_faces)
    seconds["decimate"] = perf_counter() - start

    with TemporaryDirectory(dir=glb_out.parent, prefix=".ply-meshweb-") as scratch:
        folder = Path(scratch)
        start = perf_counter()
        points, faces, uv, layout = _layout(points, faces, atlas, folder)
        seconds["layout"] = perf_counter() - start

        start = perf_counter()
        image = _bake(source, points, faces, uv, atlas)
        seconds["bake"] = perf_counter() - start

        start = perf_counter()
        image.format = "JPEG"
        image.save = partial(image.save, quality=jpeg_quality, subsampling=0, optimize=True)
        materials = [mesh.visual.material for mesh in source]
        first = materials[0]
        factor = first.baseColorFactor if all(np.array_equal(first.baseColorFactor, m.baseColorFactor)
                                               for m in materials) else None
        visual = trimesh.visual.TextureVisuals(
            uv=uv, material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=image, baseColorFactor=factor, metallicFactor=first.metallicFactor,
                roughnessFactor=first.roughnessFactor, doubleSided=any(m.doubleSided for m in materials),
            ),
        )
        web = trimesh.Trimesh(vertices=points, faces=faces, visual=visual, process=False)
        data = trimesh.exchange.gltf.export_glb(trimesh.Scene(web))
        decoded = _load_meshes(BytesIO(data), file_type="glb")
        error = _texture_error(source, decoded)
        staged = folder / glb_out.name
        staged.write_bytes(data)
        staged.replace(glb_out)
        seconds["write"] = perf_counter() - start

    return {"facesIn": faces_in, "facesOut": sum(len(mesh.faces) for mesh in decoded),
            "verticesOut": sum(len(mesh.vertices) for mesh in decoded), "atlasSize": atlas,
            "bytes": len(data), "textureMeanAbsoluteRgbError": error, "layout": layout, "seconds": seconds}
