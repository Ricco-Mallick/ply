# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Build a textured mesh candidate from an already aligned Ply job."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from plypipe.stages.mesh import MAX_FACES_PER_VERTEX, components


def prepare_inputs(job: Path, staging: Path) -> tuple[int, bool]:
    import pycolmap
    from PIL import Image

    model = job / "data/sparse/0"
    photos = job / "data/images"
    if not photos.is_dir():
        photos = job / "dense/images"
    if not model.is_dir() or not photos.is_dir():
        raise ValueError("The job needs its aligned data/sparse/0 model and undistorted photos in data/images or dense/images.")
    masks = job / "dense/masks"
    if (job / "masks").is_dir() and not masks.is_dir():
        raise ValueError("This job has raw people masks. Restore dense/masks in undistorted image coordinates.")
    rec = pycolmap.Reconstruction(model)
    if rec.num_reg_images() < 2 or not rec.num_points3D():
        raise ValueError("The aligned solve needs at least two registered photos and triangulated points.")

    (staging / "sparse").symlink_to(model.resolve(), target_is_directory=True)
    image_dir = staging / "images"
    image_dir.mkdir()
    for image in rec.images.values():
        name = Path(image.name)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"Expected a relative COLMAP photo name, got {name}.")
        camera = rec.cameras[image.camera_id]
        if camera.model_name not in {"PINHOLE", "SIMPLE_PINHOLE"}:
            raise ValueError(f"{name} uses {camera.model_name}. Restore the undistorted PINHOLE solve.")
        source = photos / name
        dest = image_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as photo:
            if photo.size != (camera.width, camera.height):
                raise ValueError(f"{name} does not match the aligned camera resolution.")
        dest.symlink_to(source.resolve())
        if masks.is_dir():
            mask = masks / (image.name + ".png")
            with Image.open(mask) as pixels:
                if pixels.size != (camera.width, camera.height) or pixels.mode != "L":
                    raise ValueError(f"{mask} must be an 8-bit undistorted keep mask at the photo resolution.")
            # OpenMVS replaces the image extension; Ply appends .png to the full photo name.
            dest.with_suffix(".mask.png").symlink_to(mask.resolve())
    return rec.num_reg_images(), masks.is_dir()


def inspect_surface(path: Path) -> dict:
    import trimesh

    surface = trimesh.load_mesh(path, process=False)
    vertices, faces = surface.vertices, surface.faces
    if len(faces) == 0 or not np.isfinite(vertices).all() or np.min(faces) < 0 or np.max(faces) >= len(vertices):
        raise ValueError("The mesh must contain finite vertices and indexed triangles.")
    used = np.unique(faces)
    labels = components(len(vertices), faces)[faces[:, 0]]
    _, counts = np.unique(labels, return_counts=True)
    return {"vertices": len(used), "triangles": len(faces), "components": len(counts),
            "largestComponentTriangleShare": float(counts.max() / len(faces)),
            "trianglesPerVertex": len(faces) / len(used)}


def pack_texture(obj: Path, glb: Path) -> int:
    import trimesh

    scene = trimesh.load_scene(obj, process=False)
    if not scene.geometry:
        raise ValueError("OpenMVS produced no textured geometry.")
    for mesh in scene.geometry.values():
        material = getattr(mesh.visual, "material", None)
        if getattr(material, "image", None) is None or getattr(mesh.visual, "uv", None) is None:
            raise ValueError("A mesh primitive is missing its texture atlas or UV coordinates.")
    # The OBJ reader resolves each atlas before glTF export embeds it in the GLB.
    scene.export(glb, file_type="glb")
    return len(scene.geometry)


def build(args) -> dict:
    job, out = args.job.resolve(), args.out.resolve()
    if out.exists():
        raise ValueError(f"Output exists: {out}. Choose a new directory for this attempt.")
    if args.max_threads < 0 or args.max_components < 1 or args.min_resolution < 1:
        raise ValueError("max-threads must be nonnegative; max-components and min-resolution must be positive.")
    web_faces = getattr(args, "web_faces", 300_000)
    web_atlas = getattr(args, "web_atlas", 4096)
    if web_faces < 0 or web_atlas < 1:
        raise ValueError("web-faces must be nonnegative and web-atlas must be positive.")
    surface = args.surface.resolve() if args.surface else None
    if surface and (not surface.is_file() or surface.suffix.lower() != ".ply"):
        raise ValueError("--surface needs a triangle PLY in the aligned job's metre coordinates.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".ply-openmvs-") as scratch_name:
        scratch = Path(scratch_name)
        colmap = scratch / "colmap"
        colmap.mkdir()
        views, masked = prepare_inputs(job, colmap)
        result = scratch / "result"
        result.mkdir()

        def run(tool: str, *options) -> None:
            executable = str((args.bin_dir / tool).resolve()) if args.bin_dir else shutil.which(tool)
            if not executable or not os.access(executable, os.X_OK):
                raise FileNotFoundError(f"Install OpenMVS or pass --bin-dir to locate {tool}.")
            print(f"OpenMVS: {tool}", flush=True)
            subprocess.run([executable, "--max-threads", str(args.max_threads), *map(str, options)],
                           cwd=scratch, check=True)

        mask_option = ["--ignore-mask-label", "0"] if masked else []
        res_option = ["--resolution-level", args.resolution_level, "--min-resolution", args.min_resolution]
        run("InterfaceCOLMAP", "-i", colmap, "--image-folder", colmap / "images", "-o", "solve.mvs")
        project = "solve.mvs"
        if surface is None:
            run("DensifyPointCloud", "-i", project, "-o", "dense.mvs", *res_option, *mask_option)
            project = "dense.mvs"
            run("ReconstructMesh", "-i", project, "-p", "dense.ply", "-o", "surface.mvs")
            surface = scratch / "surface.ply"
        if args.refine:
            run("RefineMesh", "-i", project, "-m", surface, "-o", "refined.mvs", *res_option)
            surface = scratch / "refined.ply"
        topology = inspect_surface(surface)
        reasons = []
        if topology["trianglesPerVertex"] > MAX_FACES_PER_VERTEX:
            reasons.append(f"More than {MAX_FACES_PER_VERTEX:g} triangles per used vertex.")
        if topology["components"] > args.max_components:
            reasons.append(f"More than {args.max_components} connected components.")
        report = {"registeredPhotos": views, "masked": masked, "resolutionLevel": args.resolution_level, "minResolution": args.min_resolution,
                  "source": "supplied-surface" if args.surface else "photographs", "refined": args.refine,
                  "seamLeveling": getattr(args, "seam_leveling", "global"),
                  "topology": topology, "maxComponents": args.max_components, "reasons": reasons,
                  "status": "rejected" if reasons else "candidate"}
        if not reasons:
            seam = {"global": [], "local": ["--global-seam-leveling", 0],
                    "off": ["--global-seam-leveling", 0, "--local-seam-leveling", 0]}[getattr(args, "seam_leveling", "global")]
            run("TextureMesh", "-i", project, "-m", surface, "-o", "textured.mvs",
                "--export-type", "obj", *res_option, *mask_option, *seam)
            glb = result / "openmvs.glb"
            report["texturedPrimitives"] = pack_texture(scratch / "textured.obj", glb)
            report["file"] = glb.name
            report["bytes"] = glb.stat().st_size
            if web_faces:
                from plypipe import meshweb

                web_glb = result / "openmvs-web.glb"
                report["web"] = {"file": web_glb.name, **meshweb.make_web(glb, web_glb, web_faces, web_atlas)}
        (result / "openmvs-report.json").write_text(json.dumps(report, indent=2) + "\n")
        # Move the complete result together. Concurrent attempts cannot overwrite a finished directory.
        result.rename(out)
    return report


def main(args) -> int:
    try:
        report = build(args)
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"OpenMVS: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "candidate" else 2
