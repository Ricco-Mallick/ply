# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""plypipe CLI.

    python -m plypipe run <video|frames_dir> --out work/<scene> [options]

Stages run in order: frames, sfm, align, occupancy, train, export. A finished stage leaves
<out>/.done/<stage>.json and is skipped on the next run, so a crashed or pre-empted job
(Kaggle, RunPod spot) resumes where it stopped. --force <stage> re-runs that stage and every
stage after it. --only / --until restrict the range (e.g. --until occupancy on a CPU box).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from plypipe import STAGES, __version__
from plypipe.log import Log
from plypipe.util import PAUSED, Ctx, Paused, clear_from, is_done, mark_done


def _stage_fn(name: str):
    if name == "frames":
        from plypipe.stages import frames
        return frames.run_stage
    if name == "sfm":
        from plypipe.stages import sfm
        return sfm.run_stage
    if name == "align":
        from plypipe.stages import align
        return align.run_stage
    if name == "occupancy":
        from plypipe.stages import occupancy
        return occupancy.run_stage
    if name == "label":
        from plypipe.stages import label
        return label.run_stage
    if name == "mesh":
        from plypipe.stages import mesh
        return mesh.run_stage
    if name == "train":
        from plypipe.stages import train
        return train.run_stage
    if name == "export":
        from plypipe.stages import export
        return export.run_stage
    raise KeyError(name)


def _add_marker_sheet(sub) -> None:
    m = sub.add_parser("marker-sheet", help="an A4 PDF of a printed anchor marker (true scale + AR anchor; plypipe.marker)")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--id", type=int, default=0, help="marker id, 0-49 (one per entrance)")
    m.add_argument("--size", type=float, default=0.18, help="black square side in metres")


def _add_rescale(sub) -> None:
    r = sub.add_parser("rescale", help="rescale a finished twin (a published folder or a job folder) to a measured length, without retraining")
    r.add_argument("folder", type=Path, help="the twin folder: scene.json and the files next to it")
    r.add_argument("--factor", type=float, help="multiply every length in the twin by this")
    r.add_argument("--known", type=float, metavar="M_TRUE", help="a length in metres, measured in the room")
    r.add_argument("--measured", type=float, metavar="M_TWIN", help="the same length measured in the twin (factor = known / measured)")
    r.add_argument("--force", action="store_true", help="allow a factor outside 0.2 to 5")
    r.add_argument("--dry-run", action="store_true", help="say what would change; write nothing")


def _add_priors(sub, run) -> None:  # noqa: ANN001
    g = run.add_argument_group("scale from monocular depth (opt-in, needs a GPU and the MoGe package)")
    g.add_argument("--priors", action="store_true", help="align: measure the scale with MoGe-2 depth against the camera solve's points (2b); "
                                                          "frames that disagree by over 5% fall back to --height-cam")
    p = sub.add_parser("priors", help="measure a job's scale with MoGe-2 depth and save its depth (writes priors/); prints the scale and spread")
    p.add_argument("folder", type=Path, help="a job folder (dense/sparse_txt, or data/sparse/0 for a finished twin) with dense/images")
    for q in (g, p):
        q.add_argument("--priors-model", dest="priors_model", choices=("moge2-l", "moge2-b"), default="moge2-l", help="MoGe-2 ViT-L (2b) or ViT-B (2c)")
        q.add_argument("--priors-frames", dest="priors_frames", type=int, default=150, help="frames spread along the path")
        q.add_argument("--priors-max-seconds", dest="priors_max_seconds", type=float, default=900.0, help="stop predicting after this long and use the frames done")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="plypipe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pipeline (resumable)")
    r.add_argument("input", type=Path, help="a video, a folder of videos (clips of one space, in name order), or a folder of images")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--only", choices=STAGES, help="run just this stage")
    r.add_argument("--from", dest="from_stage", choices=STAGES, help="start at this stage")
    r.add_argument("--until", choices=STAGES, help="stop after this stage")
    r.add_argument("--force", choices=STAGES, help="re-run this stage and all later ones")
    r.add_argument("--quiet", action="store_true", help="log only to <out>/log.jsonl")
    g = r.add_argument_group("frames")
    # no argparse defaults here: a value present in opts beats plan.input_plan(), which measures the clips
    g.add_argument("--fps", type=float, help="kept frames per second of video (default: planned from the walk, ~2.2)")
    g.add_argument("--oversample", type=int, default=4, help="candidates per kept frame for the sharpness pick")
    g.add_argument("--max-frames", type=int, help="cap on kept frames (lowers fps for long videos)")
    g.add_argument("--no-tonemap", action="store_true", help="keep HDR (HLG/PQ) clips' frames as decoded, without tone mapping to SDR")
    g.add_argument("--long-side", type=int, help="working resolution (default: planned from the clips; 1600 for photos)")
    g = r.add_argument_group("label")
    g.add_argument("--no-labels", action="store_true", help="skip the SAM 3 object labelling")
    g.add_argument("--label-frames", type=int, help="frames SAM 3 looks at: every k-th frame up to this many (default 120); "
                                                     "with --label-v2 the most it may look at (default 800)")
    g.add_argument("--label-threshold", type=float, default=0.5)
    g.add_argument("--label-v2", action="store_true",
                   help="labels v2 (plypipe.labels): frames chosen for coverage within --label-budget, prompts batched, parts "
                        "merged into one object with one name, boxes re-lifted on the trained splat's depth in export")
    g.add_argument("--label-budget", type=float, help="--label-v2: seconds of SAM 3 (default 600; an L40S does ~450 frames in that)")
    g.add_argument("--label-prompts", help="--label-v2: auto (default: drop prompts that found nothing in the first 24 frames), "
                                           "all, or a comma-separated list (\"door,window,blackboard,bench\")")
    g = r.add_argument_group("laser scan of the same space (route 8c, see plypipe.scan)")
    g.add_argument("--scan", help="the scan's points (.npz from scripts/lidar/inspect_e57.py, or a coloured .ply), a path or hf:<key>: "
                                  "the video is registered onto it, trained against its depth and started from its points")
    g.add_argument("--no-scan-merge", action="store_true",
                   help="with --scan, train on the largest camera solve only: do not register the other models of a split "
                        "solve onto the scan and merge them in (plypipe.pieces)")
    g = r.add_argument_group("people (SAM 3 masks, see plypipe.people)")
    g.add_argument("--no-people-mask", action="store_true", help="train on whole frames: do not look for people")
    g.add_argument("--people-threshold", type=float, default=0.4, help="SAM 3 score for a person")
    g.add_argument("--mask-prompts", default="person", help="comma-separated SAM 3 prompts masked out of the solve and the training: "
                                                            "people, and anything that moved while filming (\"person,ceiling fan\")")
    g.add_argument("--mask-backend", choices=["auto", "sam3", "yolo"], default="auto",
                   help="auto: SAM 3 where the GPU holds it, YOLO (YOLOE text prompts, else COCO YOLO11-seg) where it does not")
    g.add_argument("--people-max-share", type=float, default=0.45, help="drop a frame that is more than this share person")
    g = r.add_argument_group("sfm")
    g.add_argument("--features", choices=["aliked", "aliked-lg", "sift"], default="aliked",
                   help="aliked: COLMAP's own (needs a pycolmap with ONNX; SIFT otherwise). aliked-lg: ALIKED + LightGlue "
                        "in PyTorch (GPU). sift: classic")
    g.add_argument("--matcher", choices=["auto", "sequential", "exhaustive", "vocabtree"], default="auto")
    g.add_argument("--no-loop-detection", action="store_true", help="sequential matching without retrieval loop closure")
    g.add_argument("--loop-period", type=int, default=10, help="sequential: every Nth frame looks for matches elsewhere in the capture "
                                                               "(1 for clips filmed apart that must join)")
    g.add_argument("--loop-images", type=int, default=50, help="sequential: look-alike frames each loop check retrieves")
    g.add_argument("--sfm-part", choices=["all", "match"], default="all",
                   help="match: stop the sfm stage after features and matching (the GPU half of a split solve); "
                        "map the database later with --reuse-matches")
    g.add_argument("--split-min", type=int, default=400,
                   help="--sfm-part match only splits captures with at least this many frames (smaller ones solve here)")
    g.add_argument("--reuse-matches", action="store_true",
                   help="re-solve from the features and matches already in colmap/database.db (skips extraction and matching)")
    g.add_argument("--no-refill", action="store_true",
                   help="do not go back to the video where frames failed to register (plypipe.refill)")
    g.add_argument("--refill-rounds", type=int, default=3,
                   help="refill rounds: each cuts the gaps again at 2x, 4x, 8x the kept rate and solves them into the model")
    g.add_argument("--refill-max-min", type=float, default=30,
                   help="time limit for all of refill (cutting, people masks and solving), checked inside each round "
                        "and kept across a paused run; 0 skips refill")
    g.add_argument("--no-mapper-fallback", action="store_true",
                   help="keep the global solve even when its camera path jumps or it drops views")
    # no argparse default, as with --mapper: the frames stage reads the camera off the clips (plypipe.lens)
    g.add_argument("--camera-model", choices=["SIMPLE_RADIAL", "RADIAL", "OPENCV", "OPENCV_FISHEYE"],
                   help="lens model for SfM. Default: OPENCV when the clips come from a wide action camera (DJI, GoPro: "
                        "read from the file's tags, else its name), SIMPLE_RADIAL otherwise. OPENCV_FISHEYE beyond ~150 deg")
    g.add_argument("--exhaustive-max", type=int, default=250, help="auto: exhaustive up to this many frames")
    g.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    r.add_argument("--no-growth", action="store_true",
                   help="train once at the planned start instead of growing the splats round by round while the held-out views "
                        "improve (plypipe.growth)")
    r.add_argument("--device-profile", choices=["auto", "off"], default="auto",
                   help="auto: measure this machine's GPU and RAM and hold the plan inside them (splat cap, packed mode, "
                        "loader workers, SAM 3 off on small cards; plan.json['device']). off: plan as on a big cloud GPU")
    # no argparse default: an explicit choice beats the automatic one (ordered video of --incremental-min frames or
    # more goes straight to the incremental mapper), and a default would look explicit
    g.add_argument("--mapper", choices=["global", "incremental", "hierarchical", "keyframes"],
                   help="global SfM (fast) or incremental (slower, more robust on rotation-heavy captures). "
                        "hierarchical: clusters of --hier-leaf-max frames mapped in parallel, merged, one bundle adjustment. "
                        "keyframes: every --keyframe-step-th frame solved first, the rest registered against them. "
                        "Default: global, except ordered video of --incremental-min frames or more")
    g.add_argument("--incremental-min", type=int, default=400,
                   help="ordered video with at least this many frames skips the global mapper when --mapper is not given")
    g.add_argument("--hier-leaf-max", type=int, default=500, help="--mapper hierarchical: frames per cluster, at most")
    g.add_argument("--keyframe-step", type=int, default=4,
                   help="--mapper keyframes: every Nth frame of a clip (plus its first and last) is a keyframe. 4, not 3: "
                        "sequential matching pairs frames at offsets 1, 2, 4, 8 ..., so keyframes 3 apart share no matches")
    g.add_argument("--keyframe-max-gap", type=int, default=8, help="--mapper keyframes: most frames between two keyframes")
    g.add_argument("--focal-35mm", type=float,
                   help="35 mm-equivalent focal of the lens used (phone spec, e.g. 24 for the S24 FE main camera; "
                        "~26 with video stabilisation crop). Starts SfM from the right intrinsics.")
    g = r.add_argument_group("align / occupancy")
    g.add_argument("--height-cam", type=float, default=1.45,
                   help="median phone height above the floor in metres (sets scale); 0 = keep SfM units")
    g.add_argument("--cell", type=float, default=0.1, help="occupancy cell size in metres")
    g = r.add_argument_group("train / export")
    g.add_argument("--preset", choices=["quick", "standard", "high"], default="standard")
    g.add_argument("--no-ppisp", dest="ppisp", action="store_false", default=None, help="no PPISP (the default)")
    g.add_argument("--ppisp", dest="ppisp", action="store_true",
                   help="PPISP exposure model in training (the exported twin renders brighter than the photos)")
    g.add_argument("--iterations", type=int, help="override the preset's training steps")
    g.add_argument("--sh-degree", type=int, choices=[0, 1, 2, 3], help="override the preset's SH degree")
    g.add_argument("--cap-max", type=int, help="override the preset's MCMC splat cap")
    g.add_argument("--min-opacity", type=float, default=0.03,
                   help="export drops splats below this activated opacity (0.03 default; lower keeps fine detail)")
    g.add_argument("--train-dry-run", action="store_true", help="rehearsal: load the scene in the trainer but skip GPU training")
    g.add_argument("--holdout", type=int, default=30,
                   help="hold every Nth view out of training and score the twin on it (PSNR/SSIM/LPIPS); 0 disables")
    g.add_argument("--holdout-block", type=int, default=0,
                   help="also hold out this many consecutive frames from the middle of the longest clip and score them "
                        "apart from the every-Nth views (needs --holdout); 0 disables")
    g.add_argument("--opacity-reg", type=float,
                   help="MCMC opacity regulariser (A/B option; the trainer's default is 0.01)")
    g.add_argument("--pose-opt", action="store_true", help="refine camera poses during training (A/B option)")
    g.add_argument("--depth-loss", action="store_true", help="supervise depth at the SfM track points (A/B option)")
    g.add_argument("--no-fill", dest="fill", action="store_false", default=None,
                   help="ship the floor as trained, without patching the holes the camera never saw")
    g.add_argument("--no-levels", dest="levels", action="store_false", default=None,
                   help="treat the capture as one floor even when the walk went up or down a storey")
    g.add_argument("--no-lidar-depth", dest="lidar_depth", action="store_false", default=None,
                   help="an iPhone LiDAR capture trains against its measured depth maps by default; this turns that off")
    g.add_argument("--bilateral-grid", action="store_true",
                   help="exposure/white balance per photo with bilateral grids instead of PPISP (the twin keeps the photos' brightness)")
    g.add_argument("--exposure-affine", action="store_true",
                   help="exposure/white balance as one affine colour transform per photo (the bilateral grid at 1x1x1), no more "
                        "than --exposure-fold can fold into the splats (A/B option)")
    g.add_argument("--exposure-fold", type=int, metavar="STEPS",
                   help="after training (meant for --bilateral-grid): fit the colour map from the twin's own colours to the photos on "
                        "training views, fold it into the splats, and train on for STEPS with no appearance model, so the viewer "
                        "shows the photos' brightness (A/B option; 0 folds without the steps)")
    g.add_argument("--random-bkgd", action="store_true", help="random training backgrounds: no see-through splats")
    g.add_argument("--no-scale-mcmc", dest="scale_mcmc", action="store_false", default=True,
                   help="leave MCMC's position noise and scale regulariser at gsplat's values for a normalised world. By default they follow the median camera distance: training runs in metres, and unscaled noise is that distance squared too strong (a 5 m classroom block: 25x, which scattered and faded 99%% of the splats over a 15k-step run, 9.8 dB held-out)")
    g.add_argument("--plane-seed", dest="plane_seed", action="store_true", default=None,
                   help="start training with splats on the walls and ceiling found from the solve (plypipe.planeseed; R3 bench F2)")
    g.add_argument("--marker-size", dest="marker_size", type=float, default=None,
                   help="printed anchor marker side in metres (default 0.18, the sheet from `plypipe marker-sheet`)")
    g.add_argument("--no-marker", dest="no_marker", action="store_true", default=None,
                   help="do not look for printed anchor markers (scale and AR anchor)")
    g.add_argument("--fill-ceiling", dest="fill_ceiling", action="store_true", default=None,
                   help="after export's floor fill, complete a filmed ceiling where the walls meet it (plypipe.wallfill; opt-in: "
                        "it can cloud over ceiling the twin already rendered)")
    g.add_argument("--fill-walls", dest="fill_walls", action="store_true", default=None,
                   help="after export's floor fill, also fill gaps in walls and ceilings (plypipe.wallfill; R3 bench F1)")
    g.add_argument("--scale-mcmc", dest="scale_mcmc", action="store_true", help=argparse.SUPPRESS)  # the old opt-in, now the default
    g.add_argument("--antialiased", dest="antialiased", action="store_true", default=True,
                   help="antialias the splats while training (on by default; --no-antialias turns it off)")
    g.add_argument("--no-antialias", dest="no_antialias", action="store_true",
                   help="skip antialiasing (only for a speed test: distant splats sparkle without it)")
    g.add_argument("--gsplat-dir", type=Path, help="gsplat checkout (default $PLY_GSPLAT_DIR or /opt/gsplat)")
    g.add_argument("--ply", type=Path, help="export this PLY instead of <out>/scene.ply")
    g.add_argument("--apply-align", action="store_true", help="export: transform an unaligned PLY into the scene frame")
    g.add_argument("--no-crop", action="store_true")
    g.add_argument("--lite-max", type=int, help="splats in the phone file (default 800000); a larger twin is cut down to this many")
    g.add_argument("--lite-finetune", type=int, metavar="STEPS",
                   help="export: train the phone file on for this many steps at its own splat count and SH degree, and ship it "
                        "when the viewer shows it better than the one it started from. Default 3000, when the phone file has "
                        "fewer splats or SH bands than the twin and a GPU can score it; 0 disables")
    g.add_argument("--dense-occupancy", dest="dense_occupancy", action="store_true", default=True,
                   help="export: rebuild the walking grid from the twin's own depth (5 cm cells; walls and furniture the camera "
                        "solve has no points on), with the sparse grid where the depth saw nothing, and use it unless fewer "
                        "capture positions are walkable on it. The default where a GPU can render")
    g.add_argument("--no-dense-occupancy", dest="dense_occupancy", action="store_false",
                   help="export: keep the walking grid from the camera solve")
    g.add_argument("--dense-layout", dest="dense_layout", action="store_true", default=False,
                   help="export: measure the walls, doors and ceiling (shell.json) from dense_points.npz and the camera path, "
                        "and use it when it passes its own checks, else keep the sparse shell. Opt-in until it is scored against a laser scan: "
                        "on the chapel it found 12 walls where the sparse shell has 6 and none has been checked (2026-11-13)")
    g.add_argument("--no-dense-layout", dest="dense_layout", action="store_false",
                   help="export: keep the layout measured from the camera solve's sparse points (the default)")
    g.add_argument("--floor-vote", dest="floor_vote", action="store_true", default=False,
                   help="export: free the walking grid's unknown cells that the footage shows as floor (plypipe.floorvote): SAM 3 "
                        "'floor' masks on every 3rd training view, each floor pixel cast onto the fitted floor plane, kept where "
                        "nothing stands in front of it (rendered depth, else the points) and seen by 3 views from 2 directions with "
                        "no point above the cell. Never blocks a cell or frees a blocked one. Opt-in until it is run on a real capture "
                        "(needs a GPU for SAM 3; about 0.35 s a view on an L40S, estimated)")
    g.add_argument("--mesh", choices=["colmap", "tsdf"], default="colmap",
                   help="colmap (default): the mesh stage's COLMAP patch-match stereo and Poisson, mesh.ply. tsdf: export fuses the depth of its dense "
                        "pass into mesh.glb (about 300k triangles, vertex colours) and collision.glb (about 20k); needs a GPU and the dense pass. "
                        "For post-publication review of a textured mesh, use the openmvs subcommand.")
    g.add_argument("--no-clean", action="store_true",
                   help="export without the cleanup filters (near-invisible Gaussians, oversized blobs); the lidar subcommand has its own")
    g.add_argument("--mesh-keep-raw", action="store_true",
                   help="--mesh tsdf: also save the extraction before anything is dropped or simplified, as mesh_raw.npz (hundreds of MB)")
    m = sub.add_parser("openmvs", help="build a textured mesh from a finished, aligned job for separate review")
    m.add_argument("job", type=Path, help="job with data/sparse/0 and undistorted photos")
    m.add_argument("--out", type=Path, required=True, help="new directory for the mesh candidate and report")
    m.add_argument("--bin-dir", type=Path, help="directory containing the OpenMVS executables (default: PATH)")
    m.add_argument("--surface", type=Path, help="texture an existing PLY mesh in the same aligned metre frame")
    m.add_argument("--refine", action="store_true", help="run the optional OpenMVS mesh refinement before texturing")
    m.add_argument("--resolution-level", type=int, choices=range(5), default=1, help="image pyramid level (0 is full resolution)")
    m.add_argument("--min-resolution", type=int, default=640, help="minimum long edge in pixels for the image pyramid")
    m.add_argument("--max-threads", type=int, default=0, help="OpenMVS thread limit (0 uses all available cores)")
    m.add_argument("--max-components", type=int, default=200, help="maximum connected pieces accepted for texture export")
    m.add_argument("--seam-leveling", choices=["global", "local", "off"], default="off",
                   help="colour matching across texture seams; both OpenMVS passes blacked out most charts on our CPU build, so off by default")
    m.add_argument("--web-faces", type=int, default=300_000, help="target web mesh face count (0 disables web export)")
    m.add_argument("--web-atlas", type=int, default=4096, help="side length in pixels of each web texture atlas")
    _add_rescale(sub)
    _add_marker_sheet(sub)
    _add_priors(sub, r)
    lp = sub.add_parser("lidar", help="a laser scan (points .npz from scripts/lidar/inspect_e57.py, or a coloured .ply) as a twin: no training")
    lp.add_argument("input", type=Path, help="points-1cm.npz (points, colors, stations) or a coloured PLY")
    lp.add_argument("--out", type=Path, required=True)
    lp.add_argument("--voxel", type=float, default=0.01, help="metres between splats; coarsened when the cloud is over the High splat count")
    lp.add_argument("--cap", type=int, help="splat cap (default the High preset's, 2,000,000)")
    lp.add_argument("--up", default="auto", choices=["auto", *(s + a for s in "+-" for a in "xyz")], help="the file's up axis (default: from its surfaces)")
    lp.add_argument("--sh-degree", type=int, default=3, choices=[0, 1, 2, 3], help="SH degree written; bands above 0 are zero (3 is the trainer's layout)")
    lp.add_argument("--cell", type=float, default=0.05, help="walking grid cell in metres")
    lp.add_argument("--lite-max", type=int, help="splats in the phone file (default 800000)")
    lp.add_argument("--no-clean", action="store_true", help="export without the cleanup filters")
    lp.add_argument("--no-crop", action="store_true")
    lp.add_argument("--no-export", action="store_true", help="write scene.ply, scene.json, occupancy and shell only")
    lp.add_argument("--quiet", action="store_true")
    return ap


def _priors_main(a) -> int:  # noqa: ANN001
    from plypipe.stages import priors
    log = Log(a.folder, quiet=False)
    ctx = Ctx(out=a.folder, log=log, opts={k: v for k, v in vars(a).items() if k.startswith("priors_")})
    try:
        priors.run_stage(ctx)
    except Exception as e:
        log.emit("priors", "error", str(e), trace=traceback.format_exc()[-2000:])
        return 1
    readout = json.dumps(priors.readout(a.folder), indent=2)
    (a.folder / "priors" / "readout.json").write_text(readout)
    print(readout)
    return 0


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "openmvs":
        from plypipe import openmvs
        return openmvs.main(a)
    if os.environ.get("PLY_PDEATHSIG") == "1":  # started by a worker: if the worker dies, stop (training saves first)
        try:
            import ctypes
            import signal
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
        except Exception:
            pass
    if a.cmd == "marker-sheet":
        from plypipe import marker
        return marker.main(a)
    if a.cmd == "rescale":
        from plypipe import rescale
        return rescale.main(a)
    if a.cmd == "priors":
        return _priors_main(a)
    if a.cmd == "lidar":
        from plypipe import lidar_splat
        return lidar_splat.main(a)
    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out, quiet=a.quiet)
    opts = {k: v for k, v in vars(a).items() if k not in ("cmd", "input", "out")}
    if opts.get("gsplat_dir"):
        opts["gsplat_dir"] = str(opts["gsplat_dir"])
    ctx = Ctx(out=out, log=log, opts=opts)
    ctx.opts["_input"] = str(a.input)  # the clips, for stages that go back to the video (plypipe.refill)

    order = list(STAGES)
    lo = order.index(a.only or a.from_stage or "frames")
    hi = order.index(a.only or a.until or "export")  # the splat is the product: the three.js twin/mesh is opt-in
    if opts.get("device_profile", "auto") != "off":
        _device_profile(ctx, order[lo:hi + 1])
    if a.force:
        clear_from(ctx, order[order.index(a.force):])
    (out / "job.json").write_text(json.dumps({"input": str(a.input), "opts": opts, "version": __version__}, indent=2, default=str))

    for name in order[lo:hi + 1]:
        if is_done(ctx, name):
            log.emit(name, "skip", "already done")
            continue
        log.emit(name, "start")
        t0 = time.time()
        try:
            fn = _stage_fn(name)
            report = fn(ctx, a.input) if name == "frames" else fn(ctx)
        except Paused as e:  # saved and stopped on request: run the same command again to continue
            log.emit(name, "paused", f"{e}. Run the same command again to continue from the restore point")
            return PAUSED
        except Exception as e:  # report and stop; the next run resumes here
            log.emit(name, "error", str(e), trace=traceback.format_exc()[-2000:])
            return 1
        report["seconds"] = round(time.time() - t0, 1)
        if report.get("partial"):  # a split stage paused part-way: not done, and nothing after it can run yet
            log.emit(name, "paused", report["partial"], **report)
            return 0
        mark_done(ctx, name, report)
        log.emit(name, "done", **report)
    # the same gate the worker applies: say what is wrong with this run, in words that name the cause
    if hi == len(order) - 1:
        from plypipe import plan, verify
        rep = out / "report.json"
        quality = verify.check(json.loads(rep.read_text()) if rep.exists() else {}, plan.read(out))
        for issue in quality["issues"]:
            log.emit("verify", "warn" if issue["level"] == "warn" else "error", issue["message"])
        if not quality["ok"]:
            log.emit("verify", "error", "quality gate failed: this twin should not be published")
            return 1
    return 0


def _device_profile(ctx: Ctx, stages: list[str]) -> None:
    """Measure this machine (plypipe.device) and record its ceilings in plan.json for the stages to read. Every
    invocation measures again: a job resumed on another PC plans for that PC."""
    from plypipe import device, plan
    dp = device.device_plan(device.probe(ctx.out))
    plan.write(ctx.out, "device", dp)
    ctx.log.emit("plan", "progress", f"device: {dp['why']}")
    if not dp["sam3"] and dp["trainable"] and ctx.opts.get("mask_backend", "auto") == "auto" and "sfm" in stages:
        ctx.log.emit("plan", "progress", "people masks with YOLO: SAM 3 does not fit this GPU")
    if not dp["sam3"]:
        # labels (SAM 3 object labelling) have no YOLO path yet; people masks do (plypipe.people_yolo) unless there is no GPU
        skip = [("no_labels", "label", "SAM 3 labels")] + ([] if dp["trainable"] else [("no_people_mask", "sfm", "people masks")])
        for key, stage, what in skip:
            # masks made earlier on a bigger card (Kaggle coverage run, then train here) are still used: they cost nothing now
            made = key == "no_people_mask" and (ctx.out / "masks" / "people.json").is_file()
            if stage in stages and not ctx.opts.get(key) and not made:
                ctx.opts[key] = True
                ctx.log.emit("plan", "warn", f"{what} skipped: SAM 3 does not fit this GPU (run that stage on a bigger card, "
                                             "or pass --device-profile off to try anyway)")
    if not dp["trainable"] and "train" in stages:
        ctx.log.emit("plan", "warn", "this machine cannot train: stop with --until occupancy and train elsewhere")


if __name__ == "__main__":
    sys.exit(main())
