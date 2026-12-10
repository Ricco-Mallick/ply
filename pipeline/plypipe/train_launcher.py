# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""Run gsplat's examples/simple_trainer.py (pinned SHA) with a Ply preset, in-process.

Invoked by the `train` stage as a subprocess inside the GPU environment:

    python -m plypipe.train_launcher --examples /opt/gsplat/examples --data <out>/data \
        --result <out>/train --preset standard [--no-ppisp]

Building the Config object here (instead of passing CLI flags) avoids depending on tyro's flag
spelling for booleans, and lets presets scale PPISP's controller schedule with max_steps.

Training happens in the scene frame (normalize_world_space=False): the aligned model already
has +Y up, floor at y=0 and metric scale, so the exported PLY is directly viewer-ready.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from plypipe import evalsplit, finetune

OPACITY_REG = 0.01  # the "mcmc" preset of simple_trainer; lower values keep more faint splats (plan variant Q5)

PRESETS = {
    # steps, SH degree, max Gaussians (MCMC cap), appearance model. No appearance model by default: PPISP and
    # bilateral grids correct exposure only inside the trainer, so their twins opened ×1.20-1.28 brighter in the
    # viewer (Dr Johnson, docs/BENCHMARK.md), while the plain fit matched the photos (×1.00, +9 dB as the viewer shows it)
    "quick": {"max_steps": 7_000, "sh_degree": 2, "cap_max": 600_000, "ppisp": False},
    "standard": {"max_steps": 30_000, "sh_degree": 3, "cap_max": 1_500_000, "ppisp": False},
    "high": {"max_steps": 40_000, "sh_degree": 3, "cap_max": 2_000_000, "ppisp": False},
}


def build_config(st, data: str, result: str, preset: str, ppisp: bool | None, antialiased: bool,
                 iterations: int | None = None, sh_degree: int | None = None, cap_max: int | None = None,
                 holdout: int = 0, pose_opt: bool = False, depth_loss: bool = False, world_scale: float | None = None,
                 bilateral_grid: bool = False, random_bkgd: bool = False, opacity_reg: float = OPACITY_REG, holdout_block: int = 0,
                 from_splats: int = 0, exposure_affine: bool = False, grow_cap: int = 0):
    p = dict(PRESETS[preset])
    # the capture app's advanced settings: explicit values win over the preset
    for k, v in (("max_steps", iterations), ("sh_degree", sh_degree), ("cap_max", cap_max)):
        if v is not None:
            p[k] = v
    if from_splats:  # a fine-tune (plypipe.finetune): the cap is the model's own count, so MCMC moves splats and adds none
        p["cap_max"] = from_splats
        if grow_cap and grow_cap > from_splats:  # a growth round: MCMC adds splats (where the error is) up to grow_cap
            p["cap_max"] = int(grow_cap)
    use_ppisp = p["ppisp"] if ppisp is None else ppisp
    steps = p["max_steps"]
    # world_scale: the median camera distance in metres. The MCMC recipe (noise_lr 5e5, scale_reg 0.01) is tuned
    # for gsplat's normalised world, where that distance is 1. Training here runs in metres, and gsplat's position
    # noise is lr x covariance (metres cubed), so a room 3 m across got 9x the intended noise and a hall far more.
    # Dividing by the scale (squared for the noise) gives every room the noise the recipe was tuned with.
    ws = world_scale if world_scale and world_scale > 0 else 1.0
    if holdout_block and not (holdout and holdout > 1):
        raise ValueError("--holdout-block is scored next to the every-Nth views: it needs --holdout N (N > 1)")
    cfg = st.Config(
        init_opa=0.5, init_scale=0.1, opacity_reg=opacity_reg, scale_reg=0.01 / ws,
        # MCMC relocates until refine_stop_iter (25k by default, i.e. 25k of gsplat's 30k). Below 25k steps it never
        # stops, so the last splats are teleported with no time left to fit; keep upstream's ratio at any length
        strategy=st.MCMCStrategy(verbose=True, cap_max=p["cap_max"], refine_stop_iter=int(steps * 0.83), noise_lr=5e5 / ws**2),
    )
    cfg.data_dir = data
    cfg.data_factor = 1  # frames are already capped at 1600 px
    cfg.result_dir = result
    cfg.normalize_world_space = False
    # holdout N: every Nth view is kept out of training and scored (PSNR/SSIM/LPIPS) once, at the last step.
    # 0 trains on every view (index 0 is still gsplat's only hold-out) and scores nothing
    cfg.test_every = holdout if holdout and holdout > 1 else 10**9
    cfg.max_steps = steps
    cfg.eval_steps = [steps] if holdout and holdout > 1 else []
    # PPISP has no per-frame exposure for a held-out view: the colour-corrected scores separate tone from detail
    cfg.use_color_correction_metric = bool(holdout and holdout > 1)
    cfg.pose_opt = bool(pose_opt)
    cfg.depth_loss = bool(depth_loss)  # disparity at the views' own SfM track points (sparse), already in gsplat
    cfg.save_steps = [steps]
    cfg.save_ply = True
    # PLY_LIVE_SNAPSHOTS="0.15,0.4,0.7": also save PLYs part-way, for the live view on the status page
    cfg.ply_steps = sorted({*(max(1, int(steps * float(f))) for f in os.environ.get("PLY_LIVE_SNAPSHOTS", "").split(",") if f.strip()), steps})
    cfg.sh_degree = p["sh_degree"]
    if from_splats:
        # gsplat adds one SH band every 1000 steps; a fitted model would spend them refitting its base colour alone
        cfg.sh_degree_interval = 1
        cfg.means_lr = cfg.means_lr * finetune.MEANS_LR
    cfg.disable_viewer = True
    cfg.disable_video = True
    cfg.antialiased = antialiased
    has_ppisp = "post_processing" in getattr(st.Config, "__dataclass_fields__", {"post_processing": None})
    # random backgrounds: a splat cannot pass as "dark" by being transparent over the black training background,
    # which is what shows as see-through gaps in the viewer
    cfg.random_bkgd = bool(random_bkgd)
    if (bilateral_grid or exposure_affine) and has_ppisp:
        # per-photo affine colour grids, identity-initialised: they absorb exposure and white balance while the splats
        # stay at the photos' average exposure. PPISP's splats live in pre-ISP radiance and open brighter in the viewer
        use_ppisp = False
        cfg.post_processing = "bilateral_grid"
        if exposure_affine:
            # one affine colour transform per photo, exactly what plypipe.exposure's fold can undo: the grid at 1x1x1.
            # Q1 (Dr Johnson): the default 16x16x8 grid carries low-frequency image content one map cannot undo (a
            # perturbed grid leaves a 0.23 residual against one affine map) and the fold cost 0.50 dB. A 1x1x1 grid is
            # one map to 2e-7, the identity at initialisation, and its total_variation_loss is 0.0. That was verified
            # on the pure-torch lib_bilagrid, so the fused CUDA grid stays off; at 1x1x1 there is nothing to fuse
            cfg.bilateral_grid_shape = (1, 1, 1)
            cfg.bilateral_grid_fused = False
        else:
            try:
                import fused_bilagrid  # noqa: F401
                cfg.bilateral_grid_fused = True
            except ImportError:
                cfg.bilateral_grid_fused = False
    elif use_ppisp and not has_ppisp:  # gsplat <= 1.5.x: exposure drift handled by the appearance embedding instead
        use_ppisp = False
        cfg.app_opt = True
    elif use_ppisp:
        cfg.post_processing = "ppisp"
        cfg.ppisp_controller_activation_num_steps = int(steps * 0.83)
    elif has_ppisp:
        cfg.post_processing = None
        cfg.app_opt = False
    return cfg, {"preset": preset, "maxSteps": steps, "shDegree": p["sh_degree"], "capMax": p["cap_max"],
                 "ppisp": use_ppisp, "antialiased": antialiased, "holdout": holdout if holdout and holdout > 1 else 0,
                 "poseOpt": bool(pose_opt), "depthLoss": bool(depth_loss), "worldScale": round(ws, 4),
                 "appearance": getattr(cfg, "post_processing", None) or ("app_opt" if getattr(cfg, "app_opt", False) else None),
                 "randomBkgd": bool(random_bkgd),
                 **({"opacityReg": opacity_reg} if opacity_reg != OPACITY_REG else {}),
                 **({"holdoutBlock": holdout_block} if holdout_block else {}),
                 **({"fromSplats": from_splats} if from_splats else {}),
                 **({"growCap": int(grow_cap)} if from_splats and grow_cap and grow_cap > from_splats else {}),
                 **({"exposureAffine": True} if exposure_affine and getattr(cfg, "post_processing", None) == "bilateral_grid" else {})}


# Opaque flat splats (--surfel). Echo-3's published splats are ~99% flat discs (thin axis at the format's floor) with a
# median opacity of 0.97: one solid disc per spot on a surface, which still reads as that surface from an angle the
# capture never took. MCMC's recipe leaves Ply's at a median of 0.10: stacks of faint blobs that fit the photos and
# turn to haze off the path. Two changes on top of the recipe, nothing else touched:
#  - flatten: from SURFEL_FLATTEN_FROM steps on, every splat's smallest axis is held at or under SURFEL_THIN_M
#    (Gaussian Surfels: the disc's own orientation carries the surface normal);
#  - binarise: from SURFEL_BINARIZE_FROM of the run on, the L1 push towards zero becomes an entropy loss that pushes
#    each opacity to 0 or 1. It starts while MCMC still relocates, so splats driven to zero are moved to where they
#    are needed instead of piling up dead after refine_stop_iter.
SURFEL_THIN_M = 2e-4
SURFEL_FLATTEN_FROM = 500
SURFEL_BINARIZE_FROM = 0.5
SURFEL_BINARIZE_WEIGHT = 0.02
SURFEL_STATS_EVERY = 1000


def surfel_stats(scales, opacities, sample: int = 200_000) -> dict:
    """Flat share (thin < 0.1 x middle axis), opacity quantiles and the dead share, on up to `sample` splats (the same
    numbers ~/ply-eval/echo3-study/surfel_stats.py reads from a file)."""
    import torch
    with torch.no_grad():
        n = int(scales.shape[0])
        idx = torch.randperm(n, device=scales.device)[:sample] if n > sample else slice(None)
        s = torch.sort(torch.exp(scales[idx].float()), dim=1).values
        o = torch.sigmoid(opacities[idx].float().reshape(-1))
        flat = (s[:, 0] < 0.1 * s[:, 1].clamp_min(1e-12)).float().mean()
        return {"splats": n, "flat": round(float(flat), 4), "opacityMedian": round(float(o.median()), 4),
                "opaque": round(float((o > 0.9).float().mean()), 4), "faint": round(float((o < 0.2).float().mean()), 4),
                "dead": round(float((o < 0.005).float().mean()), 4), "largestAxisMedianM": round(float(s[:, 2].median()), 5)}


def install_surfels(st, cfg, thin: float = SURFEL_THIN_M, flatten_from: int = SURFEL_FLATTEN_FROM,
                    binarize_from: float = SURFEL_BINARIZE_FROM, weight: float = SURFEL_BINARIZE_WEIGHT,
                    log=print) -> dict:
    """Wrap the MCMC strategy instance and gsplat's opacity regulariser for opaque flat splats (see SURFEL_* above).

    The strategy's step_post_backward runs after the optimiser step at the pinned gsplat, so the thin axis is clamped on
    the values the next render uses. The opacity regulariser is only called while cfg.opacity_reg > 0, so that must
    stay on (it is the MCMC recipe's own term until binarisation starts)."""
    import math

    import torch
    if not cfg.opacity_reg or cfg.opacity_reg <= 0:
        raise ValueError("--surfel binarises through gsplat's opacity regulariser: it needs --opacity-reg > 0")
    strat = cfg.strategy
    start_bin = int(round(cfg.max_steps * binarize_from))
    log_thin = math.log(thin)
    now = {"step": 0}
    pre, post = strat.step_pre_backward, strat.step_post_backward

    def step_pre_backward(params, optimizers, state, step, info, *a, **k):
        now["step"] = int(step)
        return pre(params, optimizers, state, step, info, *a, **k)

    def step_post_backward(params, optimizers, state, step, info, *a, **k):
        out = post(params, optimizers, state, step, info, *a, **k)
        if step >= flatten_from:
            with torch.no_grad():
                s = params["scales"]
                i = s.argmin(dim=1, keepdim=True)
                s.scatter_(1, i, s.gather(1, i).clamp(max=log_thin))
        if step % SURFEL_STATS_EVERY == 0 or step == cfg.max_steps - 1:
            log(json.dumps({"plySurfels": {"step": int(step), **surfel_stats(params["scales"], params["opacities"])}}))
        return out

    strat.step_pre_backward = step_pre_backward
    strat.step_post_backward = step_post_backward
    l1 = st.opacity_reg_loss
    w0 = float(cfg.opacity_reg)

    def opacity_reg_loss(opacities):
        if now["step"] < start_bin:
            return l1(opacities)
        o = torch.sigmoid(opacities).clamp(1e-4, 1 - 1e-4)
        entropy = -(o * torch.log(o) + (1 - o) * torch.log(1 - o)).mean()
        return entropy * (weight / w0)  # gsplat multiplies by cfg.opacity_reg

    st.opacity_reg_loss = opacity_reg_loss
    return {"thinM": thin, "flattenFrom": int(flatten_from), "binarizeFrom": start_bin, "binarizeWeight": weight}


def depth_l1_loss(pred_depth, gt_depth, scene_scale: float = 1.0):
    """gsplat's sparse depth loss (L1 in disparity): the same value, with a gradient that stays finite.

    gsplat writes where(depth > 0, 1 / depth, 0), whose gradient is NaN wherever the sampled depth is exactly 0. The
    bilinear sample passes that NaN to every pixel around the track point, also to one it weighs at exactly 0, and
    every splat rendered on that pixel turns NaN (docs/EXPERIMENTS.md, Q4a). The inner where keeps 1 / 0 out of the graph.
    """
    import torch

    if pred_depth.numel() == 0:  # a view with no track point in frame: the mean of nothing is NaN
        return pred_depth.sum()
    seen, known = pred_depth > 0.0, gt_depth > 0.0
    disp = torch.where(seen, 1.0 / torch.where(seen, pred_depth, torch.ones_like(pred_depth)), torch.zeros_like(pred_depth))
    disp_gt = torch.where(known, 1.0 / torch.where(known, gt_depth, torch.ones_like(gt_depth)), torch.zeros_like(gt_depth))
    return torch.nn.functional.l1_loss(disp, disp_gt) * scene_scale


_INLINE_153 = """                disp = torch.where(depths > 0.0, 1.0 / depths, torch.zeros_like(depths))
                disp_gt = 1.0 / depths_gt  # [1, M]
                depthloss = F.l1_loss(disp, disp_gt) * self.scene_scale
"""


def _inline_depth_loss_to_function(path: str) -> bool:
    """gsplat 1.5.3 (the Kaggle training venv) writes the depth loss inline instead of calling depth_l1_loss, so there
    is nothing to replace and its where(depth > 0, 1 / depth, 0) turns splats NaN. Rewrite those three lines into a call
    of a module-level depth_l1_loss, which main() then points at the finite version above. Returns True if it patched."""
    if not os.path.isfile(path):
        return False
    src = open(path).read()
    if "def depth_l1_loss" in src or _INLINE_153 not in src:
        return False
    src = src.replace(_INLINE_153, "                depthloss = depth_l1_loss(depths, depths_gt, self.scene_scale)\n")
    src += "\n\ndef depth_l1_loss(pred_depth, gt_depth, scene_scale=1.0):  # plypipe.train_launcher replaces this\n    raise NotImplementedError\n"
    open(path, "w").write(src)
    print("[train] gsplat 1.5.3: inline depth loss rewritten to the finite depth_l1_loss", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True, help="gsplat/examples directory of the pinned checkout")
    ap.add_argument("--data", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="standard")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--ppisp", dest="ppisp", action="store_true", default=None)
    g.add_argument("--no-ppisp", dest="ppisp", action="store_false")
    ap.add_argument("--antialiased", action="store_true")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--sh-degree", type=int)
    ap.add_argument("--cap-max", type=int)
    ap.add_argument("--holdout", type=int, default=0, help="score every Nth view, held out of training (0: off)")
    ap.add_argument("--holdout-block", type=int, default=0,
                    help="also hold out this many consecutive frames from the middle of the longest clip, scored apart (needs --holdout)")
    ap.add_argument("--frames-index", help="frames_index.json (frame -> clip) the block is chosen from; without it all views count as one clip")
    ap.add_argument("--opacity-reg", type=float, default=OPACITY_REG, help="MCMC opacity regulariser")
    ap.add_argument("--pose-opt", action="store_true")
    ap.add_argument("--depth-loss", action="store_true")
    ap.add_argument("--lidar-depth", help="lidar.json of an iPhone LiDAR capture: its measured depth maps feed the depth loss "
                                          "(dense, confident pixels) instead of the sparse track points; implies --depth-loss")
    ap.add_argument("--masks", help="folder of <image>.png keep-masks (plypipe.people: black on people); masked pixels get no loss")
    ap.add_argument("--init-points", help="npz of points + colors (scene frame) added to the camera-solve points the gaussians start "
                                           "from (plypipe.scan: a laser scan); thinned to half the splat cap")
    ap.add_argument("--bilateral-grid", action="store_true")
    ap.add_argument("--exposure-affine", action="store_true", help="the bilateral grid at 1x1x1: one affine colour transform per photo")
    ap.add_argument("--random-bkgd", action="store_true")
    ap.add_argument("--from-ply", help="fine-tune: start from this trained model instead of the SfM points, the splat cap at its own "
                                       "count (its SH is cut to --sh-degree)")
    ap.add_argument("--grow-cap", type=int, help="with --from-ply: let MCMC add splats up to this many (a growth round, plypipe.growth)")
    ap.add_argument("--world-scale", type=float, help="median camera distance (scene units): MCMC noise/scale_reg follow it")
    ap.add_argument("--surfel", action="store_true", help="opaque flat splats (SURFEL_* in this module): thin axis held "
                                                          "at --surfel-thin, opacities pushed to 0 or 1 from mid-run")
    ap.add_argument("--surfel-thin", type=float, default=SURFEL_THIN_M, help="--surfel: thin-axis ceiling in metres")
    ap.add_argument("--surfel-binarize-from", type=float, default=SURFEL_BINARIZE_FROM,
                    help="--surfel: share of the run after which opacities are pushed to 0 or 1")
    ap.add_argument("--surfel-binarize-weight", type=float, default=SURFEL_BINARIZE_WEIGHT, help="--surfel: entropy weight")
    ap.add_argument("--restore", help="folder for restore points: autosave every PLY_AUTOSAVE_MIN minutes, save-and-exit on a signal (plypipe.restore)")
    ap.add_argument("--resume", action="store_true", help="continue from the restore point in --restore when its settings match")
    ap.add_argument("--packed", action="store_true", help="gsplat's packed rasterisation: less VRAM, a little slower (plypipe.device)")
    ap.add_argument("--loader-workers", type=int, help="DataLoader worker processes (gsplat hard-codes 4; each is a process holding RAM)")
    ap.add_argument("--dry-run", action="store_true",
                    help="everything except the GPU work: import the trainer, build the config, load the scene with gsplat's parser")
    a = ap.parse_args(argv)
    if a.lidar_depth:
        a.depth_loss = True
    if a.dry_run:  # CPU rehearsal: CUDA-only extensions may be missing; stand in for them so the import itself is tested
        import importlib.util, types
        # only fused_ssim is imported at module level (fused_bilagrid only when the bilateral grid is on)
        if importlib.util.find_spec("fused_ssim") is None:
            stub = types.ModuleType("fused_ssim")
            stub.fused_ssim = lambda *x, **k: None
            sys.modules["fused_ssim"] = stub

    if not a.dry_run:  # Kaggle's CUDA 13 cannot build fused-ssim: the same SSIM in plain PyTorch (plypipe.ssim_fallback)
        import importlib.util
        if importlib.util.find_spec("fused_ssim") is None:
            from plypipe import ssim_fallback
            sys.modules["fused_ssim"] = ssim_fallback
            print("[train] fused-ssim is not installed: using the PyTorch SSIM (plypipe.ssim_fallback)", flush=True)

    index = evalsplit.read_index(os.path.abspath(a.frames_index)) if a.frames_index else None
    start = None
    if a.from_ply:
        start = finetune.read_splats(os.path.abspath(a.from_ply), PRESETS[a.preset]["sh_degree"] if a.sh_degree is None else a.sh_degree)
    sys.path.insert(0, os.path.abspath(a.examples))
    os.chdir(a.examples)  # simple_trainer imports sibling modules (datasets, utils, gsplat_viewer)
    if a.depth_loss:
        _inline_depth_loss_to_function(os.path.join(os.path.abspath(a.examples), "simple_trainer.py"))
    import simple_trainer as st  # noqa: E402

    cfg, summary = build_config(st, os.path.abspath(a.data), os.path.abspath(a.result), a.preset, a.ppisp, a.antialiased,
                                a.iterations, a.sh_degree, a.cap_max, a.holdout, a.pose_opt, a.depth_loss, a.world_scale,
                                a.bilateral_grid, a.random_bkgd, a.opacity_reg, a.holdout_block, len(start["means"]) if start else 0,
                                exposure_affine=a.exposure_affine, grow_cap=a.grow_cap or 0)
    block = None
    patched = [flag for flag, on in (("--holdout-block", a.holdout_block), ("--depth-loss", a.depth_loss), ("--from-ply", start),
                                     ("--masks", a.masks), ("--init-points", a.init_points), ("--surfel", a.surfel)) if on]
    if patched:
        import torch
        if not a.dry_run and torch.cuda.device_count() > 1:  # gsplat would spawn workers that do not see the patch
            raise SystemExit(f"{', '.join(patched)}: needs one visible GPU (CUDA_VISIBLE_DEVICES)")
    if a.holdout_block:
        block = evalsplit.install(st, a.holdout_block, index)
    if a.depth_loss:
        if not hasattr(st, "depth_l1_loss"):  # a gsplat pin that computes the loss elsewhere must not train unpatched
            raise SystemExit("--depth-loss: simple_trainer has no depth_l1_loss to replace (check the gsplat pin)")
        st.depth_l1_loss = depth_l1_loss
    if a.lidar_depth:
        from plypipe import lidar_depth
        stats = lidar_depth.install(st, os.path.abspath(a.lidar_depth))
        summary["lidarDepth"] = {"maps": stats["maps"], "samplesPerView": lidar_depth.SAMPLES, "rangeM": [lidar_depth.NEAR, lidar_depth.FAR]}
    if a.init_points and not start:
        summary["initPoints"] = install_init(st, os.path.abspath(a.init_points), int(cfg.strategy.cap_max))
    if a.masks:  # after the LiDAR wrapper, so its dense depth samples are filtered too
        from plypipe import people
        mstats = people.install(st, os.path.abspath(a.masks))
        summary["peopleMasks"] = {"masks": mstats["masks"]}
    if start:
        if not hasattr(st, "create_splats_with_optimizers"):  # nothing to wrap: the run would start from the SfM points
            raise SystemExit("--from-ply: simple_trainer has no create_splats_with_optimizers to start from a model (check the gsplat pin)")
        finetune.install(st, start)
    if a.packed and hasattr(cfg, "packed"):
        cfg.packed = True
        summary["packed"] = True
    # On by default (PLY_VISIBLE_ADAM=0 opts out). Taming 3DGS's visible Adam: only splats in the current view are updated. With plain Adam the opacity and scale
    # regularisers reach every splat every step, and Adam's normalisation turns that tiny gradient into a full-rate step
    # for splats out of view. In a multi-room capture most splats are out of view most of the time: their opacity drains
    # and MCMC relocated ~99% of them every 100 steps (classroom test A, 30 Nov 2026: 3.47M of 3.5M at step 13,600).
    if os.environ.get("PLY_VISIBLE_ADAM", "1") == "1" and hasattr(cfg, "visible_adam"):
        cfg.visible_adam = True
        summary["visibleAdam"] = True
        fix_selective_adam(st)
    if a.loader_workers is not None:
        summary["loaderWorkers"] = limit_loader_workers(st, a.loader_workers)
    if a.surfel:  # binarisation starts at a share of max_steps (steps_scaler is always 1 here)
        summary["surfel"] = install_surfels(st, cfg, a.surfel_thin, SURFEL_FLATTEN_FROM, a.surfel_binarize_from,
                                            a.surfel_binarize_weight, log=lambda s: print(s, flush=True))
    cfg.adjust_steps(cfg.steps_scaler)
    if a.restore and not a.dry_run:
        from plypipe import restore
        key = os.environ.get("PLY_RESTORE_KEY") or restore.restore_key(sys.argv[1:])
        summary["restore"] = restore.install(st, cfg, os.path.abspath(a.restore), a.resume, key)
    os.makedirs(a.result, exist_ok=True)
    with open(os.path.join(a.result, "ply_preset.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"plyTrainConfig": summary}), flush=True)
    if a.dry_run:
        parser = st.Parser(data_dir=cfg.data_dir, factor=cfg.data_factor, normalize=cfg.normalize_world_space, test_every=cfg.test_every)
        ds = st.Dataset(parser, split="train")
        item = ds[0]
        found = {"images": len(parser.image_names), "trainImages": len(ds), "points": int(len(parser.points)),
                 "imageShape": list(item["image"].shape), "sceneScale": float(parser.scene_scale)}
        if a.masks:  # how much of the training views the people masks take out
            shares = [1.0 - float(ds[i]["mask"].float().mean()) for i in range(len(ds)) if "mask" in ds[i]]
            found.update(maskedViews=len(shares), maskedShareMean=round(sum(shares) / len(shares), 4) if shares else 0.0)
        if a.holdout_block:
            found.update(valImages=len(st.Dataset(parser, split="val")), blockImages=len(st.Dataset(parser, split="block")),
                         block=block["block"])
        if start:  # upstream's parameters and optimizers, built on the CPU, holding the model
            splats, _ = st.create_splats_with_optimizers(parser, sh_degree=cfg.sh_degree, scene_scale=float(parser.scene_scale), device="cpu")
            found.update(startSplats=len(splats["means"]), startShCoefficients=int(splats["shN"].shape[1]) + 1)
        print(json.dumps({"plyTrainDryRun": found}), flush=True)
        return 0
    st.cli(st.main, cfg, verbose=True)
    try:  # what the run really used: calibrates plypipe.device's per-splat estimate on small cards
        import torch
        if torch.cuda.is_available():
            summary["peakVramGB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            # reserved is what the allocator held, and what runs out first: the gap to allocated is fragmentation
            summary["peakReservedGB"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            summary["vramTotalGB"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
            with open(os.path.join(a.result, "ply_preset.json"), "w") as f:
                json.dump(summary, f, indent=2)
    except Exception:
        pass
    return 0


def limit_loader_workers(st, workers: int) -> int:
    """simple_trainer builds its DataLoader with num_workers=4 inline; wrap the class it sees so the count follows RAM."""
    import torch
    base = torch.utils.data.DataLoader
    n = max(0, int(workers))

    class Loader(base):
        def __init__(self, *args, **kw):
            if "num_workers" in kw:
                kw["num_workers"] = min(kw["num_workers"], n)
                if n == 0:
                    kw.pop("persistent_workers", None)
            super().__init__(*args, **kw)

    mod = getattr(st, "torch", None)
    if mod is not None:
        mod.utils.data.DataLoader = Loader
    return n


def fix_selective_adam(st) -> bool:
    """gsplat main (the Modal image's pin, 512d366b) builds every optimizer with fused=..., which its own SelectiveAdam
    does not accept: visible Adam crashed at the first step there (R3 bench, 6 Dec 2026), while gsplat 1.5.3 (Kaggle)
    never passes it. Swap in a subclass that drops the argument; simple_trainer looks the name up when it builds."""
    import inspect
    sa = getattr(st, "SelectiveAdam", None)
    if sa is None or "fused" in inspect.signature(sa.__init__).parameters:
        return False

    class SelectiveAdamNoFused(sa):
        def __init__(self, *args, fused=None, **kw):  # noqa: ARG002
            super().__init__(*args, **kw)
    st.SelectiveAdam = SelectiveAdamNoFused
    return True


def install_init(st, path: str, cap: int) -> dict:
    """Wrap create_splats_with_optimizers so the parser's points gain the scan's (at most half the cap, so MCMC still
    has room to add splats where the scan has holes)."""
    import numpy as np
    z = np.load(path)
    pts, cols = np.asarray(z["points"], np.float32), np.asarray(z["colors"], np.uint8)
    keep = max(1, cap // 2)
    if len(pts) > keep:
        pick = np.random.default_rng(0).choice(len(pts), keep, replace=False)
        pts, cols = pts[pick], cols[pick]
    orig = st.create_splats_with_optimizers

    def create(parser, *args, **kw):
        parser.points = np.concatenate([np.asarray(parser.points, np.float32), pts])
        parser.points_rgb = np.concatenate([np.asarray(parser.points_rgb, np.uint8), cols])
        return orig(parser, *args, **kw)
    st.create_splats_with_optimizers = create
    return {"points": int(len(pts)), "file": os.path.basename(path)}


if __name__ == "__main__":
    raise SystemExit(main())
