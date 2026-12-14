# Classroom bench, 14 Dec 2026

Test C (job 6efa6bd0, classroom block, 1,447 DJI frames) retrained from its saved solve on the `ply-eval` Modal app
(L40S), branch feat/lf-classroom-bench. Variants live in plypipe/evalrun.py (scenario `classroom`). Data on the
`ply-bench` Volume: classroom/6efa/job (solve), classroom/eval/{c0,c0x,lf1,lf2}.

- c0x: test C's own trained model (Kaggle, 20k steps, 2M cap), exported again with today's export code. No training.
- lf1: same settings with a 3M splat cap and 30k steps.
- lf2: lf1 plus --opacity-reg 0.002.

## Scores

| | c0x | lf1 | lf2 |
|---|---|---|---|
| splats trained / shipped | 2.0M / 1.57M | 3.0M / 2.26M | 3.0M / 2.44M |
| shipped desktop file, PSNR / SSIM | 22.68 / 0.843 | 22.44 / 0.863 | 22.61 / 0.864 |
| shipped phone file, PSNR / SSIM | 22.13 / 0.835 | 22.43 / 0.849 | 22.34 / 0.845 |
| brightness, desktop (1.0 is exact) | 1.034 | 1.016 | 0.977 |
| held-out, raw PSNR / SSIM / LPIPS (49 views) | see below | 22.27 / 0.851 / 0.281 | 22.32 / 0.852 / 0.277 |
| held-out, colour-corrected PSNR / SSIM / LPIPS | see below | 24.99 / 0.852 / 0.264 | 25.03 / 0.853 / 0.260 |
| scene.spz | 43.8 MB | 70.0 MB | 71.8 MB |
| run | 10.1 min, $0.43 | 38.5 min, $1.66 | 33.2 min, $1.43 |

The "shipped" rows compare like with like: they score the files people load, all made by the same export code, on the
same 12 held-out views.
Test C's own held-out score (23.45 / 0.851 / 0.311) came from the Kaggle resume. Since 2 Nov every standard run with
hold-out views also records colour-corrected scores (train_launcher), and test C's report has none, so that run did
not go through the standard launcher. Its three numbers are left out of the comparison.

## Wall holes

plypipe.wallholes (branch diag/wall-holes), view-based over 40 frames, the same 15 faces as the morning diagnosis.

| hole area, m2 | live scene.spz | c0x | lf1 | lf2 |
|---|---|---|---|---|
| room walls (171 m2 sampled) | 23.08 | 15.30 | 9.90 | 12.05 |
| w00, poorly filmed | 13.89 | 13.68 | 8.37 | 10.59 |
| w03 | 5.34 | 0.53 | 0.85 | 0.57 |
| w07 | 3.36 | 0.67 | 0.48 | 0.59 |
| w09, barely visited side | 6.73 | 6.69 | 0.39 | 1.44 |
| arches and open walls | 2.56 | 2.52 | 1.69 | 2.02 |
| all walls | 32.4 | 24.5 | 12.0 | 15.5 |

- Exporting test C again removes the 7.8 m2 of holes the 0.59 m size cut made on w03 and w07. The live files came
  from an older export.
- The bigger budget halves the holes of c0x, most of it on the two poorly filmed walls.
- On sharpness the picture is mixed: SSIM is up about 0.02 on both files, PSNR is down 0.24 dB on desktop and up
  0.30 dB on the phone file. Colour is closer to exact (brightness 1.016 against 1.034).
- One run each: no sign that the opacity penalty (lf2) helps, and it leaves more holes than lf1.
- The cause split is valid for c0x only, because lf1 and lf2 are different splats from the model the tool compares with.

## LichtFeld Studio candidates

LichtFeld is GPL-3.0, so only ideas were used, through gsplat (Apache-2.0) or Ply's own code.

| idea | verdict | why |
|---|---|---|
| MCMC with a bigger splat budget and more steps | tested (lf1, lf2) | already flags (--cap-max, --iterations): halves the wall holes, SSIM up, desktop file 60% bigger |
| bilateral grid | already in Ply | --bilateral-grid, on in test C |
| PPISP | not run | Ply already has a --ppisp switch; an A/B against the bilateral grid is one more paid run (about $1.70) that was not in the approved bench |
| 3DGUT (with_ut) for lens distortion | skipped | Ply trains on undistorted frames (DJI lens correction, COLMAP undistorter), so distortion is already handled; gsplat's trainer passes distortion only for NCore cameras and its COLMAP loader always undistorts |
| rolling shutter | skipped | the rasterizer takes per-frame end poses (viewmats_rs) but neither gsplat's trainer nor Ply's solve provides them; needs new solve and training code, not doable by Thursday |
| depth or LiDAR priors, dn-splatter style | skipped | the MoGe-2 weights licence is unverified and learned 3D models are for pose init only (licence notes); the classroom block has no LiDAR |
| flat init, screen-share penalty, error-map growth, opacity decay | skipped | outside the narrowed scope; each is new training code to validate on GPU before Thursday |

## Camera solve

COLMAP is BSD; AliceVision and OpenMVG are MPL-2.0; OpenMVS and ODM are AGPL (ideas only, no code).

| tool | idea | verdict |
|---|---|---|
| COLMAP global mapper (GLOMAP) | rotation and translation averaging instead of adding frames one by one | already in Ply (--mapper global, with an incremental fallback); tested on test C below |
| AliceVision Meshroom | keyframes first, then localise the rest; local bundle adjustment | covered by Ply's keyframes and hierarchical mappers |
| OpenMVG | global SfM | superseded by GLOMAP, which Ply has |
| OpenMVS | dense reconstruction and meshing | not part of the camera solve; Ply runs it separately for meshes |
| ODM | hybrid bundle adjustment, split and merge for big sites | covered by the hierarchical mapper |
| ODM | rolling-shutter correction in the solve | skipped: needs a per-frame readout model, not doable by Thursday |

### Global mapper on test C (local CPU, free)

Features and matches rebuilt the way the sfm stage does for a long video: SIFT at 1600 px, sequential overlap 20,
retrieval loop closure every 3rd frame with 50 look-alikes. 32,719 pairs matched, 16,414 verified. Then
pycolmap.global_mapping on 8 threads, no CUDA.

| | incremental (test C on Modal) | global (laptop CPU) |
|---|---|---|
| mapper time | 9,342 s (2.6 h) | 2,732 s (46 min) |
| frames placed | 1,447 | 1,446 |
| unanchored, spikes, path jumps | 0, 0, 0 | 0, 0, 0 (passes the fallback checks) |
| camera centres against incremental | | median 0.8 cm, p95 1.6 cm, RMSE 4.1 cm |
| frames more than 2 cm apart | | 15: frames 0 to 10 at the very start (0.5 to 0.8 m for 0 to 5) and 001372 |
| peak memory | | 6.2 GB |

This run was easier than a real job: it used the undistorted frames with the solved PINHOLE intrinsics as a fixed
starting camera, where a real `--mapper global` run starts from raw frames with a focal prior only. So the 46 min and
the pass are optimistic. Long ordered videos skip the global mapper by default because it failed all five chapel
solves (21 to 83 path jumps). Test C passes and the chapel fails, one scene each way, so the default stays. Per job,
`--mapper global` would have saved about 2 h on test C (about $2.90 on L4, $5 on L40S); a failed try costs about 30
to 45 min before the fallback. Which solve has the first ten frames right is not known: the camera had barely moved.
