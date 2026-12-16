# Ply on a teammate's GPU: context and experiments (16 Dec 2026)

This is the brief for a Claude session on a teammate's PC. Read all of it before running anything. Ricco owns the
project; the teammate is helping with experimental runs on his own GPU, the day before round 3 (17 Dec).

The aim is to find settings that beat today's numbers (held-out PSNR, SSIM, LPIPS, and fewer holes) on the
auditorium capture, and to report them back so the next big run can use them. Nothing you run here goes to the live
API, the cloud GPU account or Hugging Face.

## 1. What is running right now: do not touch it

- The all-in auditorium run is live on the cloud GPU account (job `e15077ee`, queued 13:33 IST). It is in the camera
  solve on a CPU box, then trains 60,000 steps and exports. It should finish around 18:00 to 19:30 IST.
- Do not pair this PC with the Ply API, run `plylocal worker`, `start.bat` without `-NoWorker`, `plyctl assign`, or
  anything that talks to the API or Modal. A paired PC only runs jobs assigned to it by name, so it can't take the
  live run, but pairing also needs the team's approval and its results would go to the API's storage bucket, which is
  full and refusing writes since 13:27 today.
- Everything below runs offline with `python -m plypipe run` and keeps its results on this PC.

## 2. The capture

| | |
|---|---|
| Camera | DJI Osmo Action 5 Pro, 4K, one clip `DJI_20261215153413_0134_D.MP4`, 34:18, 14.3 GB (HEVC, bt709) |
| Place | A college auditorium with a raked floor (about 1.8 m of rake over 10 rows), plus its entrance and corridors |
| 0:00 to 0:15 | Entrance, with the printed anchor sheet in view (ArUco 4x4 id 0) |
| 0:15 to 17:05 | Corridors and a lobby: white walls, ceiling-only and floor-only stretches, people walking past |
| 17:05 to 34:18 | The auditorium. No people seen. Low light; stage lights clip (2.6% of splats at the top of the range) |
| Anchor sheet | 17.3 cm on both edges (ruler, outer black border). It moved about 39 cm between 0:12 and 16:18 and was gone by 33:36: use only the 0:00 to 0:12 sightings. The pipeline's marker code keeps the placement with the most views |
| Camera height | Held at about 1.5 m (the LiDAR puts the median at about 1.49 m) |
| LiDAR (Scaniverse, iPhone) | `scan-154801.ply` entrance with the sheet; `scan-160005.ply` corridors and lobby (coarse); `scan-160207.ply` a low-ceiling strip with seat rows; `scan-160743.ply` the main seating bowl, 12.1 x 10.7 m (best fit: 1.6 cm median, 64% within 5 cm) |
| Scale | The LiDAR says the room is about 4.3% smaller than a 17.3 cm sheet makes it. The pipeline takes the final scale from the scan, and we keep it that way |

Get the video and the four scans from Ricco (a Google Drive folder). Drive is refusing full downloads of the shared
copies today ("Quota exceeded"). If you see that page, ask Ricco to share the folder with your Google account and use
Drive's "Make a copy" into your own Drive, then download your copy, or wait for the quota to reset (up to 24 h).
Never commit the video, the scans or any results to git.

## 3. What we already measured

All on the cloud GPU (an L40S, gsplat built from main) unless marked. The "test spans" are 0:00 to 0:15, 17:05 to
19:05 and 32:15 to 34:18 of the video (258 s, 493 frames, 560 after refill).

| Run | Result |
|---|---|
| Camera solve A/B, test spans | Incremental mapper: 560 of 560 placed, 0.537 px, marker 27 views at 0.32 px. GLOMAP with a focal prior: 549 placed, 0.553 px, marker 0.45 px, scale cues 6% apart. Incremental wins |
| GPU check: 10k steps, bilateral grid, scan seeds and depth, 3.7M cap | Viewer 27.75 dB, SSIM 0.932, holes 0.5%, brightness x1.06. Held-out 29.83 dB. Phone file 31.06 dB |
| Same with a 2M cap | Viewer 27.63 dB, holes 0.9%. The bigger cap halves the holes |
| Exposure fold test: the GPU check plus `--exposure-fold 2000` | Viewer 31.10 dB, SSIM 0.947, holes 0.16%, brightness x1.025. Held-out 29.81 dB, SSIM 0.935, LPIPS 0.175, colour-corrected 30.79. Phone file 29.30 to 31.46 dB. Export kept 77% of the splats |
| Corridors, solved on a laptop (incremental, ceiling and floor stretches cut) | 965 of 1,138 frames in one model from 0:13 to 17:02, 0.50 px. 7 position jumps between 0:31 and 3:46 (15 to 95 times the median step). 0:00 to 0:13 solved as a separate piece |
| Full run so far | 2,031 sharp frames kept (1.94 per second of used footage); matching took 34 min |

Things we learned the hard way today:

- The views-per-second quality gate counted skipped footage until commit `98a6a6b`; a "recapture" verdict on the
  precheck jobs is that bug, not the data.
- Growth rounds switch themselves off with `--bilateral-grid`, and holes were still low without them.
- Refill (re-cutting frames where the solve lost them) can't run on the cloud CPU solve box, because the video isn't
  sent there. On this PC the video is local, so refill works. That makes the solve here a useful comparison.

## 4. Rules

These come from Ricco and from past mistakes. Follow them on every run.

1. Settings are planned from the capture. Never pass `--max-frames`, and don't force a splat cap or frame rate from
   another project. Change one thing at a time, on purpose, and say why.
2. After every run, read `report.json` and check: kept frames per second at least 1.8, `antialiased` true, export
   kept at least 85% of the trained splats (or explain why not), and `plan.model.why` plausible.
3. Fix the frames before training. Look at the camera solve first, drop frames that are placed wrong (high
   reprojection error, jumps against their neighbours, disagreement with the LiDAR) and re-try the missing ones. Never
   force a frame in without checking it.
4. Test small first. Run the short baseline before any long run, and watch a long run every minute. Stop it as soon
   as something is wrong. GPU hours are scarce.
5. Keep the DJI lens model. The pipeline reads the encoder tag and picks OPENCV; don't override `--camera-model`.
6. Only commercially usable tools and weights. Not allowed: LingBot-Map 2.0, Pi3/Pi3X weights, Depth Anything 3
   Large/Giant/Nested, Difix, FLUX.2 dev/klein 9B, Qwen-Image 2.1, MILo, PGSR, SuperPoint weights, LaMa. Learned 3D
   models may only propose camera poses; no model geometry goes into a twin. No AI fill (`r3-genfill`) for round 3.
7. ScanNet++ is for evaluation only.
8. No secrets in git, chat or docs: no API keys, invite codes, tokens or Drive links. Don't push to `main` and don't
   open pull requests unless Ricco asks.

## 5. Setup on this PC

Windows 11 with an NVIDIA GPU (Turing or newer, 4 GB or more), or plain Ubuntu. The full guide is `docs/LOCAL.md`;
the short version:

```bash
# inside WSL 2 Ubuntu 24.04 (or Ubuntu)
git clone https://github.com/Ricco-Mallick/ply.git ~/ply && cd ~/ply
git checkout fix/marker-sightings          # today's fixes: marker, scan registration, frames gate, refill, early score
sudo bash pipeline/local/install_local.sh system
bash pipeline/local/install_local.sh       # 20 to 40 min once; ends with a GPU smoke test
source ~/.ply/env.sh
plylocal doctor                            # GPU, VRAM, RAM, disk, and the plan's ceilings on this machine
```

On Windows you can instead run `start.bat -NoWorker`, which does the same install. If it shows a pairing code, ignore
it (section 1).

This PC trains with gsplat 1.5.3; the cloud uses gsplat built from main, on a 48 GB card. The device profile also
holds the plan inside this GPU's memory, so the splat cap may be lower here. Compare every experiment with a
baseline run on this PC, never with the cloud numbers directly.

## 6. Inputs

Make one folder per footage selection with the video and a `capture.json` (the pipeline reads `clips[].exclude`,
seconds of footage to skip). Put the video in `~/clips/` once and hard-link it into each folder, which costs no space:
`ln ~/clips/DJI_20261215153413_0134_D.MP4 ~/ply-in/test/`. Keep everything on the Linux disk, not under `/mnt/c`
(slow through WSL).

Test spans (`~/ply-in/test/capture.json`):

```json
{"version": 1, "name": "auditorium test spans", "clips": [{"file": "DJI_20261215153413_0134_D.MP4", "source": "upload", "exclude": [[15, 1025], [1145, 1935]]}]}
```

Whole auditorium and entrance (`~/ply-in/auditorium/capture.json`), what the live run uses:

```json
{"version": 1, "name": "auditorium full", "clips": [{"file": "DJI_20261215153413_0134_D.MP4", "source": "upload", "exclude": [[15, 1025]]}]}
```

Corridors with the ceiling-only and floor-only stretches cut (`~/ply-in/corridors/capture.json`):

```json
{"version": 1, "name": "corridors", "clips": [{"file": "DJI_20261215153413_0134_D.MP4", "source": "upload", "exclude": [[168, 197], [650, 775], [780, 875], [1030, 2058]]}]}
```

Put the scans in `~/scans/`.

## 7. The baseline

Run the pipeline directly, not through `plylocal run`: that one copies the input folder (14 GB) for every new job
name and wants about 6 times the clips' size free. Jobs go under `~/ply-work/jobs/` so `plylocal status <name>`
still reads them. The live run's flags, at the exposure fold test's length:

```bash
source ~/.ply/env.sh && cd ~/ply/pipeline
$PLY_PY -m plypipe run ~/ply-in/test --out ~/ply-work/jobs/base-10k --preset high --iterations 10000 \
  --features sift --mapper incremental --height-cam 1.5 \
  --bilateral-grid --exposure-fold 2000 --holdout 30 \
  --scan ~/scans/scan-160743.ply --marker-size 0.173
plylocal status base-10k
```

A stopped run resumes when you run the same command again: finished stages are kept.

What each flag is for:

| Flag | Why |
|---|---|
| `--preset high` | The plan sizes steps and splats from the capture; `--iterations` only shortens this test |
| `--features sift --mapper incremental` | Won the solve A/B. ALIKED needs an ONNX build of pycolmap and falls back to SIFT anyway |
| `--height-cam 1.5` | A starting scale only; the sheet and the scan replace it |
| `--bilateral-grid --exposure-fold 2000` | Per-photo exposure while training, then folded into the splats so the viewer matches the photos: +3.35 dB in the viewer |
| `--holdout 30` | Every 30th view is held out and scored; same views on every run of the same footage. Runs of 6,000 steps or more are also scored a third of the way in |
| `--scan ... --marker-size 0.173` | LiDAR depth and starting points; the sheet's measured size |

Defaults kept on purpose: planned frame rate and resolution, 4 candidates per kept frame (sharpest wins), people
masks, refill (3 rounds, 30 min), loop detection, merging split pieces onto the scan, antialiasing, floor fill, the
phone file's 3,000-step fine-tune, labels.

To try a training-only change without solving again, copy the finished job and re-run from training:

```bash
cp -a ~/ply-work/jobs/base-10k ~/ply-work/jobs/exp-name
$PLY_PY -m plypipe run ~/ply-in/test --out ~/ply-work/jobs/exp-name <same flags plus the change> --force train
```

For an export-only change (`--fill-walls`, `--fill-ceiling`), use `--force export` instead.

Flags that change frames or the solve (`--long-side`, `--fps`, `--features`, `--mapper`, people masks) need a fresh
run.

## 8. Experiments, most useful first

Change one thing against the baseline. Read the numbers from `report.json` (`quality.metrics.viewer` and
`quality.metrics.heldOut`) and from `plylocal status`.

| # | Change | Question | Watch |
|---|---|---|---|
| 1 | No `--iterations` (the plan's length, 40,000 steps here) | How much does full-length training add over 10k? This predicts the live run's ceiling | Viewer and held-out PSNR, LPIPS, time |
| 2 | `--long-side 2160` (the plan picks about 1728) | Does more resolution lower LPIPS and raise PSNR on 4K footage? | VRAM, time; needs a fresh run |
| 3 | `--cap-max` 1.5x the plan's cap | Fewer holes? The 2M to 3.7M step halved them | Holes %, export kept share |
| 4 | `--fill-walls`, then `--fill-ceiling` (export only) | Do they close wall and ceiling gaps without clouding over good surface? | Holes %, look at renders |
| 5 | `--pose-opt` | Sharper detail from refined poses? | Held-out PSNR and LPIPS |
| 6 | `--exposure-affine --exposure-fold 2000` instead of the grid | Ricco's 14 Nov pick was the affine model; does it match the grid here? | Viewer PSNR, brightness |
| 7 | `--plane-seed` | Do wall and ceiling seeds help the low-texture surfaces? | Holes, held-out PSNR |
| 8 | Corridors: `$PLY_PY -m plypipe run ~/ply-in/corridors --out ~/ply-work/jobs/corr-sift --until align --features sift --mapper incremental --height-cam 1.5 --scan ~/scans/scan-160005.ply` then the same with `--features aliked-lg` | Does ALIKED + LightGlue (GPU) place more corridor frames with fewer jumps? The corridors become a separate splat joined to the auditorium at the doorway, so a clean solve here matters | Placed frames, pieces, jumps, reprojection error |
| 9 | Refill counts on the test spans and the corridors | How many frames does refill add and re-place when the video is present? | `report.json` sfm section |

If one wins clearly (half a dB or more held-out, or holes down by a third), run it once more to make sure it isn't
noise before reporting it as a win.

## 9. Reporting back

- Work on a branch named `exp/<pc>-<topic>` cut from `fix/marker-sightings`.
- Write `docs/experiments/2026-12-16-<pc>.md`: the GPU, then one row per run with the flags changed, steps, splats
  out, viewer PSNR, SSIM, holes, held-out PSNR, SSIM, LPIPS, time, and one line on what it shows. Keep the runs that
  lost too.
- Commit only that file (and code fixes if you made any, with tests), then push the branch. Don't open a pull
  request or commit to `main`.
- Tell the teammate the one or two flags worth adding to the next big run, with the numbers.

## 10. Where to read more

`docs/LOCAL.md` (worker PCs), `pipeline/README.md` (the CLI), `docs/PROCESSING.md` (how settings are planned),
`docs/MISTAKES.md` (what went wrong before and why), `docs/EXPERIMENTS.md` (past results),
`docs/FINDINGS-2026-12-14.md` (wall holes on the classroom).
