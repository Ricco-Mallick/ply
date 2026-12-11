# Processing settings: measured, not fixed

Every capture is different. A 30 s scan of a store room and an 8 min walk of a floor need different
frame rates, different working resolutions and different gaussian budgets. `plypipe` therefore plans
each run from the input itself; there is no house number to remember, and no preset to copy from
another product.

The plan is written to `<out>/plan.json` before the stage that uses it, and summarised in `report.json`,
so a finished job can always be audited: what was decided, from what measurement, and why.

| Measured | Sets | Rule |
|---|---|---|
| Clip duration and count (ffprobe) | kept frames per second | one frame per ~0.46 s of walking, scaled by how fast the operator actually moved. **No frame budget**: a long walk keeps the same views per second as a short one. Blurry frames are still dropped (sharpest of each window) |
| Motion samples from `capture.json` (flow %/s, turn °/s, 80th percentile) | the same rate | slow walk 0.7×, normal 1.0×, fast 1.6× |
| Source pixels (long side) | working resolution | 45 % of the source, snapped to 16 px, kept within 1280–2048 |
| Each clip's tags (encoder, metadata tracks), then its file name | the lens model the camera solve starts from | OPENCV when any clip comes from a wide action camera (DJI Osmo Action, GoPro), SIMPLE_RADIAL otherwise (`plypipe.lens`). The frames stage records it as `frames.lens`, and `sfm.cameraModel` says what the solve used |
| Solved bounding box + shell ceiling | where training **starts** (MCMC) | ~4,200 gaussians per m² of wall + floor + ceiling surface, or ~2,400 per view-megapixel if smaller. A starting estimate, **not a ceiling** |
| Held-out views after each round | the final splat count | growth rounds (`plypipe.growth`): 1.5× the splats from the best model while held-out dB rises ≥ 0.15 with LPIPS no worse, or soft patches drop ≥ 15 %. Otherwise stop and ship the best. The only bound is the GPU's memory, and the report says when a twin wanted more (`train.growth.needsBiggerGpu`) |
| Per-tile error on held-out views + splats and cameras per floor cell | where the twin is uneven | soft patches (tiles 4 dB under their view, people masked) and density per 0.5 m cell. Under-dense where it was well filmed means grow; under-filmed means film that spot again (`train.density.underFilmedAt`) |
| The machine (`plypipe.device`) | packed mode, loader workers, people-mask model | small cards get packed rasterisation and YOLO masks instead of SAM 3; frames are never reduced for a small card |
| Views that registered | training steps | ~50 steps per view, 18k–55k, scaled by the preset |
| The trained PLY itself | export thresholds | opacity and scale filters are probed against the model; a filter that would keep less than 85 % of what training fitted is loosened until it does |

The three presets (`quick`, `standard`, `high`) are multipliers on that plan, not separate settings:
`quick` trains ~35 % of the steps with half the gaussians, `high` trains ~25 % more with 15 % more
gaussians. Explicit flags (`--fps`, `--long-side`, `--iterations`, `--cap-max`, `--min-opacity`, `--camera-model`) still
win over the plan when someone needs to force something for an experiment.

## Why these rules

Two runs of the same classroom are the reference point. A commercial service (aHolo) delivered a
visibly sharper twin from the same room with **973 views at 1024 px, 692k gaussians, 32 minutes**.
Ply's run used **542 views at 1600 px, 4M trained down to 1.35M at export, 3.4 hours** and looked
softer. More pixels, more gaussians and six times the compute produced a worse result.

What that ruled out and ruled in:

- **Not resolution.** 1024 px keyframes beat 1600 px frames. Pixels are cheap to add and do not
  rescue a soft fit.
- **Not gaussian count.** 692k beat 1.35M. Spending budget on gaussians that export later deletes is
  the same as not spending it.
- **Views per metre.** 2.6 poses/s against 1.1/s. Each gaussian has to cover less surface when the
  room was photographed more often.
- **Fitting, not filtering.** Training to a 4M cap and deleting 66 % at export leaves the survivors,
  usually long and translucent. Training to the size that will ship lets MCMC relocate instead of
  accumulate.

## Checklist after a real run

Read `report.json` (or `/v1/jobs/<id>`), not the UI:

- `frames.kept / frames.clips[].durationSec` at or above `quality.metrics.viewsFloor` (80 % of the planned rate), and no
  `frame cap` warning in the log.
- `train.antialiased` is `true`.
- `sfm.cameraModel` is `OPENCV` for DJI or GoPro footage.
- `export.gaussiansOut / export.gaussiansIn` ≥ 0.85, and `exportFilters.why` is not the last-resort
  opacity-only branch.
- `plan.model.why` matches the room (surface area within a couple of m² of a tape measure).

## The gate: what a run must pass before anyone sees it

`plypipe/verify.py` reads `report.json` at the end of every run, on the GPU worker and locally, and the
worker refuses to publish a twin that fails it. The thresholds are the ones the chapel broke:

| Check | Fail | Warn |
|---|---|---|
| views per second of footage | below 80 % of the planned rate, within 1.2–1.8 (1.8 without `plan.json`) | below 90 % of it (2.1 without a plan) |
| floater pass recorded (`export.floaterClean`) | missing | — |
| share of trained splats kept by export | below 0.5 | below 0.85 |
| twin size | below 3 MB | — |
| registered frames | — | below 90% |
| antialiasing | — | off |
| splats at the top of the colour range | — | above 2% |

A failed run is stopped before upload, so the status page says why instead of linking to a twin nobody
would accept. Run it by hand on any finished job:

```bash
python -m plypipe.verify work/my-room/report.json
```

Two of those checks exist because a stage used to skip itself silently:

- **Floaters** are removed by `plypipe/clean.py`, a numpy pass over the exported PLY. The old `-F`
  filter needed WebGPU, and a container without an adapter skipped it without failing. The numpy pass
  either runs or the stage errors.
- **Colour** is not corrected at export, because a per-splat tweak there changes hue per view. The
  viewer carries a display gain instead (`[` dimmer, `]` brighter, `\` reset, persisted per browser),
  which is where a tone curve belongs.

## Don'ts

- Don't pass `--max-frames` to make a run faster. It silently lowers the kept rate (the classroom ran
  at 1.1 frames/s because of one) and no amount of training recovers the missing views. The stage now
  logs a warning when a cap lowers the rate.
- Don't force `--cap-max` (it turns growth's starting point into a fixed number). Let the growth rounds find the count:
  each round has to beat the last on views it never trained on, so floaters from too many splats get measured
  and the round is dropped. `--no-growth` trains once at the start estimate, for A/B runs only.
- Don't trust an export filter that was never measured. `PLY_EXPORT_PROBES=0` made a 4M model export
  as 1.35M with no check; probes are on by default.
- Don't compare renders at different exposures and call it quality. Compare a fixed pose, or compare
  `report.json`.
- Don't edit a finished splat by hand. Every hand edit so far produced a worse file than the pipeline
  did: colour changes that ignore the higher-order SH shift hue per view. If a post-process is needed,
  it goes in `plypipe/` with a test, so the next run benefits too.

## Restore points and stopping

Training autosaves a restore point every `PLY_AUTOSAVE_MIN` minutes (default 10) and saves on a stop
(Ctrl+C, a closed window, SIGTERM from the cloud). Running the same job again continues at the exact
step. The cloud worker uploads the restore point (`PLY_RESTORE_UPLOAD_MIN`, default 15). On a stop it
requeues the job as paused, and the next worker continues it; a job paused more than 8 times fails
instead of looping. Growth rounds have their own restore points and a `growth.json` record.

## The camera solve keeps its progress

The sfm stage is the long CPU part of a run, so a crash, a stage limit or a stop no longer starts it again
from frame 0 (`plypipe/sfm_resume.py`):

- **Features and matches** stay in `colmap/database.db` when the next run uses the same settings
  (`colmap/signature.json`). An extraction or matching that stopped part-way carries on, because COLMAP skips
  frames and pairs it already has.
- **The incremental solve** saves its largest model to `colmap/progress/<tag>/` every `PLY_SFM_SNAPSHOT_S`
  seconds (default 60). A stop signal saves at the next solved frame and exits 75. The next run reports
  "carrying on the camera solve from its last save: N of M frames". A finished solve (global and
  hierarchical included) is kept and not redone if a later step fails. `PLY_SFM_FRESH=1` forces a fresh solve.
- **The worker** stops sfm with SIGTERM first, like training. After a crash during mapping it retries with
  the incremental mapper on the same matches, and only switches to SIFT if the crash came earlier. It uploads
  the stopped solve (frames + colmap, up to `PLY_SFM_CKPT_MAX_MB`, default 3000) so a requeued job carries on.

## Refill: going back to the video where frames failed

After the first solve, every run of unregistered frames inside a clip gets cut again from the video
(`plypipe/refill.py`). Each run is cut between the solved frame before it and the solved frame after it,
at 2x, 4x and then 8x the kept rate over three rounds. It goes through the frames stage's own size, rotation
and tone-map filters, gets people masks, and is matched with its neighbours. The incremental mapper then
extends the model that already exists. Frames that still fail are deleted. Frames that solve are named
`<original>_<ms>.jpg`, which keeps name order equal to time order, and are added to `frames_index.json`.
A clip that never joined the model is left alone: it needs overlap at capture time.

Flags: `--no-refill`, `--refill-rounds` (3), `--refill-max-min` (30). `report.json → sfm.refill` records
before/after/kept and each round.

The time limit covers all of refill, not just the start of each round. Before 10 Dec 2026 it was read only between
rounds, so one round could run for hours (the office, 1 Dec: round 2 took 2.6 h against a 30-minute limit). Now:

- no round starts with less than a minute left;
- cutting stops between gaps once the time is up;
- people masking is sized before it starts: it takes only the frames that fit in half the time left, at the speed
  the first masking pass measured (the cut frames it can't mask are deleted, never solved unmasked);
- the round's solve gets COLMAP's own runtime cap set to the time left, but at least a minute, because its frames
  are already cut and matched. COLMAP stops between two frames when the cap is reached and skips the closing
  whole-model adjustment, so a round overruns by at most one adjustment already under way;
- the seconds spent are saved in `colmap/progress/refill-budget.json`, so a paused and resumed job carries on with
  what it had left (`PLY_SFM_FRESH=1` starts over).

`sfm.refill` then has `limitS`, `spentS`, `stopped` and `timeLimited` (which steps the limit cut short: `rounds`, `cut`,
`masks`, `solve`), `notMasked`, and per round `solveCapS` and `solveCapped`. For a Day-1 first pass, `--refill-max-min 0`
skips refill and a later full run fills the gaps. On the synthetic blurred-turn test, 25 of 30 frames solved first. Refill
then added 22 sharp frames across the smeared stretch, all registered, with 0 path jumps and one camera.
Refill needs the clips and ffmpeg on the machine, so a CPU solve box without the clips skips it with a warning.
