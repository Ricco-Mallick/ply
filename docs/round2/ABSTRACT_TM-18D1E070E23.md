# Ply: walk a building once, get a map of its inside

Namma Space Round 2 · Technical Abstract · Team TM-18D1E070E23 · Ply

## Page 1: Overview, architecture and data

| Team ID | TM-18D1E070E23 |
|---|---|
| Team name | Ply |

| Member | College | Current year and programme | Role |
|---|---|---|---|
| Ricco Marcelino (Mallick) (team lead) | St. Xavier's College (Autonomous), Mumbai, Fort | 1st year (FY), B.Sc. Information Technology | capture, pipeline, web app |
| Tanishq Solanki | St. Xavier's College (Autonomous), Mumbai, Fort | 1st year (FY), B.Sc. Information Technology | team member |

**Summary.** We turn one handheld walk through a building into a 3D twin that opens in a browser. This round covers a
block of 2 classrooms and a corridor (about 62 m² of walkable floor) filmed on 28 November, and an office where the video is fused with
a laser scan of the same room. In the browser you walk with WASD and the mouse, see where you are on a minimap, click a
place to read what it is, search for a place by name, and follow a walking route that goes around desks and through
doorways, never through a wall. Approach: **hybrid**. A Gaussian splat gives the photoreal view, and a 10 cm occupancy
grid built from the same solve gives the walkable floor that routing runs on. Hardware: one handheld camera (DJI Osmo Action 5 Pro); processing
on free cloud GPUs (Kaggle T4, AI Kosh) and Modal's free monthly credit.

**Architecture.**

```
 1 Capture        2 Frames          3 Camera solve       4 Align + floor        5 Splat             6 Places + nav        7 Web app
 handheld walk -> sharpest frame -> COLMAP 4.2 SIFT,  -> gravity, floor, scale -> gsplat, MCMC  -> SAM 3 places,      -> three.js + Spark,
 one clip/room    per window        sequential + loops   [laser scan fit]         training           occupancy grid, A*    search, minimap
 own SOP          own code          resume + refill:     own code                 own trainer config  own code              own code
                                    own code             scan merge: own code     + SSIM fallback
```

*Fig. 1. Each box names the open-source tool it runs and what we wrote around it. Page 5 lists every file.*

**Data.** Captured by our team in our own college. Classrooms: 9 clips, 11 min of 4K video on a
DJI Osmo Action 5 Pro on 28 November 2026. Office: 17 iPhone clips plus a laser scan of the same room, both captured by
Ricco Marcelino (Mallick) on 26 November 2026 at Scaneera Digital's office, with their permission, using a Leica laser scanner
lent by them. The office was refilmed on 30 November with the DJI (3 clips) so its rooms connect; that twin was still
processing at submission and appears at the office link in `links.txt` when done. The office twin is built from the video; the scan only corrects its geometry and scale. Every file is in `raw_capture/` with a row in `capture_log.csv`. No public dataset, pre-trained scene,
third-party capture or AI-generated geometry is used anywhere in what we submit.

<!-- page -->

## Page 2: Data capture SOP

Written so a different person following only this page produces the same capture.

| Item | What we do |
|---|---|
| **Device** | DJI Osmo Action 5 Pro, standard lens, built-in stabilisation on. Office video: iPhone, main 1× lens. No LiDAR or IMU is required; the office laser scan (Leica, lent by Scaneera Digital, operated by us) is optional extra geometry. |
| **Camera settings** | Video, 3840 × 2160 (the first short clip 1920 × 1080), auto exposure with +0.7 EV compensation and autofocus (locking both is better; see the SOP), SDR (HDR off; HLG clips are tone-mapped by the pipeline if it was on), landscape. |
| **Lighting** | Daytime with all room lights on. Blinds half-closed against direct sun. Do not film into a window for more than a second; mirrors and glass are walked past, not faced. |
| **Movement, angle, distance** | Walk at a slow step (about 0.5 m/s) with the camera at chest height (1.3 to 1.5 m), tilted 10 to 15° down, at least 1 m from walls. Turn on the spot slowly: about 30° per second at most. Consecutive frames overlap by well over half. |
| **Corner coverage** | Each room: one loop along the walls with the camera pointed slightly inward, then a slow pan across each corner from about 1.5 m away, then one pass through the middle. |
| **Capture sequence** | Rooms in walking order. Cross every doorway on camera without stopping, filming into the next room before turning, so neighbouring rooms share frames. One clip per room or corridor, named `R<nn>_<floor>_<Room>` (GF, FF, SF for ground, first, second floor). |
| **Floor plan** | None. Scale comes from the camera height; the office laser scan is the check. |
| **Quality checks on the spot** | No people walking through; if someone does, they are masked out later. Re-film a room if a clip is blurred for more than 2 s or a doorway was crossed off camera. |

![Frames from the raw classroom clips: classroom one, a ceiling pan, classroom two, a doorway crossing](capture-examples.jpg)

*Fig. 2. Frames from the raw clips: classroom one, a ceiling and corner pan, classroom two, a doorway crossing.*

<!-- page -->

## Page 3: Reconstruction pipeline, places and navigation

1. **Frames.** The video is decoded at 4× the kept rate and the sharpest frame of each window is kept (variance of the
   Laplacian). The kept rate follows how fast the operator moved: 2.17 frames/s here, 1,447 frames at
   1728 px from 9 clips.
2. **Camera solve.** COLMAP 4.2.1: SIFT features, sequential matching with vocabulary-tree loop detection (every
   3rd frame looks for look-alikes elsewhere), incremental mapper for ordered video. 1,447 of 1,447
   frames get a camera, 0.56 px mean reprojection error. The solve saves itself every minute and resumes after a crash
   instead of starting again; frames that fail are re-cut from the video at a higher rate and solved into the same
   model ("refill").
3. **Align, scale and floor.** Gravity and the floor plane are fitted to the solved points, walls are turned to the
   axes, and metric scale comes from the median camera height (1.45 m). Office: the video is then registered onto the
   laser scan (yaw and scale search, trimmed ICP, gated on median error under 5 cm); 7 separate pieces of the solve
   are each placed on the scan and merged into one model.
4. **Visual model.** gsplat with MCMC densification and antialiasing and an optimiser that only updates splats the camera can see (gsplat's visible Adam), 20,000
   steps for the classrooms and 6,000 for the office, the office with a depth loss
   against the scan. Floaters are removed at export by opacity and a room crop; output a 51 MB SPZ (1.88 M splats) plus a smaller
   phone file.
5. **Walkable floor.** A 10 cm occupancy grid from the solve's points plus a depth render of the trained splat: a cell
   is free if floor is seen there and nothing between 10 cm and 1.8 m stands on it. Unknown cells count as blocked.
6. **Places (POIs).** SAM 3 runs on 112 frames with indoor prompts (door, whiteboard, desk, chair, …); each mask is
   lifted to 3D through the solve's 2D-3D matches and merged across views into one place with a class, a position, a
   box and a confidence. 286 places in the classrooms, stored in `places.json` next to the scene.
7. **Search and routes.** Search is a fuzzy filter over the place list in the browser (`Ctrl`+`K`); no server call.
   Picking a result plans an A* route on the 10 cm grid for a walker 44 cm wide, draws it on the floor and on the
   minimap, and "Take me there" walks it; leaving the route replans from where you stand.
8. **Web app.** three.js with the Spark splat renderer, WASD + pointer-lock mouse, collision against the occupancy grid,
   a minimap cut from a top view of the twin with a live position arrow, click a place to see its label. Hosted on
   GitHub Pages at ricco.codes/ply; scenes are served from our own API (Cloudflare Worker) and storage.

<!-- page -->

## Page 4: Results, limitations and third-party tools

| Metric | Classrooms | Office + scan | How measured |
|---|---|---|---|
| Coverage | 2 classrooms + corridor, 62 m² walkable | 1 office, 16 m² walkable | occupancy grid, walkable cells |
| Frames with a camera | 1,447 / 1,447 | 691 / 1,165 (after the scan merge) | `report.json` sfm.registered |
| Reprojection error | 0.56 px | 0.70 px | COLMAP mean |
| Fit to laser scan | n/a | 1.9 cm median, 65 % within 5 cm | scan.registration |
| Image quality | 23.4 dB PSNR, SSIM 0.85 | 17.5 dB, SSIM 0.69 | every 30th frame held out of training |
| Processing time | 3.9 h (solve 2.6 h, places 16 min, training 49 min) | 2.8 h | stage timers, Kaggle T4 / Modal L40S |
| Twin size | 51 MB, phone 18 MB | 31 MB, phone 18 MB | SPZ files |
| Web load and FPS | explorable in 16 s, 32 fps | | Chrome 158, laptop with Intel UHD 620 (i5-8350U, 8 GB), 1366 × 649, repeat visit |
| Routing | "Blackboard 2": 18.4 m route from classroom A through the doorway into classroom B, 0 wall crossings | | live site, Ctrl+K search; shown in the video |

**Limitations.** Clips filmed apart from each other (the office ceiling and floor were filmed as separate clips) do not
join through the video alone; the laser scan is what joins them. Glass and the whiteboard's reflections are soft.
In the classrooms, clips 0084 to 0087 were filmed too fast (11 to 27 % of their frames blurred) and 57 half-metre floor
cells were barely filmed, so parts of the corridor and the back of the second classroom stay thin. The office twin
shown is the 26 November capture; its clips did not connect well, which is why it was refilmed. Training needs a GPU (a free Kaggle T4 is enough).

**Compute budget.** The organisers were not able to provide GPU credits for this round, so both twins were built on
whatever we could get for free or pay for ourselves: Kaggle's free T4s, a shared A100 slice on AI Kosh, and about
$80 of Modal's free monthly credit (no money spent). That is why the visual quality is below what this pipeline can do. The classroom
splat got 20,000 training steps on one free T4, where a building this size would normally get 30,000 or more at full
resolution, so fine detail is soft and some surfaces blur up close. Switching the optimiser to visible Adam (only
splats in view are updated) took the same data from 20.1 dB to 23.4 dB. The camera solve, the floor, the places and the routes are not
affected: they come out the same on any hardware. With a proper GPU budget the same code would train longer and at
full resolution, and the twins would look much sharper.

**Third-party tools and licences.** Every one allows commercial use.

| Tool | Version | Purpose | Licence | Commercial use |
|---|---|---|---|---|
| COLMAP (pycolmap) | 4.2.1 | camera solve | BSD-3-Clause | yes |
| gsplat | 1.5.3 / 1.6.0 | splat training | Apache-2.0 | yes |
| PyTorch | 2.4 / 2.11 | training runtime | BSD-3-Clause | yes |
| SAM 3 (Meta) | facebook/sam3 | place detection | SAM License | yes |
| Hugging Face transformers | 5.19 | runs SAM 3 | Apache-2.0 | yes |
| OpenCV | 4.x / 5.0 | frames, sharpness | Apache-2.0 | yes |
| FFmpeg | 6.x | decoding | LGPL-2.1+ | yes |
| three.js | 0.186.1 | rendering | MIT | yes |
| Spark (World Labs) | 2.3.1 | splat renderer | MIT | yes |
| splat-transform (PlayCanvas) | 3.10 | SPZ export | MIT | yes |
| Ultralytics YOLO11 / YOLOE (optional; people masks on small local GPUs only, not used for these twins) | 8.x | people masks | AGPL-3.0 | yes, under AGPL terms |
| Kaggle, Modal, AI Kosh, Cloudflare, Hugging Face, GitHub Pages | n/a | compute, API, storage, hosting | commercial terms of service | yes |

<!-- page -->

## Page 5: Own contribution

| Used as-is (open source) | Written or modified by us |
|---|---|
| COLMAP feature extraction, matching and mappers | capture SOP and capture guide; frame planner and sharpest-frame picker |
| gsplat optimiser and rasteriser | camera-solve resume (snapshots, restart from the last save) and refill of failed frames from the video |
| SAM 3 segmentation | gravity, floor, axis and scale fitting; laser-scan registration and the merge of solve pieces onto the scan |
| three.js and Spark rendering | trainer configuration, a PyTorch SSIM for GPUs where fused-ssim cannot build, the finite depth loss |
| FFmpeg decoding | 10 cm occupancy grid, places lifted from 2D masks to 3D, search, A* routing, minimap |
| | the whole web app (walkthrough, collision, places, search, routes), the API, and the worker system that runs jobs on free GPUs |

**Consistency.** This abstract, the walkthrough video and the live web app all correspond to repository branch
`round-2` (github.com/Ricco-Mallick/ply/tree/round-2); the pipeline code is as of commit `8367c72`.
