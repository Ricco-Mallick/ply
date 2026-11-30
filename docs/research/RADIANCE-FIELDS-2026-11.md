# What the last four months of radiance-field news mean for Ply

Written 30 Nov 2026 from radiancefields.com. Scope: the site's sitemap (7,030 URLs: 1,370 articles, 4,001 paper
pages), every article title from about April to 29 November 2026, and the 600 newest paper pages filtered to 407 on
Ply's topics. 47 pages were read in detail. Numbers below are as the pages report them; papers marked "no code" have
not released anything to run yet. Ply is proprietary ("All rights reserved"), so GPL-3.0 tools are usable only as
separate programs or as ideas we implement ourselves; MIT, BSD and Apache tools can be used with attribution.

## 1. Train big buildings in parts (the biggest quality lever)

**Source:** Spirula Studio v2026.9.30 (30 Sep), GPL-3.0.
**What:** cut the scene by visibility so cameras mostly see their own part (cuts follow walls), give each part a ring
of outside cameras that see at least 10% of it so neighbours learn the seam, train each part on its own, then merge by
giving every splat to the part that owns its position.
**Their numbers:** a 4,102-frame hall in 3 parts scored 22.63 dB against 22.73 dB as one model; a 7,013-frame,
five-floor building in 6 parts scored 17.11 dB, the same as one model.
**Why for Ply:** the classroom hit a 2M-splat cap and a long-schedule collapse on one GPU. Ply already splits floors
into rooms; each room can train on its own free T4 (or an AI Kosh slice) at full density, in parallel, then merge.
**Effort:** 1 to 2 days. Implement the idea ourselves (GPL code cannot go into Ply).
**Alternative:** ABCD (Aug 27, code: github.com/shiukaheng/abcd, licence not stated): block-by-block training with
the frozen rest pre-rendered as foreground/background images; peak VRAM no longer grows with scene size; under 5% PSNR
loss against plain 3DGS.

## 2. Upgrade the viewer to Spark 2.4.0 (hours)

**Source:** Spark 2.4.0 (20 Oct), MIT. Ply is on 2.3.1.
**Fixes that hit us:** restores dropped degree-3 spherical harmonics, stops unwanted coefficient clamping, corrects
long thin splats drawn off axis, replaces workers that crash, WebXR LoD sizing per eye. Reads SPZ v4 (export can then
drop `--spz-version 3`; v4 is about 2.5% smaller with six parallel ZSTD streams). Paged LoD can use a custom fetcher
(fetch chunks through our API and the Hugging Face CDN).
**Caveats:** `fetchSource` needs an explicit `fileType`; SPZ with SH above degree 3 is rejected.
**Next step after it:** Spark Radix 0.0.1 (29 Oct, MIT, experimental): WebGPU renderer for three.js r186 (our
version), GPU radix sort, one draw call, 1.37x Spark's speed on an M3 Max (9.2 vs 16.5 ms on a 10M-splat interior);
iOS support not stated. SuperSplat's streamed LOD with compute-shader WebGPU rendering (Jun 3) roughly doubled an
iPhone 13 Pro Max's frame rate (78 vs 38 fps at 1 to 4M splats), which is the direction for the iPhone crash.

## 3. Handheld video: weight frames instead of keeping or dropping them

**ClearGS** (Sep 25, arXiv 2609.31509, no code): graded supervision weights per frame from appearance reliability,
degradation risk and geometric use, so blurred frames still hold coverage at low weight; adds render-guided
restoration of the raw frame.
**RoMo-GS** (Oct 17, no code): integrates each Gaussian over the exposure time to model motion blur in O(1) per
Gaussian; matches offline deblurring methods while 15 to 150x faster.
**Why for Ply:** clips 0084 to 0087 are 2 to 6 times blurrier than the start of the walk. We already compute a
sharpness score per frame; using it as a per-frame loss weight is a small change to the trainer.

## 4. Stabilisation and rolling shutter

**Source:** Spirula Studio v2026.11.12 (12 Nov): fits a smooth warp per training image that moves the photo onto the
render, aimed at focus breathing, electronic stabilisation, rolling shutter and small pose errors. NVIDIA 3DGRUT 1.1
handles rolling shutter and fisheye in the camera model.
**Why for Ply:** the SOP films the DJI with built-in stabilisation on. Cheapest test before Round 3: film one room
twice, stabilisation on and off, and compare held-out PSNR. If off wins, change the SOP.

## 5. Better starting points and geometry

- **Dense start:** RoMa v2 dense initialisation (Spirula v2026.10.16) builds a coloured cloud from posed images
  instead of SIFT's sparse points (the classroom started from 230k). Textureless walls and corners start covered.
- **LiDAR as seeds:** Spirula v2026.10.6 seeds training with the scan thinned to 500k points plus depth and normal
  maps rendered from the scan, after an ICP fit to 1.3 cm. Ply already registers the office to its scan; adding scan
  seeds and normal maps is incremental. PLS-GS (Nov 10, code: github.com/k-harikumar/PLS-GS) constrains Gaussians to a
  LiDAR-fitted mixture: closer to the scan with fewer primitives.
- **Normal-guided training:** LichtFeld Studio 0.5.4 (8 Oct, GPL-3.0) adds a normal loss from estimated normal maps
  for ambiguous surfaces. Flatter walls help the mesh and the walking grid. Spirula uses MoGe 3 and Marigold v2 for
  depth and normals.

## 6. AR for Round 3: printed markers first, visual positioning later

- **Markers:** Spirula v2026.10.30 aligns models with AprilTag (tag36h10/tag36h11) or ArUco markers: the distance
  between two sets metric scale; three set the origin, the X axis and the ground plane. Ply's SOP already plans an A4
  entrance marker as the AR anchor; AprilTags make scale and anchoring standard. 1 to 2 days.
- **Visual positioning (VPS):** MultiSet AI takes a metric splat .ply as its map (5 cm median, about 1.5 s to locate
  in a hall). ReactVision Advanced VPS in ViroReact 3.1.0 (MIT SDK, iOS and Android): 1.7 cm median on device, 1.1 cm
  on server; scan processing $0.60 per minute. MERLoc (Nov 25, no code): renders reference views from a 3DGS scan and
  retrieves by pose instead of appearance; 15 to 60% lower position error; 5 Hz on a Jetson Orin NX.

## 7. Search in plain language, and cleaner labels

- **SpatialView** (Nov 7): renders virtual photos from the finished splat, keeps a minimal set that covers the scene,
  embeds each with an image-text model plus its position, and answers plain-language queries ("where is the fire
  extinguisher?"). A 1.8M-splat cabin needed 122 views, indexed in under 2 minutes. Ply searches detected class names
  only, which is how 61 benches became "Pew".
- **PanoGraphGS** (Oct 21, code: github.com/gaojh0333/PanoGraphGS): floor, room, stuff and object hierarchy with
  relations; supports "the blackboard in classroom 2".
- **Post-training semantic lifting** (Oct 7, no code): accumulates class evidence per Gaussian weighted by visibility,
  with a high threshold for seeds and a lower one for connected parts; +0.24 mIoU over thresholding each view. Directly
  applicable to how Ply lifts SAM 3 masks.
- **Carveout** (Sep 22, GPL-3.0): runs SAM 3 on views rendered from the trained splat, so labels come from clean
  renders instead of blurred frames.

## 8. Camera solve: faster, and pieces straight out of the solver

- **COLMAP 4.2.0** (Sep 1; Ply runs 4.2.1): the global mapper returns every disconnected component as its own model
  (`GlobalMapper.multiple_models`, `min_model_size`). The office's pieces could come from a fast global solve instead
  of a 95-minute incremental one; worth an A/B on the office clips. Incremental mapping is 1.2 to 1.55x faster. LoMa
  learned matching needs ONNX, which Kaggle's pycolmap lacks (the same reason ALIKED fell back to SIFT).
- **Caspar GPU bundle adjustment** (COLMAP 4.1): up to 100x faster than Ceres. Ply measured it on 13 Nov.
- **In the browser:** colmap-wasm 0.1.0 (Oct 20, BSD-3): COLMAP 4.2.1 SIFT, WebGPU matching and GLOMAP; 90 images in
  about 70 s on an M4. The capture app could check that every room connects before upload, which is exactly the office
  failure. OfflineTools' browser COLMAP (Sep 15) extracts WebGPU SIFT faster than native.

## 9. Generative fill (roadmap)

- **Splat Repair 0.1.0** (Nov 16, Apache-2.0, usable with attribution): Fast Fill copies splats from the surface around
  a hole (0.3 to 1.5 s on CPU for 550k splats); Deep Fill renders a view, inpaints it with LaMa and lifts the result
  back into splats (about 20 s on an RTX 4090).
- Research, no code: FixAnything (Aug 24, video-diffusion cleanup that keeps marked clean pixels, trained with an SfM
  pose reward), InceptionGS (Sep 2, repairs under-observed regions of large scenes), WINGS (Sep 30, 3D-native
  inpainting).

## 10. Mesh and texture (roadmap)

Ply's TSDF mesh stage exists; normal-guided training (section 5) is the ready improvement. Research without code:
T2-Splat (Nov 6, +0.71 dB over MeshSplatting, adaptive topology with per-face textures), LiteTex-GS (Sep 22),
AnyGS2Mesh (Sep 3, feed-forward mesh from 3DGS via depth refinement and TSDF).

## 11. The local Windows pipeline

Ply's start.bat goes through WSL2 and a CUDA toolkit: fragile and NVIDIA-only.
- **PERF-GS 1.0.0** (EA SEED, 26 Nov, BSD-3): Slang trainer on Vulkan or Direct3D 12, no CUDA or PyTorch; runs COLMAP,
  trains, exports PLY, headless CLI. 27.90 dB in 22.7 s (Quality) against FastGS-Big's 27.83 dB in 325.9 s on an
  RTX 4080; tested on RTX 4080/4090 and an AMD RX 7900 XT. A permissively licensed trainer for friends' laptops,
  including AMD.
- Spirula Studio (GPL-3.0, one binary on NVIDIA, AMD, Intel and Apple, VRAM forecasting) and LichtFeld Studio (GPL-3.0,
  NVIDIA compute 7.5 and up, which includes the college GTX 1650) can be run as separate tools on our captures.

## 12. Capture

- **360 cameras** cover every wall at once. FreeGaussian (Nov 12) processes raw DJI Osmo 360 .OSV files (two fisheye
  streams plus IMU): gravity and scale within 0.5% of measured markers. COLMAP 4.1 solves equirectangular images
  natively. Ply would need a 360 path (COLMAP's spherical model plus cube-map crops).
- **Highlights:** 13% of the classroom's splats sit at full white where windows clipped. Filming in a log or HDR
  profile keeps the highlights; the pipeline already tone-maps HLG.
- **Splat Tour's room routine** (Oct 22): ultra-wide lens, two wall loops in opposite directions, then both diagonals.

## 13. Smaller items

- **Scale check:** METRIC-GS (Nov 5, no code) estimates indoor scale from object sizes (doors, tables, floor to
  ceiling); a floor-to-ceiling heuristic errs 27%, their estimator 16.6% on average. Ply could sanity-check its
  camera-height scale against door widths from its own door places.
- **Route evaluation:** NavArena (Sep 4) builds navigation episodes from 3DGS with an occupancy costmap from Gaussian
  density and height: a protocol for scoring Ply's routes. 2DGS-Planner (Oct 8, code and data at
  2dgs-planner.github.io) plans clearance-aware roadmaps on 2DGS maps.
- **Compression:** KISS-GS (Aug 31) 738 MB to 3.2 MB as ordinary WebP images (POPSpa pruning alone 15.7x).
  Completion-aware progressive coding (Nov 25, no code): a usable partial scene in about 0.2 s at 50 Mbps, 62 to 88x
  smaller.

## Watch list (no code yet)

HiGS (NVIDIA, Nov 26): trains 2.3 to 3x faster than Faster-GS with about a third of the memory; code on publication.
BoundedGS (Oct 27): 82% less rendering memory at 5K, which would allow full-resolution frames on small GPUs.
Plus ClearGS, RoMo-GS, FixAnything, InceptionGS, WINGS, T2-Splat, MERLoc and completion-aware compression above.

## Not for us, or already done

Occlusion-aware densification (Oct 21) improves gradient-based densification; Ply uses MCMC. Spherical beta lobes
(Spirula) need a renderer that Spark lacks. Caspar was measured. People masks, floor fill, PPISP and exposure-affine
are already in Ply.

## Industry signals worth citing

NavVis IVION 12 (Aug 19, indoor mapping) added splats with points of interest and measurement. Splat Tour sells phone
video to splat home tours in under two hours (EUR 19 to 89 a month). MipMap Desktop 3.3 (Nov 6) added a WASD walk mode
with scale calibration. XGRIDS' LCC Unreal SDK 3.3.1 (Sep 1) added navmesh pathfinding over splats. Ply does the same
in a free browser from an action camera, with search and routes.

## Sources

radiancefields.com articles: colmap-4.2.0-adds-multi-component-global-mapping-and-loma-learned-matching,
colmap-4.1.0-ships-caspar-gpu-bundle-adjustment-and-native-360-reconstruction,
spirula-studio-v2026.9.30-trains-large-scenes-in-parts-and-merges-them,
spirula-studio-v2026.10.6-brings-laser-scans-into-its-training-pipeline,
spirula-studio-v2026.10.16-adds-spherical-beta-lobes-and-roma-v2-dense-initialization,
spirula-studio-v2026.10.30-adds-apriltag-alignment, spirula-studio-v2026-11-12-adds-calibration-correction,
spirula-studio-v2026.11.27-adds-a-three-class-mask-mode, electronic-arts-seed-open-sources-perf-gs-splat-trainer,
spark-2.4.0-reads-spz-v4-files-and-opens-paged-lod-to-custom-fetchers, spark-radix-brings-webgpu-splat-rendering-to-threejs,
supersplat-ships-compute-based-webgpu-rendering-and-automatic-streamed-lod, niantic-spatial-releases-spz-v4.0,
three.js-ships-its-native-gaussian-splat-renderer-and-splat-raycasting-in-r186,
playcanvas-splat-transform-v3.9.0-speeds-up-sog-compression, multiset-ai-gaussian-splats-as-native-vps-map-input,
reactvision-advanced-vps-turns-phone-scans-into-splats, carveout-segments-and-labels-objects-inside-trained-gaussian-splatting-scenes,
spatialview-makes-gaussian-splats-queryable-by-ai-agents, higs-splits-the-splat-tile-three-ways-to-render-faster,
lichtfeld-studio-0.5.4-adds-licht-projects-normal-guided-training-and-gallery-publishing,
lichtfeld-studio-v0-5-4-2-adds-popspa-sparsification, nvidia-3dgrut-v1.1.0---nurec-export-pipeline-ppisp-and-training-upgrades,
xgrids-adds-spz-v2-loading-and-navmesh-pathfinding-to-lcc-unreal-sdk-v3.3.1, splat-repair-brings-a-repair-brush-to-gaussian-splats,
kiri-engine-4-4-brings-360-video-to-3dgs-scan, freegaussian-adds-native-dji-osmo-360-osv-processing,
offlinetools-runs-colmap-in-the-browser-beats-native-sift, colmap-wasm-runs-colmap-and-glomap-in-the-browser,
cairn-js-brings-captions-to-walkable-gaussian-splats, splat-tour-turns-phone-video-into-3d-property-tours,
navvis-adds-gaussian-splats-to-ivion-12-as-a-third-visualization-mode, 01splat-runs-the-full-gaussian-splatting-pipeline-locally,
mipmap-makes-gaussian-splats-walkable-in-desktop-3.3, spaitial-echo-3-api-merges-up-to-eight-scans,
insta360-brings-gaussian-splatting-to-the-x6-with-spatial-capture, kiss-gs-compresses-3dgs-scenes-228x-from-738-mb-to-3.5-mb.
radiancefields.com/papers: cleargs, abcd, boundedgs, counting-contributions, romo-gs, evensplat, fastwild-gs,
inceptiongs, 2dgs-planner, navarena, post-training-semantic-lifting, panographgs, merloc, gscomplete, fixanything,
semi-automated-reconstruction-of-indoor-geometry (classrooms, 360 video, SAM 3 lifting), t2-splat, litetex-gs,
anygs2mesh, pls-gs, wings, less-is-more-genetic-frame-selection, metric-gs, completion-aware-compression.
