# On-phone capture check

Before leaving a room, the operator needs to know whether the clips share recognisable
views and where to film a connecting pass. The local check reports visual overlap,
replacement spans in seconds, and coarse directions when the phone recorded headings.
The GPU preview remains the source of camera positions and wall-by-wall coverage.

## Implementation choices

| Option | Offline availability and trade-off |
| --- | --- |
| TypeScript FAST + rotated BRIEF | Chosen. A canvas can supply small pixel arrays, and a dedicated worker can process them on one CPU core. The implementation and descriptor pattern live in the app. No new dependency, binary download, or graphics API is needed. Single-scale descriptors lose matches under large zoom or viewpoint changes. |
| OpenCV.js | No OpenCV package or WASM asset found in the installed app dependencies. Current OpenCV is Apache-2.0. A pinned, self-hosted build with ORB and homography estimation could improve scale tolerance and use WASM SIMD. It would add download, initialisation and heap costs. Check the selected build's modules and notices before shipping. |
| COLMAP WASM | No COLMAP WASM package or binary found in the installed app dependencies. A port would have to be obtained or built with a WASM toolchain and bundled ahead of time. Upstream COLMAP is BSD-3-Clause. A port, its solver and other linked libraries need their own licence review. Mapping and bundle adjustment cost memory and time beyond this check. |
| WebGPU | Could batch descriptor comparisons in a compute shader. Adapter availability, shader startup, transfers and readback vary by phone. Detection and geometry would still need implementations. Profile matching on devices before adding a second execution path. |

Upstream licence references are recorded in the repository's [NOTICE](../NOTICE).

## Worker contract and evidence

- Import `runBrowserCheck(request, onProgress?, signal?)` from `capture/lib/browserCheck`.
  Send clip IDs and durations in seconds, plus up to 80 samples with `clipId`, `t`
  in original clip seconds, optional `headingDeg`, and `image: { width, height, data }`.
  Each image is one byte per grayscale pixel, long edge at most 480 px. The worker takes
  ownership of the sample buffers. It replies with feature/pair progress, then a result
  or error. Aborting terminates the worker, including an in-progress match.
- FAST-9 corners compete within grid cells. Keep up to 192 separated corners,
  orient each patch by its intensity centroid, then compare 128 pairs of smoothed pixels.
  Cache descriptors once per frame. Test every pair, including distant revisits and other clips.
- A descriptor must pass a Hamming distance cap, a 0.8 nearest/second-nearest ratio,
  and a unique reverse nearest match. Fit a four-point homography with deterministic RANSAC
  on centred coordinates scaled by the long edge. Reject near-collinear samples.
  At least 12 correspondences within 3 target pixels make an undirected edge.
- Edge endpoints index the input samples. Each frame carries its degree and component ID.
  Two clips connect when they share a component, possibly through a third clip.
  A clip can have strong internal matches and still need a bridging shot to another clip.
  Disjoint components within a clip remain visible in its component list.
- A degree-zero sample has no verified overlap with **any** other sample. Two or more
  consecutive such samples in one clip yield a `{ clipId, from, to }` span.
  The GPU and browser paths share the same sorting, half-second padding and duration clamp.
  A single failed sample remains visible on the strip.
- Each clip has eight 45° heading bins relative to its first available heading.
  Counts include all sampled views with a finite heading. Zero means no sampled heading
  in that sector. Missing headings yield `null` for a clip with no direction evidence.
  Device yaw can drift and its reference can reset between clips.

## Compute budget

At 60 frames of 480 × 270, feature extraction visits 7.8 M pixels. FAST reads a 16-pixel
ring, with early rejection. Descriptor construction adds at most 1.5 M patch comparisons.
The 1,770 frame pairs cost at most 65 M descriptor distances, each four 32-bit XOR/popcounts.
RANSAC scores up to 96 hypotheses per pair with enough matches and stops early on clean pairs.
At 40 and 80 frames there are 780 and 3,160 pairs respectively.

A desktop Node run on synthetic texture took about 28 ms/frame and 0.8–0.9 ms/pair.
That gives roughly 3.2 s of worker compute for 60 frames. Budget **6–20 s on a mid-range
Android phone** assuming 2–6× those times on one mobile core, plus video decode and seeking.
This is a planning estimate. Thermal throttling, texture and long video keyframe intervals
can change it substantially. Grayscale inputs occupy 7.8 MB at 60 frames; descriptors add
0.18 MB plus keypoints, working arrays and JS runtime overhead. Only compact graph data returns.

## CoverageCheck integration (next step)

1. Offer “Check on this phone” independently of the existing backend/team-key gate.
   Stage the app and worker assets while online. Read local clip blobs and seek a video
   element through 40–80 samples total, allocating by duration with representation for
   each clip. Draw at reduced size, convert canvas RGBA to luma, and release decoder resources.
   Skip excluded footage, keep original timestamps, and keep replacement runs separate across
   exclusion boundaries. Surface unreadable or unsampled clips explicitly.
2. Join the nearest recorded sensor sample (milliseconds) to each video time (seconds).
   Pass heading only where the sensor reading represents the camera direction. For imported
   video without sensors, show “Direction unknown”. Visual relative rotation could later
   extend this to sensorless clips using intrinsics and a rotation-only consistency check.
3. Show progress with cancellation, then render degree on the existing per-clip strips.
   Label isolated groups “Film a connecting pass” and reuse “Replace this part” with
   the returned spans. Draw the relative heading bins per clip. Keep labels in terms of
   sampled overlap and directions, including when a check finds zero spans.
4. Leave triangulation, translation, scale, loop optimisation, point clouds and wall gaps
   to the GPU solve. Homographies favour planar surfaces and panning. Parallax, motion blur,
   blank walls and wide sampling gaps can hide real overlap. Repeated patterns or a moving
   object can create a false link. An empty heading sector cannot identify a physical wall.
