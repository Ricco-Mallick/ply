# Round 2 narrated video: `walkthrough_video_<TeamID>.mp4`

Target **4:30**, hard limits 3:00 to 5:00. 1920 × 1080, 30 fps. Your own voice, recorded by you: no AI or text-to-speech
voice anywhere, the rules eliminate for it. The organisers' README asks for two halves, and this follows it:

1. **Approach**: the capture SOP on the phone, the reconstruction pipeline, the tools used, our own contribution.
2. **Final 3D model** in the live web app: WASD + mouse walkthrough across all rooms, minimap position, clicking a place
   to see its label, search, and the obstacle-avoiding path.

Every number in `[[double brackets]]` comes from tonight's runs. Fill it from that twin's `report.json` before recording,
and read it off a sheet: do not recall numbers on camera.

## Before you record

| # | What |
|---|---|
| 1 | **Capture clips.** 8 to 10 s from the raw classroom clips (`R01…` in `raw_capture/`), straight from the camera, not re-enacted. |
| 2 | **Classroom twin loaded** in `ricco.codes/ply/walk.html?scene=…/[[classroom job id]]/scene.json`. Load once, wait for the splat to settle, reload before the take so the first frame is sharp. |
| 3 | **Office twin** in a second tab, same treatment. |
| 4 | **Search term rehearsed.** Pick a place in the classroom twin that sits in a *different room* from where you stand, so the route crosses a doorway: `[[place name]]`. |
| 5 | **Audio.** Laptop or phone mic close to you, quiet room, fan off. Record voice separately from the screen if you can: a cough then costs one line, not the take. |
| 6 | **Screen.** 100% zoom, bookmarks bar hidden, do-not-disturb on, cursor still except when clicking. |

## Part 1: approach (0:00 to 2:00)

### 1. 0:00 to 0:15, who and what

Picture: 8 s of a raw classroom clip, then a hard cut to the twin, standing still in the first room.

> "We're team Ply. This is our college's classroom block, filmed by walking through it once with a handheld camera.
> And this is the same block, as a 3D twin you can walk in a browser. Everything you'll see came out of that footage."

### 2. 0:15 to 0:50, capture SOP

Picture: two or three raw-capture frames side by side (a doorway, a corner sweep, the ceiling), then the SOP page.

> "The capture follows a fixed routine, written up as our SOP. Exposure and focus locked, 4K, lights on, walking slowly
> at chest height. Every room gets a loop along its walls with the camera pointed slightly inward, then a slow sweep of
> each corner. We cross each doorway on camera without stopping, so the next room overlaps the last one. That overlap
> is what lets [[N]] separate clips solve as one building instead of [[N]] islands. One clip per room, logged in
> capture_log.csv."

### 3. 0:50 to 1:35, the pipeline

Picture: the pipeline diagram from the abstract, then the job's status page with the stages ticking, then back to the twin.

> "Here's what happens to the video. First, frames: it measures how fast I walked and keeps the sharpest frame every
> fraction of a second: [[frames]] frames from [[clips]] clips. Then structure from motion with COLMAP: it solves where
> the camera was for [[registered]] of them, at [[px]] pixels of error. It finds the floor, levels the model, and gets
> real-world scale from the height I held the camera at. Then it builds a walking grid at ten centimetres, finds the
> objects with SAM 3, and trains a Gaussian splat with gsplat. The classroom took [[hours]] hours on one free T4 GPU."

If you show the office here too, add one line:

> "For the office we also had a laser scan of the same room. The video is registered onto the scan, so the twin gets
> the scanner's geometry and the camera's colour, and it's one model, not two."

### 4. 1:35 to 2:00, tools and what's ours

Picture: the attribution table, then the repo on GitHub.

> "The heavy lifting uses open-source tools that allow commercial use: COLMAP, gsplat, SAM 3, three.js, the Spark splat
> renderer and Recast for navigation. Credits are in the README. What we wrote is everything around them: the capture
> guide, the frame picker, the floor and scale fitting, the walking grid, the places and search, the route planner,
> the whole web app, and the worker system that runs all of this on free GPUs and never loses a camera solve when one
> crashes."

## Part 2: the twin (2:00 to 4:15)

### 5. 2:00 to 2:45, walking every room

Picture: walk with W and the mouse from the first room, through a doorway, into the next, and on through every room.
Keep the minimap visible in the corner.

> "This is the twin, in the browser, no install. I walk with W A S D and look with the mouse, like a game. The map in
> the corner is the building from above, and the dot is me: watch it move as I go through this door into the next
> classroom. [[N]] rooms, [[area]] square metres, all from one walk."

Walk every room once, even briefly: the rules ask for complete rooms, and the judges check.

Then, still walking, one honest line about the look:

> "You'll notice it's soft up close. We didn't get GPU credits from the organisers this round, so this was trained on
> a budget: free Kaggle GPUs and a few dollars of our own cloud credit, about a fifth of the training a building this
> size normally gets. The layout, the places and the routes don't depend on that. With a proper GPU budget, the same
> pipeline gives a much sharper twin."

### 6. 2:45 to 3:15, places

Picture: hover or click two places (a door, a desk or board), so the label card shows the class and the confidence.

> "The places come from the footage too. SAM 3 finds doors, boards, desks and so on, and each one becomes a place
> with a name, a position and a confidence. Click one and it tells you what it is. [[places]] places in this twin."

### 7. 3:15 to 4:00, search and the route

Picture: `Ctrl`+`K`, type the first letters of `[[place name]]` slowly, Enter. Hold on the map with the route drawn for
4 s, then press "Take me there" and let the camera walk.

> "Say I want the [[place name]], in the other room. I search, it's the first hit, and the route appears on the map.
> It's A star on that ten-centimetre grid, keeping a body's width clear of every wall and desk. Watch it: it goes
> through the doorway, not through the wall. Take me there, and it walks the route. I can take over at any time and it
> replans from where I am."

Say "goes through the doorway, not through the wall" only if the drawn line visibly does in the take.

### 8. 4:00 to 4:15, close

Picture: wide view of the twin, then an end card with the live link.

> "One walk with a camera in, a twin you can search and navigate out. It's live at ricco.codes slash ply, and the code,
> the abstract and the raw footage are all in our submission. Thanks."

## Timing

| Shot | Length | Must show |
|---|---:|---|
| 1 Who and what | 15 s | raw footage, then the twin |
| 2 Capture SOP | 35 s | raw frames, SOP |
| 3 Pipeline | 45 s | diagram, stage status |
| 4 Tools and ours | 25 s | attribution, repo |
| 5 Walk every room | 60 s | WASD, mouse, minimap dot, every room, the GPU-budget line |
| 6 Places | 30 s | click a place, label shows |
| 7 Search and route | 45 s | search hit, route on map, the walk |
| 8 Close | 15 s | live link |
| **Total** | **4:30** | |

At a normal talking pace (about 150 words a minute) the words fit in about 3:40, which leaves room for the walking
shots to breathe. If a take runs past 5:00, cut shot 3 first, never shot 7: search and routing are what this round
is judged on.
