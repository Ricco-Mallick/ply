# Round 2 video: `walkthrough_video_TM-18D1E070E23.mp4`

About **4:58**, right at the limit (3:00 to 5:00). If a take runs long, trim section 2 first; never section 4. Your voice, recorded by you. No AI voice anywhere: the rules disqualify
it (round one's voice-over was generated, so this matters).

How this works: you film yourself saying each part in the place listed, phone or laptop camera is fine, landscape.
Everything else (screen recordings of the twin, raw footage, titles, captions, music, the cut) is on my side.
Say it like you'd explain it to a friend. You don't have to match the words exactly; keep the numbers right.

Numbers in `[[brackets]]` get filled in once the classroom test runs finish (around 2 pm).

Checked against the round 1 submission (abstract and voice-over, 1 Nov): search, routes around furniture, the
minimap and automatic places were already in round 1, so this script doesn't call them new. What it calls new is
what the 296 commits since then added.

---

## 1. Cold open (0:00 to 0:20)

**You:** standing in the corridor between the two classrooms, camera in hand.

> "In round one we showed you one room you could walk around in your browser.
> This time I walked our whole classroom block. Two classrooms and the corridor, in one go.
> Let me show you what it turned into."

**I cut in:** 3 seconds of your raw DJI footage going through the doorway, then a hard cut to the same doorway in
the twin.

---

## 2. What we promised, and what's new (0:20 to 1:15)

**You:** at your desk, laptop open behind you.

> "At the end of round one we said two things were next: more rooms in one map, and using a phone's depth sensor.
> Both are in now.
> The pipeline splits a floor into rooms, it handles more than one floor, and you can walk between them.
> And it takes iPhone LiDAR recordings, so the depth is measured, not guessed.
>
> We also started merging a proper laser scan with normal video. Last time the scan was a separate point cloud.
> Now the video gets placed onto the scan and they train as one model.
>
> People walking through your shot get masked out now, so they don't end up as ghosts. Same for a spinning
> ceiling fan.
> The camera solving step used to lose everything if it crashed. Now it saves as it goes, and if some frames
> don't fit, it goes back to the video and cuts new frames from that spot.
> And there's a lot more under the hood. Training can stop and resume at the exact step, and jobs run on whatever
> free GPU we can find, like Kaggle or AI Kosh."

**I cut in** (3 to 4 s each): the room split on the minimap, a stairs/floors view, the iPhone LiDAR capture card,
the office scan with the video cameras placed on it, a people mask over a frame, the camera solve's progress bar,
the Kaggle job list.

---

## 3. How I filmed it (1:15 to 1:35)

**You:** in a classroom doorway, holding the DJI like you did when filming.

> "The capture is about eleven minutes of video, nine clips, on a DJI Osmo Action 5 Pro.
> I walked every wall, panned the corners, and crossed every doorway on camera so the rooms connect.
> The pipeline picked fourteen hundred and forty-seven sharp frames out of it, and placed every single one of
> them in one model."

**I cut in:** a sped-up strip of the raw clips, then the contact sheet of all 1,447 frames filling the screen.

---

## 4. The twin (1:35 to 3:15)

**You:** voice only. This whole part is screen recording.

> "Here it is in the browser. No install.
> I walk with W A S D and look around with the mouse. The map in the corner is now a real top view of the
> building, and that dot is me. Watch it as I go through the door into the next classroom."

**I cut in:** walking from classroom one, through the corridor, into classroom two. Minimap visible the whole time.

> "Every label is a place it found on its own. Click one and you get its card."

**I cut in:** clicking a bench and a blackboard, the info card opening (avoid the benches labelled "Pew": the label list came from the chapel).

> "This round is about search and routes, and now they work across rooms. Say I want the blackboard in the other
> classroom. I search, pick it, and the route goes out of this room, down the corridor and through the other door.
> It keeps a body's width away from desks and walls. Take me there, and it walks me over."

**I cut in:** Ctrl+K, typing "Blackboard 2" (it sits in the other classroom), the route drawn on the floor and on the map, Take me there playing to the end.

> "If something's missing, I can tag it myself, and it's saved for everyone who opens the twin.
> I can also share the exact spot I'm looking at, measure things, and check the twin against a real photo it
> never trained on."

**I cut in:** Tag a place, the label appearing; Share this view; the measure tool; the photo-versus-twin compare.

> "We also have two single-room twins, and the office, where the video and the laser scan are one model.
> That one's still in development."

**I cut in:** 5 s of each single room, 6 s of the office.

---

## 5. About the quality (3:15 to 4:00)

**You:** back at the desk. Look at the camera for this one.

> "Now, you'll notice the model gets soft as you move away from where I started, and the corners aren't sharp.
> That's not the pipeline. It's how we had to run it.
> We didn't get GPU credits from the organisers this round, so this was trained on free Kaggle GPUs and a few
> dollars of our own credit.
> To give you an idea: round one's single room got forty-five thousand training steps. This whole block got six
> thousand. The night before submission we found a setting that was tuned for small rooms and broke big ones. We
> fixed it, but there wasn't time or GPU left for a full run. There's also a cap on detail that was set for one
> room, not a building.
> And a few of my clips in the middle are blurry because I walked too fast. We know exactly which ones.
> The layout, the places and the routes don't depend on any of that. With a proper GPU budget, the same code gives
> a much sharper twin."

**I cut in:** the start position (sharp) next to a corner (soft); "45,000 vs 6,000 steps" as a simple title card;
the per-clip sharpness as a bar chart; then `[[test A result: the same twin with the higher detail cap, if it wins]]`.

---

## 6. What's not done yet (4:00 to 4:30)

**You:** same spot.

> "Being honest about what isn't finished.
> We showed AR navigation on Android last round, but it was never properly tested on a real phone, so it's switched
> off for this round until it is.
> The laser plus video merge works, but it's still in development, and five of the office clips didn't connect, so
> I'll film the office again.
> And we're building a local version of the pipeline. You unzip it on any Windows PC with a graphics card, double-click
> start, it sets itself up for that machine, and it joins in and takes jobs. So a college lab or a friend's laptop
> can train twins too, not just cloud GPUs. It also grows the model for as long as it keeps getting better, instead of
> stopping at a fixed cap. It's written, but we haven't run it on a real PC yet, so it's in development."

**I cut in:** the AR button greyed out with "next round" on it, the office twin with the gaps circled, then the
`start.bat` window and the pairing code screen (a screen capture of the scripts, labelled "in development").

---

## 7. What's next (4:30 to 4:50)

**You:** outside, or walking down a corridor.

> "Next round, we want to fill the parts the camera never saw using generative AI, so there are no holes.
> Turn the splat into a proper mesh with textures, so it works in other tools.
> AR navigation on your phone, tested this time.
> Warnings while you film, so you know right away when you're walking too fast.
> And longer training at full resolution, once we have the GPUs for it."

**I cut in:** quick mock-ups for each: a hole filling in, a wireframe mesh with a texture on it, a phone with an
arrow on the floor, a "slow down" warning on a phone screen.

---

## 8. Close (4:50 to 4:58)

**You:** same place as the opening, in the corridor.

> "One walk with a camera in, a building you can search and find your way around out.
> It's live at ricco dot codes slash ply. Thanks for watching."

**I cut in:** end card with the link, the team ID and the GitHub repo.

---

## Your shot list (the only filming you need to do)

| # | Where | What | About |
|---|---|---|---|
| 1 | corridor between the classrooms | opening line, camera in hand | 20 s |
| 2 | desk with laptop | "what we promised, and what's new" | 55 s |
| 3 | classroom doorway, DJI in hand | "how I filmed it" | 20 s |
| 4 | none, voice only | the twin demo, read while watching the screen recording | 100 s |
| 5 | desk, looking at the camera | quality | 45 s |
| 6 | same desk | not done yet, including the local pipeline | 30 s |
| 7 | outside or a corridor | what's next | 20 s |
| 8 | corridor again | close | 8 s |

Tips: quiet room, phone mic close to your mouth, record each part 2 or 3 times and I'll pick the best take. If you
stumble, pause and say the sentence again; I cut the stumble out. Send me the files as they are.

## Edit plan (my side)

- Screen recordings of the classroom twin: the walk, minimap, place cards, search, the cross-room route, Take me
  there, tagging, share, measure, photo compare. Recorded at 1920 × 1080 from the live site once the final twin is
  in place.
- Raw footage from `raw_capture/` (your DJI clips), unedited, for the open and part 3.
- The contact sheet of all 1,447 frames, the per-clip sharpness chart, a people-mask example, the office scan with
  the video cameras on it.
- Titles and lower thirds in the site's look (Instrument Serif headings, Manrope body, orange accent).
- Captions for every spoken line, burned in.
- Quiet music bed under the talking parts, ducked under your voice; none under the demo voice-over.
- Final check: length under 5:00, 1080p 30 fps, file named `walkthrough_video_TM-18D1E070E23.mp4`.
