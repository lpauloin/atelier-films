# Method: what twelve films taught

These rules come from the feedback received on films shown to the people they were made for, often after a first
attempt was turned down. They apply to a travel or family film of five to fifteen minutes.

## Before editing

- **Write the thread in one sentence.** "One camera, one journey in order, the mountain we are looking for."
  Fine scenes placed end to end do not make a film; whatever does not fit the sentence goes, even when it works.
- **Read the story in the photos**: what really happened gives the structure (the mountain hidden by mist, then
  revealed at dawn).
- **Show early**: a style sheet, then a thirty-second excerpt, then the preview. Never a whole film before a
  style is accepted.
- **Three opposite trials beat one average film.** When the direction is uncertain, make three short versions
  with different approaches, then build on the one that raises enthusiasm. An equal-parts blend disappoints.
- **Keep a journal** (`notes.md`): every request word for word, every choice and its reason.

## The picture

- **Faces first**: whole, sharp, never cut by an edge, a bar or a text. Hair and ears count. If the right framing
  is impossible, change the photo or show it whole as a print.
- Frame first, animate second: each shot has a chosen start point and end point. Check at the beginning, the
  middle and the end of the move.
- Leave out blurred, noisy or confusing photos. Keep reflections in water.
- Add nothing that is not in the pictures: no snow, no rain, no pasted texture.
- Effects in small doses: one strong effect per stage, a structure that repeats, three transitions.
- No images flashing by with jumps in brightness: it flickers. Measure it (`atelier tool flicker`).
- Grade every photo the same way, from a measurement made on a small copy that is always the same: otherwise the
  preview and the 4K film do not have the same colours.

## Text

- Only what is true and useful: places, dates, altitudes. No invented narrator's commentary.
- Readable at a glance on a television: large, contrasted, never on a face, never under a bar.
- A decorative script is never alone: the readable name is next to it.

## Pacing and music

- 3 to 3.5 seconds per photo, 4 at most for a group.
- Decide loud or calm **chapter by chapter, from the pictures**: landscape, water, mist, contemplation are calm;
  market, street, beach, gags are lively. Alternate.
- One track per chapter; take the soft opening of a track for a calm chapter, its full part for a lively one, and
  its real ending for the end of the film.
- Cut first, choose the final tracks after: `score.lay` lays them over a finished cut by a table, without moving a shot.
- Between two tracks, a true crossfade of 4 to 5 seconds (`Chapter(..., crossfade=4.5)`).
- Loudness: −15 LUFS, peaks around −1.5 dB. Measure every block (`atelier tool loudness`, `levels`).
- A gag lasts six to seven seconds and has a punchline.

## Maps

- Start from real coastlines. A fixed view, a point that moves in a dotted line from stage to stage: the map
  anyone follows without effort (`atelier.maps.itinerary`).
- When the film follows a route, the route IS the thread: one map for the whole film, north up, in the order of the
  dates. Several maps, several angles or a stage out of order, and the viewer no longer knows where he is.
- Light paper, discreet relief, dark names written on the map itself, slow zooms.
- In 3D, the map gives the shape (terrain, route), never the colours: on screen, realistic landscapes.

## 3D

- Realism comes from scale: an object too large on a smooth ground looks like a model. True size first, ground at
  ten metres per sample, fine terrain near the camera only.
- A big scene is not cut: it enters the next photo. The transition comes from the picture (its depth, its place
  in the landscape), not from an effect laid on top.
- A fast flight tolerates no invented or blended frame: compute the frame of the film's exact instant.
- A vehicle follows the road at its exact height, never a height smoothed over time: it lags, and the vehicle
  floats.
- Put every 3D frame beside the real photo of the place (`atelier beside_photo`). Alone, a render always looks good.
- Take the ground image in the season of the trip (`atelier satellite_scenes`): a green country under photos of dry grass
  is wrong at first sight. Take all the images on one day; `atelier satellite_ground` brings the others to its colours.
- Rebuilding the frames left out of a render works for a distant camera, not where something passes close to it.
  Measure it (`atelier gaps`) and render those frames.
- One job at a time on the graphics card; try small (960 × 540) before the night-long computation.
- A flight that ends on a real photo is built backwards: match the camera to the photo first, tint the ground from
  the photos of that place and season, then fly to that camera. A forest greener than the photos reads as a video game.
- Render a sequence at the size it will be shown. Enlarged afterwards, it is softer than the photos around it, and
  the eye goes straight to the difference.
- Smoke, fire and dust are simulated once and kept as files; a render only places them. To start one later, move its
  first frame (`frame_start` of the volume), never a negative offset.
- In Cycles the name of an object feeds its random numbers (tints per instance, noise). Rename an object and the
  picture changes slightly: compare a scene with its earlier renders before and after, not only after.
- Writing in a scene belongs to the scene: a name traced on the ground or standing on posts, lit by the same sun,
  instead of letters laid over the frame.

## Cold proofreading

Nothing ships without a review by someone who did not do the work, shot by shot:

1. **Framing**: whole subject, air around it, level horizon, nothing important under a title.
2. **Sharpness and light**: no blur, no noise, no burnt photo.
3. **Text**: readable, no mistake, inside the frame.
4. **Meaning**: the text is true, the picture shows what the text says.
5. **Taste**: is it beautiful? funny without mocking? one effect too many?
6. **People**: nobody forgotten, nobody put forward against their will.
7. **Whole**: same look from shot to shot, no repetition.

And watch the rendered file yourself, frame by frame where things move fast: a contact sheet shows neither a
shimmer nor a floating object. For a rendered sequence, `atelier tool steadiness` counts the jumps, the frozen frames
and the areas that tremble every other frame.

Two traps of the picture itself:

- a video that is already steady must not be stabilized: the correction invents jolts (`atelier shake` tells which
  clips gain nothing);
- a move that zooms or slides must cover the screen at every instant; a black edge for three frames is seen.

## Before the 4K render

1. `atelier tool sequences_check`: no 3D sequence is missing at full size.
2. `atelier tool shot_test`: three 4K frames per shot; catches in minutes what would stop the render in the middle
   of the night (an odd size, a missing image).
3. `atelier final`, machine plugged in, changing nothing while it runs.
4. `atelier tool compare film-4K.mp4 preview.mp4`: defects that only show at full size.
5. `atelier tool proof_film` and `cuts` on the final file.

A silent fallback is a trap: at full size, a missing image must stop the computation, not be replaced by a plain
background.

After the render:

- `atelier final --light` gives a 1280 × 720 copy in minutes: watch that one first.
- To check that a correction changed only what it should, compare decoded frames, never files: a hardware encoder
  under load does not write the same bytes twice.
- "Nothing to render" proves nothing about the code unless the fingerprint covers the code. `atelier final` covers the
  montage, the package and the files the shots read; caches under `work/` are yours to invalidate.
