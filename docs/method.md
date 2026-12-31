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
- Between two tracks, a true crossfade of 4 to 5 seconds (`Chapter(..., crossfade=4.5)`).
- Loudness: −15 LUFS, peaks around −1.5 dB. Measure every block (`atelier tool loudness`, `levels`).
- A gag lasts six to seven seconds and has a punchline.

## Maps

- Start from real coastlines. A fixed view, a point that moves in a dotted line from stage to stage: the map
  anyone follows without effort (`atelier.maps.itinerary`).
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
- One job at a time on the graphics card; try small (960 × 540) before the night-long computation.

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
shimmer nor a floating object.

## Before the 4K render

1. `atelier tool sequences_check`: no 3D sequence is missing at full size.
2. `atelier tool shot_test`: three 4K frames per shot; catches in minutes what would stop the render in the middle
   of the night (an odd size, a missing image).
3. `atelier final`, machine plugged in, changing nothing while it runs.
4. `atelier tool compare film-4K.mp4 preview.mp4`: defects that only show at full size.
5. `atelier tool proof_film` and `cuts` on the final file.

A silent fallback is a trap: at full size, a missing image must stop the computation, not be replaced by a plain
background.
