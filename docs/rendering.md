# Checking, rendering, not freezing the machine

## Checks

| When | Command | What it finds |
|---|---|---|
| at every version of the montage | `atelier verify` | missing files and masks, faces outside the visible band, lengths per chapter |
| | `atelier inspect` | photos shown twice, repeated shapes, shots too short or too long, where each track starts and ends |
| | `atelier sheet` | one frame per shot: the fastest proofreading |
| on the preview | `atelier tool proof_film film.mp4` | time-stamped sheets of the rendered file, flicker, frozen passages, blacks |
| | `atelier tool cuts film.mp4` | five frames of every transition |
| | `atelier tool flicker film.mp4` | flashes and flicker, frame by frame |
| | `atelier tool loudness`, `levels` | loudness of each music block, dips at the joins |
| before 4K | `atelier tool sequences_check` | 3D sequences missing or incomplete at full size |
| | `atelier tool shot_test` | three 4K frames per shot: odd sizes, missing images |
| after 4K | `atelier tool compare 4K.mp4 preview.mp4` | what differs between the two sizes, plain frames |

Checks read the default montage; for another one: `atelier --montage journey verify`.
What no tool does: listen to the music and judge whether the film is beautiful. Watch it, and have it listened to.

## Rendering

- `atelier preview`: 1280 × 720, in parallel segments; ten minutes of film in about four minutes on an M3 Max.
- `atelier final ["Film name"]`: 3840 × 2160 in segments of 120 frames in `work/seg4k`, sound at −15 LUFS,
  assembly, then the 1080p version, and the frame count of both files. Run it again after an interruption or a
  correction: each segment has a fingerprint of what it shows (its shots and their settings, the photos and the
  visuals they read, the code), and only the segments that no longer match are rendered again. A framing changed in
  `film()` costs a few segments; a change of code, of rhythm, or of what the montage defines outside `film()` costs
  the whole film. Two versions are never mixed. Change nothing while it runs.
  - `atelier final --list` tells which segments would be rendered and why, and writes nothing.
  - `atelier final --output work/trial.mp4` assembles the film elsewhere: the film already delivered stays as it is.
    (It is in any case only replaced once the new one is whole.)
  - `atelier final --light` renders nothing: it joins the segments already rendered into `NAME - light.mp4`, 1280 × 720
    with the sound; a few minutes after the render, a file to watch on any screen or to send.
  - While the frames of a 3D sequence are not computed, the segments that show it wait: the others are rendered and
    the command says which are left; run it again when the frames are there.
- `atelier tool patch A B`: render segments A to B again whatever their fingerprint says (a cache of `work/` remade);
  only those are marked as current.
- `atelier tool mix film.mp4 out.mp4`: remix the sound (voices, music ducked under speech) without redoing the
  picture.

The film is encoded in H.264 by VideoToolbox, bt709 colours. The 1080p file is made from the 4K one.

## The job queue and the watchdog

Every heavy job goes through `atelier queue command…` (automatic for Atelier's own commands):

- the graphics card runs **one** job at a time (Blender, cutouts, depth), other jobs two at a time;
- several films in progress on the machine take fair turns;
- during the job, the response of the screen and of the card and free memory are measured every three seconds;
  if the machine gets too slow, the most recent job is stopped cleanly, with exit code 75 and the measurements in
  `/tmp/atelier_watchdog.log`.

After a code 75: lighten the job (fewer samples, smaller frame, coarser terrain) before running it again.
Two rules learned the hard way: never run two renders on the graphics card, never pause a render.
`--direct` bypasses the queue (`atelier --direct preview`): keep it for light jobs.

Settings, as environment variables:

| Variable | Meaning |
|---|---|
| `ATELIER_QUEUE` | force the queue of a job, `gpu` or `cpu`, instead of guessing it from the command |
| `ATELIER_FILM` | the name a job takes its turn under (default: the current folder) |
| `ATELIER_THRESHOLD` | response time, in ms, above which the machine is too slow (1500); setting it also skips the wait at start |
| `ATELIER_REGISTRY` | the file that lists waiting and running jobs (`/tmp/atelier_queue_registry.json`) |
| `ATELIER_LOG` | the log of the watchdog (`/tmp/atelier_watchdog.log`) |
| `ATELIER_INSIDE_QUEUE` | set by the queue for the job it starts: a command queued from inside that job runs at once |

The queue can be shared with another program that keeps the same kind of registry under other words. Describe
that registry in `registry_format.json` in the cache folder (`~/Library/Caches/atelier`, or `ATELIER_CACHE`), or
in the file named by `ATELIER_REGISTRY_FORMAT`: the keys, all optional, are `file`, `waiting`, `running`, `queues`
and `inside`, as explained at the top of `atelier/render/queue.py`.

For a night-long computation: machine plugged in, `caffeinate -i` (already done by `atelier final`), and check
that it is still progressing after the first hour.
