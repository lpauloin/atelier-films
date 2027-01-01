# Architecture

## A frame is a function of time

The engine has no stateful timeline: `montage.frame(shots, T, t, W, H)` computes the frame at instant `t` from
the list of shots, and nothing else. Consequences:

- any frame can be computed alone (contact sheets, checks, resuming a render);
- the film is computed in parallel segments, in separate processes, then joined without re-encoding;
- the same description gives the 720p preview and the 4K film: only `W` and `H` change. Hence the rule of
  relative sizes, and the `compare` tool that looks for what differs between the two.

## The package, by function

| Package | What it holds |
|---|---|
| `atelier.core` | the engine (views, text, light, finish, transitions), the montage on the music, photos and layers |
| `atelier.themes` | the graphic worlds: one module per look, which sets the engine and adds its views |
| `atelier.views`, `compose`, `framing`, `text`, `grading`, `textures`, `wipes` | what the themes share: views, compositing, framing, lettering, colour, procedural textures, transitions |
| `atelier.media`, `sheets` | libraries: ffmpeg (probing, frames, encoding, loudness), contact sheets |
| `atelier.image`, `video`, `audio` | tools that prepare and finish pictures, videos, sound |
| `atelier.maps`, `terrain`, `scenes` | 2D route maps; real terrain and camera flights; launching the 3D scenes of `blender/` and handling their frames |
| `atelier.sorting`, `checks`, `render` | choosing the photos; checks before and after a render; final render and job queue |

## The engine, by function

`atelier.core.engine` is the front door that montages and themes import (`from atelier.core.engine import *`).
It holds no code of its own: each family lives in its module, and the engine hands on every name.

| Module | What it holds |
|---|---|
| `photo_views` | Photo (in layers), Slide, Dolly, Pano |
| `screen_views` | Black, Split, Burst |
| `video_views` | Video, Clip, and `video_path` (a video is named by its file in `originals/`) |
| `depth_views` | Visual, Diorama |
| `relief_view` | ReliefMap |
| `typeset` | fonts, `write_text`, `label`, `pin` |
| `lighting` | `glow`, `dust`, `bloom`, `rays` |
| `finishing` | `finish`, applied to every frame |
| `blends` | `overlay`, `transition(A, B, e, kind)` |
| `tweens`, `view_keys` | easing curves; the name of a class in cache keys |
| `settings` | the hooks of the themes |

The hooks (`BANDS`, `FINISH`, `CINE`, `RATIO`, `FONTS`, `EXTRA`, `FPS`, `D`) are kept in ONE place,
`atelier.core.settings`, and the code that draws reads them there at the moment it draws (`settings.BANDS`, never
`from settings import BANDS`). A theme writes `engine.BANDS = 2.35`: the engine module forwards these eight
names, for reading and for assigning, so `engine.BANDS` and `settings.BANDS` are one variable. View classes are defined in their own module and nowhere else: that is the name a worker process looks
them up by when the render sends it a view.

## One process, one film

`atelier.project` fixes the film at first import: its folder (`project.D`, the current directory or the
`ATELIER_PROJECT` variable) and its montage (`project.MONTAGE`). Modules that depend on it read their files at
that moment (`photos` reads the index) or on first use (`montage.R`, the rhythm). A theme configures the engine
for the whole process. It is the model of a settings file: simple, and enough since every command is a process.
It does forbid editing two films in one process: the tests therefore start one subprocess per theme.

## The command

`atelier <command>` (atelier/cli.py) runs each tool in its own process (`python -m atelier.<package>.<tool>`),
through the job queue when it is heavy. A tool is an ordinary module with `main(argv=None)`: the rules are in
[CONTRIBUTING.md](../CONTRIBUTING.md).

## The job queue and the watchdog

`atelier.render.queue` serializes the heavy jobs of every film in progress on the machine: one slot for the
graphics card, two for the rest, fair turns between films. During a job it measures the response time of the
screen and of the card, and free memory, and cleanly stops the most recent job before the machine freezes
(exit code 75). See [rendering.md](rendering.md).

## Caches

Everything slow is computed once in the film's `work/` folder, in sub-folders made when something is first written
there, under a key made of the name and the settings:
photo layers (`work/layers`), depth maps (`visuals/depth`), video segments (`work/seg`, `work/seg4k`).
`work/` can be deleted without losing anything but time. The final render keeps, beside each segment, a fingerprint of
what it shows and of the code: a segment that no longer matches is rendered again rather than mixed with the new ones.

## Blender

3D scenes are standalone scripts in `blender/`, sorted by what they show (`terrain/`, `bricks/`, `paper/`, `lanterns/`…;
shared helpers in `blender/lib/`; the list is in [blender/README.md](../blender/README.md)), run with
`blender -b -P script.py -- scenario.json …`. They do
not import the package (Blender has its own Python): they receive a JSON scenario written by the montage or by a
tool of `atelier/terrain`, and write frames that `Sequence` views replay. The camera of the scenario is the same on
both sides: that is what lets a real photo be laid, to the pixel, into a computed frame.

## Tests

`tests/conftest.py` builds a reproducible demo film (atelier/demo.py). `tests/test_references.py` renders the
trial montages of `tests/montages` and compares their frames with the reduced references of `tests/references`:
the safety net that lets the code be reorganized without changing a film.
