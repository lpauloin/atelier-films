# Atelier

Build films from photos and videos, in Python. Every shot sits on the beats of the music, every frame is a
pure function of time, and a whole film is described in a single file.

Atelier was used to edit a dozen travel and family films of 5 to 16 minutes, in 4K. It contains:

- an **engine**: views (layered photo, dolly, panorama, split screen, video), transitions, animated text;
- **editing on the music**: tempo, beat and bar detection, so cuts always fall in time;
- twenty-one graphic **themes** (dark epic, cut paper, illuminated miniature, bricks, silk and lacquer…), built on shared views;
- animated **route maps** on real coastlines, and a **3D journey** over real terrain (Blender): one map that comes back
  between the stages as the thread of the film, a bus or a boat followed at its real size on its real way, a dive from
  space on real satellite images, flights that land exactly on one of your photos, and a landscape seen from close (water,
  forests, a town, a volcano with its lava, its crater and its simulated plume);
- **checks**: cropped faces, repeated photos, flicker, differences between the preview and the 4K file;
- a resumable **final render** by fingerprinted segments (a correction costs only the segments it touches), and a job queue with a watchdog that keeps the machine from freezing.

## Requirements

- macOS on Apple silicon (video encoding goes through VideoToolbox, photo analysis through Apple Vision);
- Python 3.12 or later, and [FFmpeg](https://ffmpeg.org) (`brew install ffmpeg`);
- optional: [Blender](https://www.blender.org) 4.2 or later for 3D scenes, and the Xcode command line tools
  (`xcode-select --install`) for `atelier index`.

## Install

```bash
git clone https://github.com/lpauloin/atelier-films.git && cd atelier-films
```

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e .
```

With fine cutouts and depth transitions (PyTorch, about 2 GB):

```bash
.venv/bin/pip install -e ".[ai]"
```

Check what is in place:

```bash
.venv/bin/atelier doctor
```

## Try it in two minutes

No photo needed: the demo film is drawn by the program and its music is synthetic.

```bash
atelier demo trial && cd trial
```

```bash
atelier rhythm
```

```bash
atelier preview
```

The film is `trial/trial - preview.mp4`. `atelier sheet` writes one frame per shot to
`work/film_sheet.jpg`: the fastest way to proofread a montage.

## Make a film

A film is a folder, anywhere on disk:

```
My film/
  originals/    photos and videos, flat, never modified
  music/        tracks, as .wav
  visuals/      images you make (illustrations, 3D sequences)
  work/         everything Atelier computes (index, rhythm, caches): safe to delete
  story.py      the montage
  notes.md      decisions, as you go
```

1. `atelier new "My film"`, then copy the photos into `originals/` and the tracks into `music/`.
2. `atelier index`: date, faces, subject, aesthetic score and thumbnail of each photo, then contact sheets
   (`work/sheet_NN.jpg`).
3. `atelier rhythm`: tempo, beats and bars of each track (`work/rhythm.json`).
4. Write `story.py`. As created by `atelier new`, it already edits a first draft from the best photos.
5. `atelier sheet`, `atelier preview`, `atelier verify`, `atelier inspect`; fix; repeat.
6. `atelier final`: 4K in segments (resumable), the sound, then the 1080p version.

All commands run from the film folder. `atelier tools` lists every tool, `atelier tool NAME --help` explains one.

## Write a montage

```python
from atelier.core.montage import P, Chapter
from atelier.themes.bright import FullFrame, Letters, Mosaic


def film():
    opening = [
        P(Letters("NORWAY", "IMG_0412", "summer 2024"), 8),  # title card: 8 beats
        P(FullFrame("IMG_0420", place="Reine"), 4, "luma", 0.8),  # full-frame photo, 0.8 s transition in
        P(Mosaic(["IMG_0431", "IMG_0433", "IMG_0440"]), 8, "bands", 0.6),  # split screen
    ]
    return [Chapter("Opening", "TRACK1", 0, opening)]
```

- a **shot** `P(view, beats, transition, transition seconds)` lasts a number of *beats* of the music;
- a **chapter** `Chapter(name, track, first bar, shots)` plays one track from `music/`;
- a **view** is any object with an `image(t, d, W, H, under)` method that returns a frame: the engine's views,
  a theme's views, or your own.

The full guide (views, transitions, text, videos, framing) is in [docs/montage.md](docs/montage.md), the themes in
[docs/themes.md](docs/themes.md), and complete montages in [examples/](examples).

## Documentation

| | |
|---|---|
| [docs/montage.md](docs/montage.md) | writing a montage: views, transitions, text, videos |
| [docs/themes.md](docs/themes.md) | the themes and what each brings |
| [docs/commands.md](docs/commands.md) | every command, by family |
| [docs/maps-and-3d.md](docs/maps-and-3d.md) | route maps; a 3D journey over real terrain |
| [docs/rendering.md](docs/rendering.md) | checks, final render, job queue and watchdog |
| [docs/method.md](docs/method.md) | what twelve films taught: method, framing, pacing, proofreading |
| [docs/architecture.md](docs/architecture.md) | how the code is built, and why |
| [docs/data.md](docs/data.md) | data to download, sources and licences |
| [CONTRIBUTING.md](CONTRIBUTING.md) | code rules, tests |

## Repository layout

```
atelier/     the Python package: core (engine), views, themes, text, compose, framing, grading, textures, wipes,
             maps, terrain, scenes, media, sheets, image, video, audio, sorting, checks, render
blender/     3D scene scripts by kind (terrain, architecture, bricks, paper…), run inside Blender
swift/       small Apple programs (Vision, machine probe), compiled on demand
template/    the empty film copied by `atelier new`
examples/    complete montages of finished films (without their photos)
tests/       the test suite, its trial montages and its reference frames
docs/        the documentation
data/        elevation, coastlines, textures, models: to download, see docs/data.md
```

## Tests

```bash
.venv/bin/pip install -e ".[dev]" && .venv/bin/pytest
```

The tests build their own demo film. Among other things they render 26 trial montages and compare some 800
frames with reference frames, so that no code change alters a film unnoticed.

## Status

The engine, the themes, the maps and the tools are covered by tests and by reference frames. Every Blender
scene has a thumbnail-size test render (`ATELIER_TEST_BLENDER=1 pytest tests/test_blender_scenes.py`).

## Licence

Code: MIT, see [LICENSE](LICENSE). Fonts (`atelier/fonts`): SIL Open Font License 1.1, see
`atelier/fonts/LICENSE.md`. Downloaded data keeps its own licences: [docs/data.md](docs/data.md).
