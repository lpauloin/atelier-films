# Contributing to Atelier

## Development install

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/pytest
```

The suite takes about a minute. `pytest -m "not slow"` skips the video renders, `pytest -m "not data"` the tests
that need the `data/` folder.

## How the code is organized

| Folder | Content |
|---|---|
| `atelier/project.py`, `paths.py` | the current film; Atelier's own folders |
| `atelier/cli.py`, `compat.py` | the `atelier` command; the French module names from before the translation |
| `atelier/core/` | the engine, the montage on the music, photos and layers (see below) |
| `atelier/themes/` | one file per graphic world; a theme configures the engine for the whole process |
| `atelier/views/`, `compose/`, `framing/`, `text/`, `grading/`, `textures/`, `wipes/` | what the themes share, sorted by function: views, compositing, framing, lettering, colour, procedural textures, transitions |
| `atelier/media/`, `sheets/` | libraries: the one place that runs ffmpeg (probing, frames, encoding, loudness); the contact-sheet builder |
| `atelier/image/`, `video/`, `audio/` | preparing and finishing pictures, videos, sound |
| `atelier/maps/` | 2D route maps |
| `atelier/terrain/` | real terrain, roads, camera flights, preparing 3D scenes |
| `atelier/sorting/` | contact sheets, selection, cutouts |
| `atelier/checks/` | checks before and after a render |
| `atelier/render/` | final render, job queue and watchdog (`queue.py`) |
| `atelier/fonts/` | the fonts shipped with the package |
| `blender/` | scripts run INSIDE Blender (`blender -b -P …`); they do not import the package |
| `swift/` | small Apple programs (Vision, machine probe), compiled on demand |
| `tests/` | `montages/` = trial montages, `references/` = expected frames |

`atelier/core/`, one module per function:

| Module | Content |
|---|---|
| `engine.py` | the front door: it hands on every view and function below, and forwards the hooks to `settings` |
| `settings.py` | what a theme plugs in for the whole process: `BANDES`, `FINIR`, `CINE`, `RATIO`, `POLICES`, `EXTRA`, `FPS`, `D` |
| `photo_views.py`, `screen_views.py`, `video_views.py`, `depth_views.py`, `relief_view.py` | the views, by kind: one photo (Photo, Slide, Dolly, Pano); the screen (Black, Split, Burst); video (Video, Clip); depth (Visual, Diorama); the relief map |
| `typeset.py`, `lighting.py`, `finishing.py`, `blends.py`, `tweens.py`, `view_keys.py` | text; glow, dust, bloom, rays; the finish of every frame; overlay and named transitions; easing curves; cache names of the classes |
| `montage.py` | shots laid on the beats, the frame at time t, the sound, the render |
| `photos.py`, `layers.py`, `inpaint.py` | the photos of the film: index, grading, framing; a photo prepared in layers; filling the hole behind a subject |
| `transitions.py`, `effects.py`, `gags.py` | transitions that use the content of both photos; comic-strip effects; visual gags |

A module name is unique in the whole package (`compat.modules()` refuses two modules of the same name): the French
aliases and `atelier tool NAME` rely on it.

## Rules of a tool

A tool is a module run with `atelier NAME …` (or `python -m atelier.<package>.<name>`).

1. **The module docstring says it all.** First line: what the tool does, in one sentence, without the file name.
   Then a usage block starting with `atelier …`, the arguments, what is written and where. `atelier tools` prints
   that first line.
2. **Nothing runs at import.** The work is in functions; the module ends with

   ```python
   def main(argv=None):
       ...

   if __name__ == "__main__":
       sys.exit(main())
   ```

   `main` reads its arguments with `argparse` (`prog="atelier NAME"`), returns 0 when all is well and another
   code otherwise.
3. **The film and the montage come from `project`.** `project.D` is the film folder, `project.chapters()` returns
   the chapters of the chosen montage (`atelier --montage other …` for another one). No tool imports the montage
   module by name.
4. **Atelier's own paths come from `paths`** (`paths.DATA`, `paths.BLENDER`, `paths.FONTS`, `paths.QUEUE`). Never
   `__file__`, never an absolute path of one machine.
5. **A user mistake gives a message, not a traceback.** Missing file, missing argument, rhythm not computed yet:
   `raise SystemExit("what is missing, and the command that makes it")`.
6. **Every heavy job goes through the queue**: `subprocess.run([*paths.QUEUE, "blender", …])`. Never two renders
   on the graphics card.
7. **Every size in pixels depends on the width or height of the frame**, otherwise the effect differs between the
   preview (720p) and the film (4K).
8. **A silent fallback is a trap.** At full size, a missing image stops the computation.

## Language

- Code, names, messages and documentation are in English.
- French names from before the translation stay as aliases: module names (`atelier/compat.py`), public classes
  and functions (`Chapitre = Chapter`, right under the definition), commands. Do not remove them: existing
  montages use them.
- Three things stay French on purpose: argument names of the montage language (`vue`, `temps`, `dessus`…), file
  and folder names inside a film (`originaux/`, `work/rythme.json`…), and the view names of the style modules.

## Style

- `ruff format` (160 columns) and `ruff check` pass; the configuration is in `pyproject.toml`.
- A public function has a one-line docstring saying what it returns.
- Themes (`atelier/themes/`) are the graphic journal of the films made: add to them, do not rewrite them.

## Tests

- `tests/conftest.py` builds a demo film (drawn photos, synthetic music): no test needs a real photo. Fixtures:
  `film` (its folder), `env` (environment for a subprocess), `run("verify")` (runs `atelier --direct verify` on
  that film).
- A tool has at least one test that runs it on that film and checks what it writes.
- An intended change of rendering: `ATELIER_REDO=1 pytest tests/test_references.py`, then look at the frames.
- A translation or a cleanup that must not change behaviour: `python dev/same_code.py FILE…` checks that only
  comments and docstrings changed since the last commit.
