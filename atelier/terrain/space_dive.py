"""Dive from space onto a place of the trip, on real satellite images, down to where a 3D scene or a photo takes over.

    atelier space_dive SCENE [--size 1920x1080] [--frames 0:330] [--trial 0,150,329] [--processes 6] [--output DIR]

The Earth is first seen whole, from the altitude of the weather satellites; the camera slides above the place while
it comes down, the horizon levels out, and the last frame looks straight down from a few tens of kilometres, north
up. Everything is computed here (no Blender): see atelier/terrain/orbit_view.py for what is drawn.

Reads work/scenes/SCENE.json in the film folder; its "dive" settings (defaults in brackets):
  "tiles"      folder of data/ made by `atelier satellite_tiles NAME LAT LON --globe` [required]
  "place"      [lat, lon] above which the dive ends [the centre of the tiles]
  "start"      [lat, lon] above which it begins: some thousands of kilometres away, so that the Earth turns [required]
  "altitudes"  [first, last] in km [38000, 50]
  "roll"       degrees the horizon is tilted by at the start [22]
  "frames"     number of frames [330]
  "sun"        [lat, lon] of the place where the sun is overhead: it sets the hour and the season [required]
  "view"       {"image": a picture in the film folder, north up, "width_km": the width of ground it shows}: the first
               frame of what follows (a 3D scene seen from above), laid on the ground at the end of the dive

Writes visuals/sequences/SCENE/0000.jpg … (another folder: --output); a frame that exists is kept. `--trial` writes
instead one sheet of the frames asked for, work/t/dive_SCENE.jpg, to judge the light before computing everything.

To join a 3D scene without a cut: render its first frame from straight above, give it as "view" with the width of
ground it covers, and end the dive at the altitude from which the field of 40 degrees shows that width
(width / 0.728).
"""

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

from atelier import paths, project
from atelier.terrain import orbit_view, photo_landing


class Dive:
    """A dive described by its settings (the "dive" object of a scenario); images are loaded at the first frame."""

    def __init__(self, settings, film=None):
        self.q = settings
        self.film = film or project.D
        self.n = settings.get("frames", 330)
        self._earth = None

    @property
    def earth(self):
        if self._earth is None:
            q = self.q
            e = orbit_view.Earth(f"{paths.DATA}/{q['tiles']}", q["sun"])
            if q.get("view"):
                im = cv2.imread(os.path.join(self.film, q["view"]["image"]))
                if im is None:
                    raise SystemExit(f"missing picture: {os.path.join(self.film, q['view']['image'])}")
                e.set_view(im, *self.place(e), q["view"]["width_km"])
            self._earth = e
        return self._earth

    def place(self, earth=None):
        return tuple(self.q["place"]) if self.q.get("place") else (earth or self.earth).centre

    def camera(self, t):
        """Return the camera at t (0 to 1)."""
        return orbit_view.dive_camera(t, self.q["start"], self.place(), self.q.get("altitudes", (38000.0, 50.0)), self.q.get("roll", 22.0))

    def frame(self, j, W=1920, H=1080):
        """Return the frame j (0 … frames - 1), BGR uint8."""
        t = j / (self.n - 1)
        speed = 0.0
        if 0 < t < 1:
            e = lambda u: math.log(self.camera(u)[4])
            speed = abs(e(min(1.0, t + 0.5 / (self.n - 1))) - e(max(0.0, t - 0.5 / (self.n - 1))))
        return orbit_view.render(self.camera(max(0.0, t)), self.earth, W, H, speed)


_JOB = {}


def _start(kind, settings, film, out, W, H):
    _JOB.update(tool=kind(settings, film), out=out, W=W, H=H)


def _one(j):
    f = f"{_JOB['out']}/{j:04d}.jpg"
    if not os.path.exists(f):
        cv2.imwrite(f, _JOB["tool"].frame(j, _JOB["W"], _JOB["H"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return j


def run(kind, key, name, argv, processes=6):
    """The command line shared by `space_dive` and `satellite_flight`: read the scenario, then a trial sheet or the frames."""
    import importlib

    doc = importlib.import_module(kind.__module__).__doc__
    p = argparse.ArgumentParser(prog=f"atelier {name}", description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", metavar="SCENE", help="name of the scenario: work/scenes/SCENE.json in the film folder")
    p.add_argument("--size", default="1920x1080", metavar="WxH")
    p.add_argument("--frames", metavar="A:B", help="frames to compute: first:last or a list (default: all)")
    p.add_argument("--trial", metavar="N,N", help="only a sheet of these frames, in work/t/")
    p.add_argument("--processes", type=int, default=processes)
    p.add_argument("--output", metavar="DIR", help="folder of the frames (default: visuals/sequences/SCENE)")
    a = p.parse_args(argv)
    try:
        W, H = map(int, a.size.lower().split("x"))
    except ValueError:
        p.error(f"--size must look like 1920x1080: {a.size}")
    f = f"{project.D}/work/scenes/{a.scene}.json"
    if not os.path.exists(f):
        raise SystemExit(f"missing scenario: {f}")
    settings = json.load(open(f)).get(key)
    if not settings:
        raise SystemExit(f'{f} has no "{key}" settings (see: atelier {name} -h)')
    tool = kind(settings, project.D)
    if a.trial:
        I = [int(v) for v in a.trial.split(",")]
        bad = [i for i in I if not 0 <= i < tool.n]
        if bad:
            raise SystemExit(f"frames go from 0 to {tool.n - 1}: {bad}")
        small = [cv2.resize(tool.frame(i, W, H), (960, 960 * H // W), interpolation=cv2.INTER_AREA) for i in I]
        small += [np.zeros_like(small[0])] * (len(small) % 2)
        os.makedirs(f"{project.D}/work/t", exist_ok=True)
        g = f"{project.D}/work/t/{key}_{a.scene}.jpg"
        cv2.imwrite(g, np.vstack([np.hstack(small[k : k + 2]) for k in range(0, len(small), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("trial", I, "of", tool.n, "->", g)
        return 0
    frames = photo_landing.frame_list(a.frames) if a.frames else list(range(tool.n))
    out = a.output or f"{project.D}/visuals/sequences/{a.scene}"
    os.makedirs(out, exist_ok=True)
    if a.processes <= 1:
        _start(kind, settings, project.D, out, W, H)
        done = map(_one, frames)
        pool = None
    else:
        pool = Pool(a.processes, _start, (kind, settings, project.D, out, W, H))
        done = pool.imap_unordered(_one, frames)
    for k, _ in enumerate(done):
        if k % 30 == 0:
            print(k, "/", len(frames), flush=True)
    if pool:
        pool.close()
        pool.join()
    print(a.scene, round(tool.n / 30, 1), "s at 30 frames per second ->", out)
    return 0


def main(argv=None):
    return run(Dive, "dive", "space_dive", argv)


if __name__ == "__main__":
    sys.exit(main())
