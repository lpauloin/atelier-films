"""Render a terrain scene to the end, by slices, through the job queue, starting again at the first missing frame.

    atelier --direct terrain_render SCRIPT SCENARIO.json OUT [--frames FIRST LAST] [--step 1] [--size 960 540]
                                    [--samples 48] [--chunk 30] [--tries 60]

  SCRIPT         a scene of blender/ that takes `scenario out first last W H samples [step]` and writes i0000.jpg …:
                 terrain/landscape.py, terrain/real_terrain.py, terrain/lava_pit.py, nature/prints_on_sand.py
                 (a path, or a file of blender/)
  SCENARIO.json  its scenario; OUT: the folder of the frames
  --frames       first frame and the one after the last; by default from 0 to the last key of the "camera" of the scenario
  --step         render one frame out of n (a quick pass; the others are made by a later run with a smaller step)
  --size         width and height; --samples: Cycles samples
  --chunk        frames per Blender run: after that many the run ends and leaves its turn to the other jobs
  --tries        Blender runs at most: a scene that makes Blender quit now and then still reaches its end

Each Blender run is one turn of the queue (`atelier queue`), hence `--direct`: this tool must not wait in the queue
itself. A frame that is already there is never rendered again, so the tool can be stopped and restarted. It ends
with DONE, or with the frames that are still missing (exit code 1).
"""

import argparse
import json
import os
import sys

from atelier.scenes import blender_run

SMALLEST_FRAME = 2000  # bytes: the scenes take a smaller file for a frame cut short, and render it again


def frame_file(out, i):
    """Return the file of frame i in `out`, .jpg or .png, or None when it is missing or cut short."""
    for ext in ("jpg", "png"):
        f = f"{out}/i{i:04d}.{ext}"
        if os.path.exists(f) and os.path.getsize(f) > SMALLEST_FRAME:
            return f
    return None


def missing(out, first, last, step=1):
    """Return the frames of range(first, last, step) that are not in `out`."""
    return [i for i in range(first, last, step) if frame_file(out, i) is None]


def last_frame(scenario):
    """Return the frame after the last camera key of a scenario."""
    return int(scenario["camera"][-1][0]) + 1


def render(script, scenario_file, out, first, last, step=1, size=(960, 540), samples=48, chunk=30, tries=60, report=print):
    """Render the frames of range(first, last, step); return those still missing after `tries` Blender runs.

    Each run starts at the first missing frame and covers `chunk` frames of the range."""
    for n in range(tries):
        todo = missing(out, first, last, step)
        if not todo:
            break
        a = todo[0]
        b = min(last, a + chunk * step)
        r = blender_run.run(blender_run.command(script, scenario_file, out, a, b, size[0], size[1], samples, step), markers=("WATCHDOG",), queue="gpu")
        left = missing(out, first, last, step)
        report(f"run {n + 1}: frames {a} to {b - 1}, {len(todo) - len(left)} rendered, {len(left)} left" + (" " + " | ".join(r.lines[:3]) if r.lines else ""))
        if r.errors and len(left) == len(todo) and not r.watchdog:
            break  # an error of the scene and not one frame more: trying again would give the same
    return missing(out, first, last, step)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier terrain_render", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("script", metavar="SCRIPT", help="the scene: a path, or a file of blender/ such as terrain/landscape.py")
    p.add_argument("scenario", metavar="SCENARIO.json")
    p.add_argument("out", metavar="OUT", help="the folder of the frames")
    p.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"), help="first frame and the one after the last")
    p.add_argument("--step", type=int, default=1, help="one frame out of n (default 1)")
    p.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"))
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--chunk", type=int, default=30, help="frames per Blender run (default 30)")
    p.add_argument("--tries", type=int, default=60, help="Blender runs at most (default 60)")
    a = p.parse_args(argv)
    first, last = a.frames or (0, last_frame(json.load(open(a.scenario))))
    left = render(a.script, a.scenario, a.out, first, last, a.step, a.size, a.samples, a.chunk, a.tries)
    if left:
        print(f"MISSING {len(left)} frames: {left[:20]}{' …' if len(left) > 20 else ''}")
        return 1
    print(f"DONE {len(range(first, last, a.step))} frames in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
