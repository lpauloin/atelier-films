"""Render every 3D sequence of a film at full size, one after the other, overnight.

    atelier --direct night_render LIST.json [--frames 0,40]

Put `caffeinate -i` in front of the command so that the Mac does not go to sleep before the end.

  LIST.json   [{"nom": "x_final", "script": "path/scene.py", "scenario": "path/scenario.json", "tranche": 80}, …]
              the scenario must hold "duree" (seconds); "tranche" is the number of frames per Blender run
              (80 by default, 40 for a heavy scene)
  --frames    a trial: render only these frames, into work/hd/essai_<nom>, and measure the time per frame.
              Do it BEFORE leaving for the night. (`--images` is the former name of this option.)

Writes visuels/<nom>_4k/0000.jpg … in the film folder (1920 x 1080, 24 samples: enough for a 4K film), and a copy
of each scenario at 30 frames per second in work/hd/.

Each Blender run goes through the queue and its watchdog (`atelier queue`): hence `--direct`, so that this tool
does not wait in the queue itself. It can be restarted: complete frames are kept. Each run is tried four times. It ends with DONE or with the list of what is
missing (exit code 1). It fits the scenes of blender/bricks/ (arguments:
scenario output first_frame last_frame width height samples).
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

from atelier import project

D = project.D
WIDTH, HEIGHT, SAMPLES = 1920, 1080, 24
W, H, SPP = WIDTH, HEIGHT, SAMPLES  # former names
FPS = 30
CHUNK = 80  # frames per Blender run, unless the list says otherwise
TRIES = 4
SMALLEST_FRAME = 5000  # bytes: a smaller file is not a finished frame


def is_complete(f):
    """Return True if the file f is a whole JPEG image: big enough, and ending with the end-of-image marker."""
    if not os.path.exists(f) or os.path.getsize(f) < SMALLEST_FRAME:
        return False
    with open(f, "rb") as h:
        h.seek(-2, 2)
        return h.read() == b"\xff\xd9"


bonne = is_complete


def render(sequences, frames=None):
    """Render the sequences of the list; `frames`: only these frame numbers, as a trial. Return the list of (name, run) that failed."""
    J = project.D + "/work/hd"
    os.makedirs(J, exist_ok=True)
    failed = []
    t0 = time.time()
    for q in sequences:
        name, chunk = q["nom"], q.get("tranche", CHUNK)
        S = json.load(open(q["scenario"]))
        S["fps"] = FPS
        N = math.ceil(S["duree"] * FPS - 1e-6)
        f = f"{J}/{name}.json"
        json.dump(S, open(f, "w"))
        o = f"{project.D}/visuels/{name}_4k" if frames is None else f"{J}/essai_{name}"
        t1 = time.time()
        runs = [(i, min(N, i + chunk)) for i in range(0, N, chunk)] if frames is None else [(min(i, N - 1), min(i, N - 1) + 1) for i in frames]
        ready = lambda r: all(is_complete(f"{o}/{i:04d}.jpg") for i in range(*r))
        for r in runs:
            for _ in range(TRIES):
                if ready(r):
                    break
                e = subprocess.run(
                    [*project.QUEUE, "blender", "-b", "-P", q["script"], "--", f, o, str(r[0]), str(r[1]), str(WIDTH), str(HEIGHT), str(SAMPLES)],
                    capture_output=True,
                    text=True,
                    env=dict(os.environ, ATELIER_FILE="carte"),
                )
                if not ready(r):
                    print("RETRY", name, r, e.returncode, [l for l in (e.stdout + e.stderr).splitlines() if "Error" in l or "GARDE" in l][:3], flush=True)
                    time.sleep(5 if frames else 60)
            else:
                if not ready(r):
                    failed.append((name, r))
        n = sum(r[1] - r[0] for r in runs)
        print(f"{name} {n}/{N} frames, {time.time() - t1:.0f} s, {(time.time() - t1) / n:.2f} s per frame, total {(time.time() - t0) / 60:.0f} min", flush=True)
    return failed


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier night_render", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("list", metavar="LIST.json", help="the sequences to render")
    p.add_argument("--frames", "--images", metavar="N,N…", help="trial: render only these frames and measure the time")
    a = p.parse_args(argv)
    if not os.path.isfile(a.list):
        raise SystemExit(f"list of sequences not found: {os.path.abspath(a.list)}")
    try:
        sequences = json.load(open(a.list))
        frames = [int(v) for v in a.frames.split(",")] if a.frames else None
    except ValueError as e:
        raise SystemExit(f"unreadable list or frame numbers: {e}") from None
    for q in sequences:
        for k in ("nom", "script", "scenario"):
            if k not in q:
                raise SystemExit(f"{a.list}: a sequence has no '{k}': {q}")
        for k in ("script", "scenario"):
            if not os.path.isfile(q[k]):
                raise SystemExit(f"{a.list}: {k} of '{q['nom']}' not found: {os.path.abspath(q[k])}")
    failed = render(sequences, frames)
    print("DONE" if not failed else f"DONE, WITH MISSING FRAMES {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
