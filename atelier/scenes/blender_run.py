"""Launch the 3D scenes of blender/ from Python: the scenario file, the frames still to render, the job queue, the errors.

A library for the themes and the tools that render image sequences with Blender. A scene script of `blender/` is run
as `blender -b -P script.py -- arguments…`; it reads a scenario (a JSON file) and writes numbered frames. Rendering is
long and loads the graphics card: every run goes through the job queue (render/queue.py), one at a time, and a
sequence is cut into slices so that an interrupted render resumes where it stopped.

    scenario(name, S)                     writes the scenario S as work/bl/<name>.json of the film -> its path
    frame_count(seconds, fps)             number of frames of a sequence
    ranges(n, chunk)                      [(first, last + 1), …]: n frames in slices of `chunk`
    complete(out, frames)                 are all these frames already in the folder `out`?
    command(script, *arguments)           the command of one Blender run (`factory=True`: without the user's add-ons)
    range_commands(script, …)             the commands of a scene whose script takes `scenario out FIRST LAST W H SAMPLES`
    run(*commands)                        ONE turn of the queue for these commands, one after the other -> Result
    render_ranges(script, …)              range_commands, then one turn per slice (or one turn for all the trial frames)
    render_lists(script, …)               for a script that takes `scenario out N,N,N W H SAMPLES`: lists of frames
                                          sized from the measured time, lighter after a stop by the watchdog

A `Result` holds the exit code, the lines worth showing (`lines`: errors, and the markers asked for), `watchdog`
(True when the queue stopped the job before a freeze: exit code 75) and `failed`.

What a scene script prints, and this module reads: `Error` and traceback lines; `TIME s per frame` (render_lists
sizes the next list with it). The queue prints `WATCHDOG` when it stops a job.
"""

import json
import math
import os
import subprocess
import time

from atelier import paths, project

WATCHDOG_CODE = 75  # exit code of a job stopped by the queue before a freeze
ERRORS = ("Error", "  File")  # an output line that contains the first, or starts with the second, is an error line
FRAME = "{:04d}.jpg"  # the name of a rendered frame


class Result:
    """What one turn of the queue gave: `returncode`, `text` (everything printed), `lines` (errors and markers), `errors`."""

    def __init__(self, returncode, text, markers=()):
        self.returncode, self.text = returncode, text
        rows = text.splitlines()
        self.errors = [x for x in rows if ERRORS[0] in x or x.startswith(ERRORS[1])]
        self.lines = [x for x in rows if ERRORS[0] in x or x.startswith(ERRORS[1]) or any(x.startswith(m) or (m == "WATCHDOG" and m in x) for m in markers)]

    @property
    def watchdog(self):
        return self.returncode == WATCHDOG_CODE

    @property
    def failed(self):
        return bool(self.returncode or self.errors)


def scenario(name, S, folder=None):
    """Write the scenario S (a dict) as <folder>/<name>.json and return its path; folder: work/bl of the film by default."""
    folder = folder or project.D + "/work/bl"
    os.makedirs(folder, exist_ok=True)
    f = f"{folder}/{name}.json"
    with open(f, "w") as h:
        json.dump(S, h)
    return f


def frame_count(seconds, fps):
    """Number of frames of a sequence of `seconds` at `fps` (a duration that falls on a frame does not add one)."""
    return math.ceil(seconds * fps - 1e-6)


def ranges(n, chunk):
    """[(first, last + 1), …]: the n frames in slices of `chunk`."""
    return [(i, min(n, i + chunk)) for i in range(0, n, chunk)]


def complete(out, frames, whole=None):
    """True if every frame of `frames` is in the folder `out`; whole(file) -> bool, when being there is not enough (a file cut short)."""
    return all((whole or os.path.exists)(f"{out}/{FRAME.format(i)}") for i in frames)


def whole_jpeg(f, smallest=0):
    """True if the file f is a whole JPEG image: at least `smallest` bytes, and ending with the end-of-image marker."""
    if not os.path.exists(f) or os.path.getsize(f) < max(2, smallest):
        return False
    with open(f, "rb") as h:
        h.seek(-2, 2)
        return h.read() == b"\xff\xd9"


def command(script, *arguments, factory=False):
    """The command of one Blender run: `script` is a path, or a file of blender/ (`paper/popup_book.py`)."""
    path = script if os.path.isabs(script) or os.path.exists(script) else f"{paths.BLENDER}/{script}"
    return ["blender", "-b", *(["--factory-startup"] if factory else []), "-P", path, "--", *(str(a) for a in arguments)]


def range_commands(script, scenario_file, out, n, W, H, samples, chunk=110, images=None, redo=False, whole=None):
    """The commands that render a scene whose script takes `scenario out FIRST LAST W H SAMPLES [--redo]`.

    images=None: the n frames in slices of `chunk`; a slice whose frames are all there is skipped, unless `redo`.
    images=[…]: these single frames only (a negative number counts from the end), always rendered again."""
    if images is None:
        runs = [r for r in ranges(n, chunk) if redo or not complete(out, range(*r), whole)]
    else:
        runs = [(i if i >= 0 else n + i, (i if i >= 0 else n + i) + 1) for i in images]
    return [command(script, scenario_file, out, a, b, W, H, samples, *(["--redo"] if redo or images is not None else [])) for a, b in runs]


def run(*commands, markers=(), queue=None):
    """Run these commands in ONE turn of the job queue, one after the other, and return a `Result`.

    markers: beginnings of the output lines to keep in `Result.lines`, besides the errors; queue: "gpu" or "cpu" to force it."""
    one = list(commands[0]) if len(commands) == 1 else ["zsh", "-c", " ; ".join(" ".join(f"'{x}'" for x in c) for c in commands)]
    env = dict(os.environ, ATELIER_QUEUE=queue) if queue else None
    try:
        r = subprocess.run([*paths.QUEUE, *one], capture_output=True, text=True, env=env)
    except FileNotFoundError:
        raise SystemExit("Blender is missing (`atelier doctor` lists what is installed)") from None
    return Result(r.returncode, r.stdout + r.stderr, markers)


def render_ranges(script, scenario_file, out, n, W, H, samples, chunk=110, images=None, redo=False, pause=0, markers=(), whole=None):
    """Render a scene by slices (see `range_commands`): one turn of the queue per slice; the trial frames `images` all in one turn.

    Stops at the first turn that failed. Return the list of the `Result` of the turns run; pause: seconds left to the
    other jobs after each turn."""
    commands = range_commands(script, scenario_file, out, n, W, H, samples, chunk, images, redo, whole)
    turns = ([commands] if commands else []) if images is not None else [[c] for c in commands]
    results = []
    for turn in turns:
        results.append(run(*turn, markers=markers))
        if results[-1].failed:
            break
        if pause:
            time.sleep(pause)
    return results


def render_lists(script, scenario_file, out, frames, W, H, samples, chunk=110, redo=False, always=False, pause=4, wait=60, report=None):
    """Render the frames `frames` of a scene whose script takes `scenario out N,N,N W H SAMPLES` and prints `TIME s per frame`.

    One list of frames per turn of the queue, sized from the measured time so that a turn stays under two minutes.
    Frames already there are skipped unless `redo` (always=True: every frame is asked once, as for a trial). Stopped once by the watchdog: wait `wait` seconds, then go on with
    half the list and fewer samples; stopped twice: SystemExit(75). A failed run: SystemExit(1).
    report(first, last, result): called after each turn."""
    remaining = [i for i in frames if redo or always or not os.path.exists(f"{out}/{FRAME.format(i)}")]
    step, stops = min(chunk, 30), 0
    while remaining:
        some = remaining[:step]
        r = run(command(script, scenario_file, out, ",".join(map(str, some)), W, H, samples, factory=True), markers=("TIME", "WATCHDOG"))
        if report:
            report(some[0], some[-1], r)
        if r.watchdog:  # cut off before a freeze: wait, lighten the load, and stop for good the second time
            stops += 1
            if stops > 1:
                raise SystemExit(WATCHDOG_CODE)
            time.sleep(wait)
            step, samples = max(5, step // 2), max(8, samples - 4)
            remaining = [i for i in remaining if redo or not os.path.exists(f"{out}/{FRAME.format(i)}")]
            continue
        if r.returncode or any(ERRORS[0] in x for x in r.lines):
            raise SystemExit(1)
        remaining = remaining[len(some) :]
        seconds = [float(x.split()[1]) for x in r.lines if x.startswith("TIME")]
        step = max(5, min(chunk, int(95 / max(seconds[0], 0.1)))) if seconds else step
        if pause:
            time.sleep(pause)
    return out
