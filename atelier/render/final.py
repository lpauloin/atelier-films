"""The finished film, unattended: rendered in 4K segment by segment, resumed after an interruption, sound, assembly, then a 1080p copy.

    atelier final [NAME] [MONTAGE] [--size 3840x2160] [--processes 3] [--no-1080p]

    atelier final                                   the film of the current folder, montage story.py
    atelier final "Vietnam 2024"                    another name for the files
    atelier --montage voyage final                  another montage (or: atelier final "Vietnam 2024" voyage)
    atelier final --size 1280x720                   a small trial

- `NAME`: the name of the files written (by default, the name of the film folder);
- `MONTAGE`: the module that defines `film()` (by default `story`, or the one given to `atelier --montage`);
- `--size WxH`, or `--width W --height H`: size of the image, 3840x2160 by default;
- `--processes N`: renders in parallel, 3 by default (in 4K, one process takes 6 to 9 GB of memory);
- `--no-1080p`: do not make the 1080p copy.

Writes `NAME - 4K.mp4` in the film folder, then its reduced copy `NAME - 1080p.mp4`. At another size the file is
named after that size (`NAME - 720p.mp4`) and the 1080p copy is only made if the image is larger than 1080p.
The exit code is 0 if the files have exactly the expected number of frames (length of the film x 30).

Resuming: the film is rendered in segments of 120 frames, `work/seg4k/f000.mp4`, `f001.mp4`… (one folder per size:
`work/seg720p` for a trial). If it is interrupted, run the same command again: complete segments are kept. If the
montage, a module of the atelier, the rhythm or a file of `visuels/` has changed since, the fingerprint kept in
`empreinte.txt` no longer matches and everything is rendered again, so that two montages are never mixed. To render
only a few segments again after a small correction: `atelier patch`.

Prefer it to `atelier 4k` for a long film or heavy views. `atelier final` runs it through the queue and keeps the
Mac awake; leave it plugged in.
"""

import argparse
import glob
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from atelier import project
from atelier.media import ffmpeg

WIDTH, HEIGHT = 3840, 2160
SEGMENT_FRAMES = 120
PROCESSES = 3
SEGMENTS_PER_BATCH = 6  # per process; after that the processes are replaced by new ones (see `render_segments`)
BITRATE_4K = 55  # Mbit/s at 3840 x 2160; other sizes in proportion to their area


# ---------- sizes and names


def size(text):
    """ "3840x2160" -> (3840, 2160); width and height must be even (video encoding requires it)"""
    try:
        w, h = (int(x) for x in text.lower().replace("×", "x").split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}': a size is written WIDTHxHEIGHT, for instance 3840x2160") from None
    check_size(w, h)
    return w, h


def check_size(w, h):
    """stops with a message if the size cannot be encoded"""
    if w < 64 or h < 64 or w % 2 or h % 2:
        raise SystemExit(f"size {w}x{h} is not possible: two even numbers of at least 64 are needed")


def size_name(w, h):
    """the name of a size in file names: "4K", "1080p", "720p", otherwise "1280x544" """
    if (w, h) == (WIDTH, HEIGHT):
        return "4K"
    return f"{h}p" if w * 9 == h * 16 else f"{w}x{h}"


def segments_folder(w=WIDTH, h=HEIGHT):
    """the folder of the segments of an image size: work/seg4k for 4K, work/seg720p…"""
    return f"{project.D}/work/seg{size_name(w, h).lower()}"


def film_file(name, w=WIDTH, h=HEIGHT):
    """the file of the film at this size: "NAME - 4K.mp4" in the film folder"""
    return f"{project.D}/{name} - {size_name(w, h)}.mp4"


def bitrate(w, h):
    """the video bitrate for this size, written the way `montage.segment` expects it ("55M")"""
    return f"{max(4, round(BITRATE_4K * w * h / (WIDTH * HEIGHT)))}M"


def plural(n, word):
    """ "1 segment", "6 segments" """
    return f"{n} {word}" + ("" if n == 1 else "s")


# ---------- segments


def frame_count(file):
    """the number of video frames of a file; 0 if it is missing or cannot be read"""
    return ffmpeg.count_frames(file)


def segments(frames, w, h, module, folder, segment_frames=SEGMENT_FRAMES):
    """how the film is cut: one tuple per segment, as `montage.segment` expects it

    (number, first frame, end frame excluded, width, height, montage module, chapters or None, bitrate, file)
    """
    return [
        (i, x, min(frames, x + segment_frames), w, h, module, None, bitrate(w, h), f"{folder}/f{i:03d}.mp4")
        for i, x in enumerate(range(0, frames, segment_frames))
    ]


def complete(segment):
    """true if the file of the segment exists and holds all its frames"""
    return os.path.exists(segment[8]) and frame_count(segment[8]) == segment[2] - segment[1]


def incomplete(plan):
    """the segments of the plan that are still to be rendered (file missing, or cut while it was being written)"""
    with ThreadPoolExecutor(8) as ex:
        return [s for s, done in zip(plan, ex.map(complete, plan)) if not done]


def render_segment(segment):
    """renders a segment, unless it is already complete; returns its file. Error if the file written does not hold all its frames"""
    if complete(segment):
        return segment[8]
    from atelier.core import montage

    montage.segment(segment)
    n = frame_count(segment[8])
    if n != segment[2] - segment[1]:
        raise RuntimeError(f"segment {segment[0]} ({segment[8]}): {n} frames written instead of {segment[2] - segment[1]}")
    return segment[8]


un = render_segment  # former name, still called by film scripts (exemples/nepal/controles/avance4k.py)


def render_segments(todo, processes=PROCESSES, total=None):
    """renders the segments in parallel and prints the progress

    A new batch of processes every 6 segments per process: the memory held by the views is given back. (Python's
    `max_tasks_per_child` option would do the same, but with Python 3.12 the render then stops without any error.)
    """
    total = total or len(todo)
    already = total - len(todo)
    t = time.time()
    done = 0
    batch = SEGMENTS_PER_BATCH * processes
    for d in range(0, len(todo), batch):
        with ProcessPoolExecutor(processes) as ex:
            done += len(list(ex.map(render_segment, todo[d : d + batch])))
        spent = time.time() - t
        left = spent / done * (len(todo) - done)
        print(f"{already + done}/{total} segments, {spent:.0f} s" + (f", about {left / 60:.0f} min left" if left > 90 else ""), flush=True)


# ---------- fingerprint


def code_files(module):
    """the Python files the image depends on: those of the film folder, the whole atelier package, the montage module
    and what it imported from the subfolders of the film"""
    f = set(glob.glob(project.D + "/*.py")) | set(glob.glob(project.A + "/**/*.py", recursive=True))
    for name, m in list(sys.modules.items()):
        file = getattr(m, "__file__", None)
        if file and file.endswith(".py") and (name == module or os.path.abspath(file).startswith(project.D + os.sep)):
            f.add(file)
    return f


def fingerprint(module=None):
    """the fingerprint of everything that makes the image: the code (see `code_files`), the rhythm of the music, and the
    name, size and date of every file of visuels/. To be computed once the montage is loaded"""
    rhythm = project.D + "/work/rythme.json"
    if not os.path.exists(rhythm):
        raise SystemExit(f"the rhythm of the music is missing ({rhythm}): run `atelier rhythm` in the film folder")
    h = hashlib.md5()
    for f in sorted(code_files(module or project.MONTAGE) | {rhythm}):
        with open(f, "rb") as content:
            h.update(content.read())
    for f in sorted(glob.glob(project.D + "/visuels/**/*", recursive=True)):
        s = os.stat(f)
        h.update(f"{f}{s.st_size}{int(s.st_mtime)}".encode())
    return h.hexdigest()


empreinte = fingerprint  # former name


def keep_or_clear(folder, module):
    """compares the fingerprint of the montage with the one of the segments of the folder; if it has changed, deletes the segments. Returns true if they are kept"""
    os.makedirs(folder, exist_ok=True)
    file = folder + "/empreinte.txt"
    e = fingerprint(module)
    if os.path.exists(file):
        with open(file) as kept:
            if kept.read() == e:
                return True
    old = glob.glob(folder + "/f[0-9]*.mp4")
    for f in old:
        os.remove(f)
    with open(file, "w") as out:
        out.write(e)
    if old:
        print(
            f"the montage, the atelier, the rhythm or the visuals have changed: {plural(len(old), 'segment')} deleted, everything is rendered again", flush=True
        )
    return False


# ---------- assembly


concat_line = ffmpeg.concat_line  # former place of this function


def assemble(files, folder, output, sound=None):
    """joins the segments end to end, without encoding them again, with the sound track if one is given; also writes the list folder/l.txt"""
    return ffmpeg.join(files, folder + "/l.txt", output, sound)


def downscale(source, output):
    """the 1920 x 1080 copy of a larger film, sound kept as it is"""
    ffmpeg.run(ffmpeg.to_1080p(source, output), f"writing {output}")
    return output


def require_tools():
    """stops with a message if ffmpeg or ffprobe is missing"""
    ffmpeg.require("ffmpeg", "ffprobe")


def report(expected, files):
    """prints the number of frames of each file written; returns 0 if they all have the expected number, 1 otherwise"""
    counts = [(os.path.basename(f), frame_count(f)) for f in files]
    print(f"done: {expected} frames expected; " + "; ".join(f"{n} in {f}" for f, n in counts))
    wrong = [f for f, n in counts if n != expected]
    if wrong:
        print(f"ERROR: wrong number of frames in {', '.join(wrong)}", file=sys.stderr)
    return 1 if wrong else 0


# ---------- the film


def render(name, module, w=WIDTH, h=HEIGHT, processes=PROCESSES, copy_1080p=True):
    """renders the whole film; returns 0 if every file written has the expected number of frames, 1 otherwise"""
    require_tools()
    from atelier.core import montage

    shots, sounds, length = montage.etaler(montage.charger(module, None))
    if not shots:
        raise SystemExit(f"{module}.film() holds no shot")
    frames = round(length * montage.FPS)
    folder = segments_folder(w, h)
    keep_or_clear(folder, module)
    plan = segments(frames, w, h, module, folder)
    todo = incomplete(plan)
    print(
        f"{name} ({module}.py): {length:.1f} s, {frames} frames at {w} x {h}, {plural(len(plan), 'segment')}, {len(plan) - len(todo)} already done", flush=True
    )

    if todo:
        montage.preparer(shots, w, h, processes)
        try:
            render_segments(todo, processes, len(plan))
        except BrokenProcessPool:
            print(
                "a render process was stopped by the system (memory full?). Run the same command again: complete segments are kept; "
                "if it happens again, add --processes 2",
                file=sys.stderr,
            )
            return 1
        except BaseException:
            print("render interrupted. Once the error is fixed, run the same command again: complete segments are kept", file=sys.stderr)
            raise

    sound = None
    if any(os.path.exists(f"{project.D}/musique/{s[0]}.wav") for s in sounds):
        sound = folder + "/son.m4a"
        montage.son(sounds, length, sound, shots)
    else:
        print("no music in musique/: silent film")
    film = assemble([s[8] for s in plan], folder, film_file(name, w, h), sound)
    written = [film]
    if copy_1080p and h > 1080:
        written.append(downscale(film, film_file(name, 1920, 1080)))
    elif copy_1080p:
        print(f"no 1080p copy: the film is rendered at {w} x {h}")
    code = report(frames, written)
    if code:
        print(f"delete {folder} and run the command again", file=sys.stderr)
    return code


def requested_size(p, a):
    """the size of the image from --size, or --width and --height (one follows from the other in 16:9), or 4K"""
    if a.size:
        if a.width or a.height:
            p.error("give --size, or --width and --height, not both")
        return a.size
    if not (a.width or a.height):
        return WIDTH, HEIGHT
    w = a.width or round(a.height * 16 / 9 / 2) * 2
    h = a.height or round(a.width * 9 / 16 / 2) * 2
    check_size(w, h)
    return w, h


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier final", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?", default=project.NAME, help="name of the files written (default: the name of the film folder)")
    p.add_argument("montage", nargs="?", default=project.MONTAGE, help="montage module, without .py (default: story, or the one given to atelier --montage)")
    p.add_argument("--size", type=size, metavar="WxH", help=f"size of the image ({WIDTH}x{HEIGHT} by default)")
    p.add_argument("--width", type=int, help="width of the image, if --size is not given")
    p.add_argument("--height", type=int, help="height of the image, if --size is not given")
    p.add_argument("--processes", type=int, default=PROCESSES, help=f"renders in parallel ({PROCESSES} by default)")
    p.add_argument("--no-1080p", action="store_true", help="do not make the 1080p copy")
    a = p.parse_args(argv)
    w, h = requested_size(p, a)
    if a.processes < 1:
        p.error("--processes: at least 1")
    return render(a.name, a.montage.removesuffix(".py"), w, h, a.processes, not a.no_1080p)


w = segments_folder()  # former name of the 4K segments folder, still read by film scripts


if __name__ == "__main__":
    sys.exit(main())
