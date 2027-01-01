"""The finished film, unattended: rendered in 4K segment by segment, resumed after an interruption, sound, assembly, then a 1080p copy.

    atelier final [NAME] [MONTAGE] [--size 3840x2160] [--processes 3] [--no-1080p] [--output FILE.mp4] [--list] [--light]

    atelier final                                   the film of the current folder, montage story.py
    atelier final "Vietnam 2024"                    another name for the files
    atelier --montage voyage final                  another montage (or: atelier final "Vietnam 2024" voyage)
    atelier final --size 1280x720                   a small trial

- `NAME`: the name of the files written (by default, the name of the film folder);
- `MONTAGE`: the module that defines `film()` (by default `story`, or the one given to `atelier --montage`);
- `--size WxH`, or `--width W --height H`: size of the image, 3840x2160 by default;
- `--processes N`: renders in parallel, 3 by default (in 4K, one process takes 6 to 9 GB of memory);
- `--no-1080p`: do not make the 1080p copy;
- `--output FILE.mp4`: the assembled film goes to this file instead (and no 1080p copy is made): a trial never replaces
  the film already delivered;
- `--list`: only tell which segments would be rendered, and why; nothing is written;
- `--light`: render nothing: join the segments already rendered into a light 1280 x 720 copy with the sound,
  `NAME - light.mp4` (or `--output`). To look at a 4K film on any screen, or to send it, a few minutes after the render.

Writes `NAME - 4K.mp4` in the film folder, then its reduced copy `NAME - 1080p.mp4`. At another size the file is
named after that size (`NAME - 720p.mp4`) and the 1080p copy is only made if the image is larger than 1080p.
The exit code is 0 if the files have exactly the expected number of frames (length of the film x 30).

Resuming: the film is rendered in segments of 120 frames, `work/seg4k/f000.mp4`, `f001.mp4`… (one folder per size:
`work/seg720p` for a trial), each with its fingerprint beside it (`f000.mp4.ok`). Run the same command again after an
interruption or a correction: a segment is kept when its file is complete and its fingerprint is still the one of what
it shows; the others are rendered again, and only those. The film itself is replaced only once the new one is whole.

The fingerprint of a segment covers:
- the shots that show in it or within 2.5 s of it: their view and all its settings, their times, transition, text and
  sound settings, the functions given to them (by their compiled code);
- what those shots read, as far as it can be known: the photos they name (file and index entry), the files and folders
  of `visuals/` they name, and what their view declares (`inputs(W)`; a prepared sequence declares its folder of frames);
- what is common to the whole film: every module of the atelier, the other Python files of the film folder, everything
  the montage defines outside its `film()` function, the rhythm of the music, the size, and the files of `visuals/`
  that no shot was found to read.
So a change inside `film()` (a framing, a title, a photo swapped) renders only the segments it touches, and new frames
of one 3D sequence only those that show it; a change anywhere else renders everything again. Not covered: files read
under `work/` (caches: delete the segment's `.ok` file, or use `atelier patch`, after remaking one) and the data folder.

A shot whose frames are not computed yet (a sequence whose folder is empty) makes its segments wait: the others are
rendered, the command says which are left and ends with code 1 without assembling; run it again when the frames are there.

Prefer it to `atelier 4k` for a long film or heavy views. `atelier final` runs it through the queue and keeps the
Mac awake; leave it plugged in.
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from atelier import project
from atelier.media import ffmpeg

WIDTH, HEIGHT = 3840, 2160
SEGMENT_FRAMES = 120
LIGHT_HEIGHT, LIGHT_MEGABITS = 720, 6  # the light copy (`--light`): its lines, and its bitrate at 1280 x 720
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


def render_segments(todo, processes=PROCESSES, total=None, prints=None):
    """renders the segments in parallel and prints the progress; prints = {segment number: fingerprint}: each segment is marked
    with its fingerprint as soon as it is complete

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
            for s, _ in zip(todo[d : d + batch], ex.map(render_segment, todo[d : d + batch])):
                if prints:
                    mark(s, prints[s[0]])
                done += 1
        spent = time.time() - t
        left = spent / done * (len(todo) - done)
        print(f"{already + done}/{total} segments, {spent:.0f} s" + (f", about {left / 60:.0f} min left" if left > 90 else ""), flush=True)


# ---------- fingerprints: one per segment


END_FADE = 2.5  # seconds before the end of the film from which a frame depends on the length of the film (`montage.frame` fades to black)
MARGIN = 2.5  # seconds: a shot counts for a segment when it shows within this distance of it (a transition reaches into its neighbours)


def code_files(module):
    """the Python files every image depends on: those of the film folder and what was imported from its subfolders, and the
    whole atelier package. The montage module itself is apart: see `montage_frame`"""
    f = set(glob.glob(project.D + "/*.py")) | set(glob.glob(project.A + "/**/*.py", recursive=True))
    for name, m in list(sys.modules.items()):
        file = getattr(m, "__file__", None)
        if file and file.endswith(".py") and os.path.abspath(file).startswith(project.D + os.sep):
            f.add(file)
    return f - {montage_file(module)}


def montage_file(module):
    return f"{project.D}/{module}.py"


def montage_frame(module):
    """the montage module without the body of its `film()` function and without comments: what it defines for all its shots
    (classes, tables, helpers). What `film()` does is read on the shots themselves (see `describe`)"""
    import ast

    try:
        with open(montage_file(module), encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError):
        return ""
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == "film")]
    return ast.dump(tree)


def describe(x, depth=0, seen=None):
    """a value of a shot as plain text-able data, the same from one run to the next: numbers and texts as they are, lists and
    tables item by item, arrays by their content, objects by their class and their attributes, functions by their compiled code,
    their constants and what they captured"""
    seen = seen if seen is not None else set()
    if isinstance(x, str):
        return "'" + x  # a text keeps a mark: it is never taken for a number
    if x is None or isinstance(x, (bool, int, float, bytes)):
        return repr(x)
    if depth > 8 or id(x) in seen:
        return type(x).__name__
    seen = seen | {id(x)}
    if isinstance(x, (list, tuple)):
        return [describe(v, depth + 1, seen) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(repr(describe(v, depth + 1, seen)) for v in x)
    if isinstance(x, dict):
        return sorted((repr(k), describe(v, depth + 1, seen)) for k, v in x.items())
    if type(x).__module__ == "numpy" and hasattr(x, "tobytes"):
        return [str(getattr(x, "shape", "")), str(getattr(x, "dtype", "")), hashlib.md5(x.tobytes()).hexdigest() if getattr(x, "nbytes", 0) < 5e7 else ""]
    code = getattr(x, "__code__", None)
    if code is not None:  # a function: a label, a transition made for one cut
        cells = [c.cell_contents for c in (x.__closure__ or ()) if _filled(c)]
        consts = [describe(c.co_code.hex() if hasattr(c, "co_code") else c, depth + 1, seen) for c in code.co_consts]
        return [
            "function",
            getattr(x, "__qualname__", ""),
            code.co_code.hex(),
            consts,
            list(code.co_names),
            describe(x.__defaults__, depth + 1, seen),
            describe(cells, depth + 1, seen),
            describe(getattr(x, "__self__", None), depth + 1, seen),  # a bound method: the object it belongs to
        ]
    if hasattr(x, "func") and hasattr(x, "args") and hasattr(x, "keywords"):  # functools.partial
        return ["partial", describe(x.func, depth + 1, seen), describe(x.args, depth + 1, seen), describe(x.keywords, depth + 1, seen)]
    d = getattr(x, "__dict__", None)
    if isinstance(d, dict) and not isinstance(x, type) and type(x).__module__ != "builtins":
        return [f"{type(x).__module__}.{type(x).__qualname__}", describe(d, depth + 1, seen)]
    return f"{type(x).__module__}.{getattr(x, '__qualname__', type(x).__qualname__)}"


def _filled(cell):
    try:
        cell.cell_contents
    except ValueError:
        return False
    return True


def _texts(d, out):
    """every text found in a description"""
    if isinstance(d, str):
        if d.startswith("'"):
            out.add(d[1:])
    elif isinstance(d, (list, tuple)):
        for v in d:
            _texts(v, out)
    return out


def visuals_index():
    """{name: [paths]} for every file (by its name without extension) and every folder of visuals/"""
    index = {}
    root = project.D + "/visuals"
    for d, folders, files in os.walk(root):
        for f in folders:
            index.setdefault(f, []).append(f"{d}/{f}")
        for f in files:
            index.setdefault(os.path.splitext(f)[0], []).append(f"{d}/{f}")
    return index


def shot_inputs(shot, description, w, index):
    """the files and folders a shot reads, as far as it can be known: what its view declares (`inputs(W)`), the photos and videos
    of originals/ it names, and the files and folders of visuals/ it names"""
    from atelier.core import photos

    paths = set()
    view = getattr(shot, "view", None)
    f = getattr(view, "inputs", None)
    if callable(f):
        try:
            paths.update(f(w) or ())
        except Exception:  # noqa: BLE001  (a view may need the film prepared before it can answer)
            pass
    for s in _texts(description, set()):
        if s in photos.FILES:
            paths.add(f"{project.D}/originals/{photos.FILES[s]}")
        paths.update(index.get(s, ()))
        if os.sep in s and os.path.exists(s if os.path.isabs(s) else f"{project.D}/{s}"):
            paths.add(s if os.path.isabs(s) else f"{project.D}/{s}")
    return sorted(p for p in paths if isinstance(p, str))


def state(path):
    """the state of a file (size, date), or of a folder (number of files, total size, latest date); "" when it is missing"""
    if os.path.isdir(path):
        stats = [os.stat(f"{d}/{f}") for d, _, files in os.walk(path) for f in files]
        return f"{path}:{len(stats)}:{sum(s.st_size for s in stats)}:{max((int(s.st_mtime) for s in stats), default=0)}"
    if os.path.exists(path):
        s = os.stat(path)
        return f"{path}:{s.st_size}:{int(s.st_mtime)}"
    return f"{path}:"


def common_fingerprint(module, w, h, claimed=()):
    """the fingerprint of what every segment depends on: the code (`code_files`), what the montage defines outside `film()`,
    the rhythm of the music, the size, and every file of visuals/ that no shot was found to read (`claimed`: those found)"""
    rhythm = project.D + "/work/rhythm.json"
    if not os.path.exists(rhythm):
        raise SystemExit(f"the rhythm of the music is missing ({rhythm}): run `atelier rhythm` in the film folder")
    hsh = hashlib.md5()
    for f in sorted(code_files(module) | {rhythm}):
        with open(f, "rb") as content:
            hsh.update(content.read())
    hsh.update(montage_frame(module).encode())
    hsh.update(f"{w}x{h}".encode())
    claimed = [c.rstrip("/") for c in claimed]
    for f in sorted(glob.glob(project.D + "/visuals/**/*", recursive=True)):
        if os.path.isdir(f) or any(f == c or f.startswith(c + "/") for c in claimed):
            continue
        hsh.update(state(f).encode())
    return hsh.hexdigest()


def fingerprints(plan, shots, module, w, h):
    """one fingerprint per segment of the plan: what is common to all (`common_fingerprint`), then, for each shot that shows in
    or near the segment, its description (`describe`: view, settings, times, transition, text) and the state of what it reads
    (`shot_inputs`). Changing one shot in `film()` therefore changes the segments that show it, and no other"""
    from atelier.core import montage, photos

    index = visuals_index()
    described = [describe(vars(p) if hasattr(p, "__dict__") else p) for p in shots]
    inputs = [shot_inputs(p, d, w, index) for p, d in zip(shots, described)]
    framing = [[describe(photos.IDX.get(s)) for s in sorted(_texts(d, set())) if s in photos.IDX] for d in described]
    common = common_fingerprint(module, w, h, {p for i in inputs for p in i if p.startswith(project.D + "/visuals/")})
    out = []
    for s in plan:
        a, b = s[1] / montage.FPS - MARGIN, s[2] / montage.FPS + MARGIN
        near = [i for i, p in enumerate(shots) if p.t1 > a and p.t0 < b]
        end = plan[-1][2] if s[2] / montage.FPS > plan[-1][2] / montage.FPS - END_FADE else 0  # the fade to black depends on where the film ends
        content = [common, s[1], s[2], end, [(described[i], [state(f) for f in inputs[i]], framing[i]) for i in near]]
        out.append(hashlib.md5(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest())
    return out


def marker(segment):
    return segment[8] + ".ok"


def marked(segment, fingerprint):
    """true if the segment was rendered with this fingerprint"""
    try:
        with open(marker(segment)) as f:
            return f.read() == fingerprint
    except OSError:
        return False


def mark(segment, fingerprint):
    """records that the file of the segment was rendered with this fingerprint"""
    with open(marker(segment), "w") as f:
        f.write(fingerprint)


def outdated(plan, prints):
    """deletes the segments whose file was rendered from something else than what the montage shows today, or from an unknown
    state, so that two montages are never mixed; prints = {segment number: fingerprint}; returns those that had a file"""
    had_file = []
    for s in plan:
        if marked(s, prints[s[0]]):
            continue
        if os.path.exists(s[8]):
            had_file.append(s)
            os.remove(s[8])
        if os.path.exists(marker(s)):
            os.remove(marker(s))
    return had_file


def waiting(plan, shots, w):
    """{segment number: names} for the segments that show a shot whose frames are not computed yet (a view whose `ready(W)` is false)"""
    from atelier.core import montage

    late = [(p, getattr(p.view, "name", type(p.view).__name__)) for p in shots if callable(getattr(p.view, "ready", None)) and not p.view.ready(w)]
    out = {}
    for s in plan:
        a, b = s[1] / montage.FPS - MARGIN, s[2] / montage.FPS + MARGIN
        names = sorted({str(n) for p, n in late if p.t1 > a and p.t0 < b})
        if names:
            out[s[0]] = names
    return out


# ---------- assembly


concat_line = ffmpeg.concat_line


def assemble(files, folder, output, sound=None):
    """joins the segments end to end, without encoding them again, with the sound track if one is given; also writes the list folder/l.txt"""
    return ffmpeg.join(files, folder + "/l.txt", output, sound)


def downscale(source, output):
    """the 1920 x 1080 copy of a larger film, sound kept as it is"""
    ffmpeg.run(ffmpeg.to_1080p(source, output), f"writing {output}")
    return output


def light_copy(name, module, w=WIDTH, h=HEIGHT, output=None):
    """the light copy of a film, from its segments rendered at w x h: 720 lines at most, the sound mixed again; returns 0, or 1 if a segment is missing

    Nothing is rendered. Segments that no longer match the montage are used as they are, and counted in a warning."""
    require_tools()
    from atelier.core import montage

    shots, sounds, length = montage.layout(montage.load(module, None))
    if not shots:
        raise SystemExit(f"{module}.film() holds no shot")
    frames = round(length * montage.FPS)
    folder = segments_folder(w, h)
    plan = segments(frames, w, h, module, folder)
    missing = incomplete(plan)
    if missing:
        print(
            f"{plural(len(missing), 'segment')} of {len(plan)} not rendered yet at {w} x {h} ({', '.join(str(s[0]) for s in missing[:12])}{'…' if len(missing) > 12 else ''}): "
            "no light copy. Run `atelier final` first",
            file=sys.stderr,
        )
        return 1
    prints = dict(zip((s[0] for s in plan), fingerprints(plan, shots, module, w, h)))
    old = [s[0] for s in plan if not marked(s, prints[s[0]])]
    if old:
        print(f"{plural(len(old), 'segment')} older than the montage, the code or what they show: the copy shows them as they were rendered", file=sys.stderr)
    sound = None
    if any(os.path.exists(f"{project.D}/music/{s[0]}.wav") for s in sounds):
        sound = folder + "/sound_light.m4a"
        montage.mix_audio(sounds, length, sound, shots)
    target = os.path.abspath(output) if output else f"{project.D}/{name} - light.mp4"
    part = os.path.join(os.path.dirname(target), ".part " + os.path.basename(target))
    lines = min(LIGHT_HEIGHT, h)  # a small trial is not blown up
    lw = round(w * lines / h / 2) * 2
    megabits = max(1, round(LIGHT_MEGABITS * lw * lines / (1280 * 720)))
    ffmpeg.join_reduced([s[8] for s in plan], folder + "/l_light.txt", part, lw, lines, sound, f"{megabits}M")
    os.replace(part, target)
    return report(frames, [target])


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


def render(name, module, w=WIDTH, h=HEIGHT, processes=PROCESSES, copy_1080p=True, output=None, list_only=False):
    """renders the whole film; returns 0 if every file written has the expected number of frames, 1 otherwise

    output: the file of the assembled film, instead of "NAME - SIZE.mp4" in the film folder (no 1080p copy is made then);
    list_only: only say what would be rendered, write and delete nothing
    """
    require_tools()
    from atelier.core import montage

    shots, sounds, length = montage.layout(montage.load(module, None))
    if not shots:
        raise SystemExit(f"{module}.film() holds no shot")
    frames = round(length * montage.FPS)
    folder = segments_folder(w, h)
    os.makedirs(folder, exist_ok=True)
    plan = segments(frames, w, h, module, folder)
    prints = dict(zip((s[0] for s in plan), fingerprints(plan, shots, module, w, h)))
    late = waiting(plan, shots, w)
    if list_only:
        changed = [s for s in plan if not marked(s, prints[s[0]])]
        cut = [s for s in incomplete([s for s in plan if s not in changed])]
        print(f"{name} ({module}.py): {length:.1f} s, {plural(len(plan), 'segment')}, {len(changed) + len(cut)} to render")
        for s in changed + cut:
            why = "waits for " + ", ".join(late[s[0]]) if s[0] in late else "changed or never rendered" if s in changed else "incomplete"
            print(f"  segment {s[0]} ({s[1] / montage.FPS:.0f} to {s[2] / montage.FPS:.0f} s): {why}")
        return 0
    changed = outdated(plan, prints)
    for f in glob.glob(folder + "/f[0-9]*.mp4") + glob.glob(folder + "/f[0-9]*.mp4.ok"):  # segments beyond the end of a film that got shorter
        if f.removesuffix(".ok") not in {s[8] for s in plan}:
            os.remove(f)
    if os.path.exists(folder + "/fingerprint.txt"):  # the single fingerprint of earlier versions: its segments are of unknown state
        os.remove(folder + "/fingerprint.txt")
    todo = [s for s in incomplete(plan) if s[0] not in late]
    done = len(plan) - len(todo) - len([n for n in late if not complete(plan[n])])
    print(f"{name} ({module}.py): {length:.1f} s, {frames} frames at {w} x {h}, {plural(len(plan), 'segment')}, {done} already done", flush=True)
    if changed:
        print(f"{plural(len(changed), 'segment')} no longer match the montage, the code or what they show: rendered again", flush=True)

    if todo:
        montage.prepare(shots, w, h, processes)
        try:
            render_segments(todo, processes, len(plan), prints)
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
    missing = {n: names for n, names in late.items() if not complete(plan[n])}
    if missing:
        names = sorted({x for v in missing.values() for x in v})
        print(
            f"{plural(len(missing), 'segment')} left for later ({', '.join(str(n) for n in sorted(missing))}): the frames of {', '.join(names)} are not computed yet. "
            "The film is not assembled; run the same command again when they are",
            file=sys.stderr,
        )
        return 1

    sound = None
    if any(os.path.exists(f"{project.D}/music/{s[0]}.wav") for s in sounds):
        sound = folder + "/sound.m4a"
        montage.mix_audio(sounds, length, sound, shots)
    else:
        print("no music in music/: silent film")
    target = os.path.abspath(output) if output else film_file(name, w, h)
    part = os.path.join(os.path.dirname(target), ".part " + os.path.basename(target))
    assemble([s[8] for s in plan], folder, part, sound)
    os.replace(part, target)  # a film already there is only replaced by a whole one
    written = [target]
    if copy_1080p and h > 1080 and not output:
        written.append(downscale(target, film_file(name, 1920, 1080)))
    elif copy_1080p and not output:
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
    p.add_argument(
        "--output", metavar="FILE.mp4", help="write the assembled film there instead of the film's own file (a trial that leaves the delivered film alone)"
    )
    p.add_argument("--list", action="store_true", help="only say which segments would be rendered and why; nothing is written")
    p.add_argument("--light", action="store_true", help="render nothing: a light 1280 x 720 copy with the sound, from the segments already rendered")
    a = p.parse_args(argv)
    w, h = requested_size(p, a)
    if a.processes < 1:
        p.error("--processes: at least 1")
    if a.light:
        return light_copy(a.name, a.montage.removesuffix(".py"), w, h, a.output)
    return render(a.name, a.montage.removesuffix(".py"), w, h, a.processes, not a.no_1080p, a.output, a.list)


w = segments_folder()


if __name__ == "__main__":
    sys.exit(main())
