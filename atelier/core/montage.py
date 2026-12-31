"""The montage: lay the shots on the beats of the music, compute the frames, mix the sound.

A montage is a Python module in the folder of the film (`story.py` by default) that defines `film()` and
returns a list of `Chapter`. Each chapter has one piece of music and a series of shots `P`; a shot lasts a
number of BEATS of that music (not seconds): the cuts therefore always fall on the beat.

    from atelier.core.montage import P, Chapter
    from atelier.themes.dark_epic import FullFrame, Titre

    def film():
        return [Chapter("Ouverture", "MUSIQUE", 0, [P(Titre("photo1", "MON FILM"), 8), P(FullFrame("photo2"), 4, "fondu", .8)])]

On the command line (this is what `atelier sheet`, `atelier preview` and `atelier 4k` run):

    python -m atelier.core.montage [--preview] [--sheet] [--mute] [--chapter 0,2] [--output film.mp4] [--montage module]

- `--sheet`: one frame per shot -> work/film_sheet.jpg;
- `--preview`: 1280 x 720, otherwise 3840 x 2160;
- `--chapter 0,2`: only these chapters (numbered from 0);
- `--mute`: without the sound; a film with a piece of music missing from music/ comes out mute as well.

The former options still work: --preview (--preview), --sheet (--sheet), --mute (--mute), --chapter (--chapter),
--sortie (--output), --film (--montage), --processes (--processes).

The rhythm of the music (work/rhythm.json) comes from `atelier rhythm`; `R` gives it, read on first use.

In a program: layout(load()) -> shots, sounds, duration; frame(shots, duration, t, W, H) -> one frame;
render(...) -> the film. The former French names still work: Chapter (Chapter), layout (layout), shot_frame
(shot_frame), passage (blend), image (frame), charger (load), views (views), preparer (prepare), son (mix_audio),
sheet (contact_sheet), render (render). Parameter and attribute names (view, beats, tr, dt, name, cote, text, over,
halo, specks, bruit...) are the ones the montages are written with: `P` and `Chapter` explain them.
"""

import argparse
import bisect
import json
import math  # noqa: F401  (handed on to the montages that do `from montage import *`)
import os
import subprocess  # noqa: F401  (handed on to the montages, like math)
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from atelier import project
from atelier.core.engine import *
from atelier.core.screen_views import panel_box as _panel_box
from atelier.media import ffmpeg as _ffmpeg  # with an underscore: `from montage import *` does not hand these on
from atelier.media import lufs as _lufs
from atelier.sheets import contact_sheet as _sheets


class _Rhythm(dict):
    """work/rhythm.json, read on first use: {music: {"bpm", "duration" (duration in s), "beats": [time of each beat], "bars": [time of each bar]}}"""

    _loaded = False

    def _read(s):
        if not s._loaded:
            f = D + "/work/rhythm.json"
            if not os.path.exists(f):
                raise SystemExit(f"the rhythm of the music is missing ({f}): run `atelier rhythm` in the folder of the film")
            s._loaded = True
            s.update(json.load(open(f)))
        return s

    def __getitem__(s, k):
        s._read()
        if k not in dict.keys(s):
            raise SystemExit(
                f"music '{k}' is not in the rhythm file; known: {', '.join(sorted(dict.keys(s))) or 'none'}. Put {k}.wav in music/ then run `atelier rhythm`"
            )
        return dict.__getitem__(s, k)

    def __contains__(s, k):
        return dict.__contains__(s._read(), k)

    def __iter__(s):
        return dict.__iter__(s._read())

    def __len__(s):
        return dict.__len__(s._read())

    def keys(s):
        return dict.keys(s._read())

    def values(s):
        return dict.values(s._read())

    def items(s):
        return dict.items(s._read())

    def get(s, k, d=None):
        return dict.get(s._read(), k, d)


R = _Rhythm()


class P:
    """One shot of the film.

    view    : what is seen (a view of the engine or of a style: it has a method `image(t, d, W, H, under)`);
    beats  : duration, in beats of the music of the chapter;
    tr, dt : entry transition ("coupe" cut, "fondu" dissolve, "glisse", "monte", "zoom", "soleil", those of the
             style, or a callable object such as `transitions.Through()`) and its duration in seconds;
    name, cote : label shown on screen, on the left ("g") or on the right ("d");
    text(o, t, remaining)  : drawing slipped BEHIND the cut-out subject; over(o, t, remaining): drawing over everything
                          (o: the frame, t: seconds since the shot started, remaining: seconds left);
    halo, specks : light (arguments of `glow`) and dust (strength); bruit = (sound file, start in s, gain in dB) played under the shot.

    `layout` then adds t0 and t1 (start and end in the film, in seconds), step (duration of one beat) and chap (name of the chapter).
    """

    def __init__(s, view, beats, tr="cut", dt=0.42, name=None, side="g", text=None, over=None, halo=None, specks=0.0, sound=None):
        s.view, s.beats, s.tr, s.dt, s.name, s.side, s.text, s.over, s.halo, s.specks, s.sound = (
            view,
            beats,
            tr,
            dt,
            name,
            side,
            text,
            over,
            halo,
            specks,
            sound,
        )


class Chapter:
    """A series of shots on one piece of music.

    name: name of the chapter; music: name of the file in music/ without .wav (kept as `mus`); m0: number of the
    bar where the piece is entered; shots: the shots; fin, entree: fade-out and fade-in of the sound, in seconds;
    gain: volume in dB; crossfade: seconds of true cross-fade with the previous piece.
    """

    def __init__(s, name, music, m0, shots, end=1.2, entry=0.05, gain=0.0, crossfade=0.0):
        s.name, s.mus, s.m0, s.shots, s.end, s.entry, s.gain, s.crossfade = name, music, m0, shots, end, entry, gain, crossfade


def layout(chapters):
    """Lay the chapters on the beats of their music.

    -> the shots with absolute t0/t1, the sounds = (file, start in the music, start in the film, duration, fade-in, fade-out, gain, cross-fade),
    and the total duration in seconds.
    """
    T, L, S = 0.0, [], []
    for c in chapters:
        r = R[c.mus]
        b = r["beats"]
        if not 0 <= c.m0 < len(r["bars"]):
            raise SystemExit(f"chapter '{c.name}': the starting bar {c.m0} does not exist in {c.mus} ({len(r['bars'])} bars)")
        i = min(range(len(b)), key=lambda k: abs(b[k] - r["bars"][c.m0]))
        d0 = b[i]
        k = i
        step = (b[-1] - b[0]) / (len(b) - 1)
        tb = lambda j: b[j] if j < len(b) else b[-1] + (j - len(b) + 1) * step
        for p in c.shots:
            p.t0 = T + tb(k) - d0
            k += p.beats
            p.t1 = T + tb(k) - d0
            p.step = step
            p.chapter = c.name
            L.append(p)
        duration = tb(k) - d0
        if d0 + duration > r["duration"] + 0.3:
            print(f"!! {c.name}: music too short ({d0 + duration:.1f} > {r['duration']:.1f})")
        S.append((c.mus, d0, T, duration, c.entry, c.end, c.gain, c.crossfade))
        T += duration
    for i, p in enumerate(L):  # a view may ask for its neighbors (terrain/flight.py: the photo we come out of, the one we go into)
        if hasattr(p.view, "link_shots"):
            p.view.link_shots(L[i - 1] if i else None, p, L[i + 1] if i + 1 < len(L) else None)
    return L, S, T


def shot_frame(p, t, W, H):
    """The frame of shot p alone at time t of the film: its view, then halo, dust, drawing on top and label."""
    d = p.t1 - p.t0 + 0.5
    u = max(0.0, t - p.t0 + 0.25)
    rest = p.t1 - t
    o = p.view.image(u, d, W, H, (lambda o, _: p.text(o, t - p.t0, rest)) if p.text else None)
    if p.halo:
        o = glow(o, *p.halo)
    if p.specks:
        o = dust(o, t, p.specks)
    if p.over:
        o = p.over(o, t - p.t0, rest)
    if p.name:
        o = label(o, p.name, t - p.t0, rest, W, H, p.side)
    return o


def blend(a, b, t, e, W, H):
    """The frame at time t of the transition from shot a to shot b, e going from 0 to 1."""
    A, B = shot_frame(a, t, W, H), shot_frame(b, t, W, H)
    return b.tr(a, b, A, B, t, min(1.0, max(0.0, e)), W, H) if callable(b.tr) else transition(A, B, e, b.tr)


def frame(L, T, t, W, H):
    """The frame of the film at time t (seconds): the shot or the transition under way, the finish, the fades from and to black at both ends.

    L, T: the shots and the duration given by `layout`. A pure function of t: any frame can be computed alone.
    """
    i = max(0, bisect.bisect_right([p.t0 for p in L], t) - 1)
    A = L[i]
    nx = L[i + 1] if i + 1 < len(L) else None
    if nx is not None and nx.tr != "cut" and t > nx.t0 - nx.dt * 0.55:
        o = blend(A, nx, t, (t - nx.t0 + nx.dt * 0.55) / nx.dt, W, H)
    elif i and A.tr != "cut" and t < A.t0 + A.dt * 0.45:
        o = blend(L[i - 1], A, t, (t - A.t0 + A.dt * 0.55) / A.dt, W, H)
    else:
        o = shot_frame(A, t, W, H)
    k = min(1.0, t / 1.0, max(0.0, (T - t) / 2.2))
    o = finish(o, t)
    return o if k >= 1 else cv2.convertScaleAbs(o, alpha=smooth(k))


def segment(a):
    """Encode frames i0 to i1 of the film into one file (run in a worker process); a = (number, i0, i1, W, H, montage, chapters, bitrate, file)."""
    n, i0, i1, W, H, mod, chapter, qual, f = a
    L, S, T = layout(load(mod, chapter))
    with _ffmpeg.Encoder(f, W, H, FPS, _ffmpeg.film_encoding(qual, FPS), what=f"segment {n} ({f}) could not be written") as encoder:
        for i in range(i0, i1):
            encoder.write(frame(L, T, i / FPS, W, H))
    return f


def load(mod=None, chapter=None):
    """The chapters of montage `mod` (that of `project.MONTAGE` by default); chap = numbers to keep, or None for all."""
    m = project.montage(mod)  # a missing montage stops there, with a message that names it
    if not hasattr(m, "film"):
        raise SystemExit(f"{m.__name__}.py does not define a film() function")
    c = m.film()
    return [x for i, x in enumerate(c) if chapter is None or i in chapter]


def views(v):
    """The elementary views inside a view: [(view, width, height as fractions of the screen)], going through Split and Burst."""
    if isinstance(v, Split):
        return [(w, c[3], c[4]) for c in v.panels for w, _, _ in views(c[0])]
    if isinstance(v, Burst):
        return [x for w in v.v for x in views(w)]
    return [(v, 1.0, 1.0)]


def _prep(a):
    """Prepare one view at W x H (run in a worker process); a = (view, W, H)."""
    v, W, H = a
    v.prep() if isinstance(v, Video) else v.base(W, H)


def prepare(L, W, H, j):
    """Prepare the files of every view of the shots L at W x H, with j processes; returns the number of views prepared."""
    t = {}
    for p in L:
        if isinstance(p.view, Split):
            for c in p.view.panels:
                X0, Y0, X1, Y1 = _panel_box(*c[1:5], p.view.j * W, W, H)
                for v, _, _ in views(c[0]):
                    t[id(v)] = (v, X1 - X0, Y1 - Y0)
        else:
            for v, _, _ in views(p.view):
                t[id(v)] = (v, W, H)
    cl = [x[0].p for x in t.values() if isinstance(x[0], Clip)]
    if cl:
        from atelier.video import clips

        clips.prepare_all(cl)
    t = [x for x in t.values() if isinstance(x[0], (Photo, Video)) and not isinstance(x[0], Clip)]
    with ProcessPoolExecutor(j) as ex:
        list(ex.map(_prep, t))
    return len(t)


def mix_audio(S, T, f, L=()):
    """Write the sound track f: the pieces of music in sequence + the original sound of the videos (the music ducks under the sounds).

    S, T: the sounds and the duration given by `layout`; L: the shots, for their own sounds.
    """
    e, g = [], []
    AN = json.load(open(D + "/preview/analysis.json")) if os.path.exists(D + "/preview/analysis.json") else {}
    for i, (m, d0, t0, duration, fi, fo, ga, cr) in enumerate(S):
        q = 0.35 if i + 1 < len(S) else 0
        nx = S[i + 1][7] if i + 1 < len(S) else 0
        spare = R[m]["duration"] - d0 - duration
        if cr:
            a = min(cr * 0.55, d0, t0)
            d0, t0, duration, fi = d0 - a, t0 - a, duration + a, max(cr * 0.9, 0.3)  # the next one is already rising before the chapter changes
        if nx:
            q = max(0.0, min(nx * 0.55, spare - 0.05))
            fo = q + nx * 0.6  # the previous one dies out afterwards
        mf = f"{D}/music/{m}.wav"
        e += (
            ["-ss", f"{d0:.3f}", "-t", f"{duration + q:.3f}", "-i", mf]
            if os.path.exists(mf)
            else ["-f", "lavfi", "-t", f"{duration + q:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        )  # no music yet: silence, the sounds of the videos are kept all the same
        g.append(
            f"[{i}]afade=t=in:d={fi}:curve=qsin,afade=t=out:st={duration + q - fo:.3f}:d={fo}:curve=qsin,volume={ga}dB,adelay={int(t0 * 1000)}:all=1[a{i}]"
        )
    mus = ";".join(g) + ";" + "".join(f"[a{i}]" for i in range(len(S))) + f"amix=inputs={len(S)}:normalize=0:duration=longest,atrim=0:{T:.3f}"
    k = len(S)
    fx = []
    for p in L:
        v = p.view
        du = p.t1 - p.t0
        if getattr(p, "sound", None):
            src, d0, gain = p.sound
            src = src if os.path.isabs(src) else D + "/" + src  # a chosen sound, under a photo or a video
        elif isinstance(v, Clip) and v.sound:  # the original sound of a clip, raised when it is weak
            nn, d0, src = v.p.n[:6], v.p.start + 0.25 + v.offset, v.p.src()
            n = AN.get(nn, {}).get("sound", [])
            seg = n[int(d0) : int(d0 + du) + 1] or [-60]
            mean = float(np.mean(seg))
            if mean < -58:
                continue
            gain = float(np.clip(-21 - mean, -4, 26)) + getattr(v, "gain", 0.0)
        else:
            continue
        e += ["-ss", f"{d0:.3f}", "-t", f"{du:.3f}", "-i", src]
        fx.append(
            f"[{k}:a]aresample=48000,aformat=channel_layouts=stereo,highpass=f=70,afade=t=in:d=0.25,afade=t=out:st={max(0, du - 0.35):.3f}:d=0.35,volume={gain:.1f}dB,adelay={int(p.t0 * 1000)}:all=1[f{k}]"
        )
        k += 1
    if fx:
        nb = len(fx)
        gr = (
            mus
            + "[mus];"
            + ";".join(fx)
            + ";"
            + "".join(f"[f{i}]" for i in range(len(S), k))
            + f"amix=inputs={nb}:normalize=0:duration=longest,apad=whole_dur={T:.3f},atrim=0:{T:.3f},asplit[s1][s2];[mus][s1]sidechaincompress=threshold=0.02:ratio=5:attack=120:release=900[md];[md][s2]amix=inputs=2:normalize=0:duration=first"
        )
    else:
        gr = mus
    _lufs.write_levelled(e, gr, f, ["-c:a", "aac", "-b:a", "320k"], target=-15, true_peak=-1.5, loudness_range=11, what=f"mixing the sound of the film ({f})")
    print("sound:", len(fx), "video passages mixed")


def contact_sheet(L, T, file_name=None):
    """One frame per shot, with its time and its chapter -> work/film_sheet.jpg (or `file_name`); returns the file written."""
    r = [cv2.resize(frame(L, T, min(p.t1 - 0.25, p.t0 + (p.t1 - p.t0) * 0.62), 1280, 720), (480, 270), interpolation=3) for p in L]
    for p, o in zip(L, r):
        _sheets.label(o, f"{p.t0:.0f}s {p.chapter}", (6, 16))
    return _sheets.write(file_name or D + "/work/film_sheet.jpg", _sheets.grid(r, 5))


def render(mod, chapters=None, preview=False, output=None, mute=False, processes=7, sheet_only=False):
    """Render the film (or its contact sheet); returns the file written.

    mod: module of the montage; chapters: numbers of the chapters to keep, None for all; preview: preview in 1280 x 720
    instead of 3840 x 2160; sortie: file to write; mute: without the sound; processes: number of parallel processes;
    sheet_only: only the contact sheet.
    """
    W, H = (1280, 720) if preview else (3840, 2160)
    L, S, T = layout(load(mod, chapters))
    if not L:
        raise SystemExit(f"{mod}.film() contains no shot")
    t = time.time()
    n = prepare(L, W, H, processes)
    print(f"{len(L)} shots, {T:.1f} s, {n} views ready in {time.time() - t:.0f} s", flush=True)
    if sheet_only:
        return contact_sheet(L, T)
    N = round(T * FPS)
    w = D + "/work/seg/" + os.path.splitext(os.path.basename(output or "film"))[0]
    os.makedirs(w, exist_ok=True)
    step = 300 if not preview else 450
    seg = [
        (i, x, min(N, x + step), W, H, mod, chapters, "10M" if preview else "55M", f"{w}/{'a' if preview else 'f'}{i:03d}.mp4")
        for i, x in enumerate(range(0, N, step))
    ]
    t = time.time()
    f = []
    with ProcessPoolExecutor(processes) as ex:
        for k, x in enumerate(ex.map(segment, seg)):
            f.append(x)
            if k % 8 == 0:
                print(f"segment {k + 1}/{len(seg)} {time.time() - t:.0f} s", flush=True)
    if mute or (not all(os.path.exists(f"{D}/music/{x[0]}.wav") for x in S) and not any(getattr(p, "sound", None) for p in L)):
        o = _ffmpeg.join(f, w + "/l.txt", output or D + "/work/preview.mp4")
        print(o, "mute")
        return o
    mix_audio(S, T, w + "/sound.m4a", L)
    o = _ffmpeg.join(f, w + "/l.txt", output or D + ("/work/preview.mp4" if preview else f"/{project.NAME} - 4K.mp4"), w + "/sound.m4a")
    print(o, f"{N} frames in {time.time() - t:.0f} s")
    return o


def main(argv=None):
    """Command line of the montage: see the documentation of the module."""
    p = argparse.ArgumentParser(prog="atelier montage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preview", action="store_true", help="1280 x 720 instead of 3840 x 2160")
    p.add_argument("--sheet", action="store_true", help="one frame per shot, without rendering the film")
    p.add_argument("--mute", action="store_true", help="without the sound")
    p.add_argument("--chapter", help="numbers of the chapters to keep, separated by commas")
    p.add_argument("--output", help=".mp4 file to write")
    p.add_argument("--montage", default=project.MONTAGE, help="module of the montage (story by default)")
    p.add_argument("--processes", type=int, default=7, help="computations in parallel (7)")
    a = p.parse_args(argv)
    chapters = [int(x) for x in a.chapter.split(",")] if a.chapter else None
    render(a.montage, chapters, a.preview, a.output, a.mute, a.processes, a.sheet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
