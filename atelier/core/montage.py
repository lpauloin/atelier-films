"""The montage: lay the shots on the beats of the music, compute the frames, mix the sound.

A montage is a Python module in the folder of the film (`story.py` by default) that defines `film()` and
returns a list of `Chapter`. Each chapter has one piece of music and a series of shots `P`; a shot lasts a
number of BEATS of that music (not seconds): the cuts therefore always fall on the beat.

    from atelier.core.montage import P, Chapter
    from atelier.themes.dark_epic import Plein, Titre

    def film():
        return [Chapter("Ouverture", "MUSIQUE", 0, [P(Titre("photo1", "MON FILM"), 8), P(Plein("photo2"), 4, "fondu", .8)])]

On the command line (this is what `atelier sheet`, `atelier preview` and `atelier 4k` run):

    python -m atelier.core.montage [--preview] [--sheet] [--mute] [--chapter 0,2] [--output film.mp4] [--montage module]

- `--sheet`: one frame per shot -> work/film_planche.jpg;
- `--preview`: 1280 x 720, otherwise 3840 x 2160;
- `--chapter 0,2`: only these chapters (numbered from 0);
- `--mute`: without the sound; a film with a piece of music missing from musique/ comes out mute as well.

The former options still work: --apercu (--preview), --planche (--sheet), --muet (--mute), --chapitre (--chapter),
--sortie (--output), --film (--montage), --processus (--processes).

The rhythm of the music (work/rythme.json) comes from `atelier rhythm`; `R` gives it, read on first use.

In a program: layout(load()) -> shots, sounds, duration; frame(shots, duration, t, W, H) -> one frame;
render(...) -> the film. The former French names still work: Chapitre (Chapter), etaler (layout), plan_image
(shot_frame), passage (blend), image (frame), charger (load), vues (views), preparer (prepare), son (mix_audio),
planche (contact_sheet), rendre (render). Parameter and attribute names (vue, temps, tr, dt, nom, cote, texte, dessus,
halo, grains, bruit...) are the ones the montages are written with: `P` and `Chapter` explain them.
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
    """work/rythme.json, read on first use: {music: {"bpm", "dur" (duration in s), "temps": [time of each beat], "mesures": [time of each bar]}}"""

    _loaded = False

    def _read(s):
        if not s._loaded:
            f = D + "/work/rythme.json"
            if not os.path.exists(f):
                raise SystemExit(f"the rhythm of the music is missing ({f}): run `atelier rhythm` in the folder of the film")
            s._loaded = True
            s.update(json.load(open(f)))
        return s

    def __getitem__(s, k):
        s._read()
        if k not in dict.keys(s):
            raise SystemExit(
                f"music '{k}' is not in the rhythm file; known: {', '.join(sorted(dict.keys(s))) or 'none'}. Put {k}.wav in musique/ then run `atelier rhythm`"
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

    vue    : what is seen (a view of the engine or of a style: it has a method `image(t, d, W, H, dessous)`);
    temps  : duration, in beats of the music of the chapter;
    tr, dt : entry transition ("coupe" cut, "fondu" dissolve, "glisse", "monte", "zoom", "soleil", those of the
             style, or a callable object such as `transitions.Through()`) and its duration in seconds;
    nom, cote : label shown on screen, on the left ("g") or on the right ("d");
    texte(o, t, reste)  : drawing slipped BEHIND the cut-out subject; dessus(o, t, reste): drawing over everything
                          (o: the frame, t: seconds since the shot started, reste: seconds left);
    halo, grains : light (arguments of `glow`) and dust (strength); bruit = (sound file, start in s, gain in dB) played under the shot.

    `layout` then adds t0 and t1 (start and end in the film, in seconds), pas (duration of one beat) and chap (name of the chapter).
    """

    def __init__(s, vue, temps, tr="coupe", dt=0.42, nom=None, cote="g", texte=None, dessus=None, halo=None, grains=0.0, bruit=None):
        s.vue, s.temps, s.tr, s.dt, s.nom, s.cote, s.texte, s.dessus, s.halo, s.grains, s.bruit = (
            vue,
            temps,
            tr,
            dt,
            nom,
            cote,
            texte,
            dessus,
            halo,
            grains,
            bruit,
        )


class Chapter:
    """A series of shots on one piece of music.

    nom: name of the chapter; musique: name of the file in musique/ without .wav (kept as `mus`); m0: number of the
    bar where the piece is entered; plans: the shots; fin, entree: fade-out and fade-in of the sound, in seconds;
    gain: volume in dB; croise: seconds of true cross-fade with the previous piece.
    """

    def __init__(s, nom, musique, m0, plans, fin=1.2, entree=0.05, gain=0.0, croise=0.0):
        s.nom, s.mus, s.m0, s.plans, s.fin, s.entree, s.gain, s.croise = nom, musique, m0, plans, fin, entree, gain, croise


Chapitre = Chapter


def layout(chapitres):
    """Lay the chapters on the beats of their music.

    -> the shots with absolute t0/t1, the sounds = (file, start in the music, start in the film, duration, fade-in, fade-out, gain, cross-fade),
    and the total duration in seconds.
    """
    T, L, S = 0.0, [], []
    for c in chapitres:
        r = R[c.mus]
        b = r["temps"]
        if not 0 <= c.m0 < len(r["mesures"]):
            raise SystemExit(f"chapter '{c.nom}': the starting bar {c.m0} does not exist in {c.mus} ({len(r['mesures'])} bars)")
        i = min(range(len(b)), key=lambda k: abs(b[k] - r["mesures"][c.m0]))
        d0 = b[i]
        k = i
        pas = (b[-1] - b[0]) / (len(b) - 1)
        tb = lambda j: b[j] if j < len(b) else b[-1] + (j - len(b) + 1) * pas
        for p in c.plans:
            p.t0 = T + tb(k) - d0
            k += p.temps
            p.t1 = T + tb(k) - d0
            p.pas = pas
            p.chap = c.nom
            L.append(p)
        dur = tb(k) - d0
        if d0 + dur > r["dur"] + 0.3:
            print(f"!! {c.nom}: music too short ({d0 + dur:.1f} > {r['dur']:.1f})")
        S.append((c.mus, d0, T, dur, c.entree, c.fin, c.gain, c.croise))
        T += dur
    for i, p in enumerate(L):  # a view may ask for its neighbors (terrain/flight.py: the photo we come out of, the one we go into)
        if hasattr(p.vue, "lier"):
            p.vue.lier(L[i - 1] if i else None, p, L[i + 1] if i + 1 < len(L) else None)
    return L, S, T


etaler = layout


def shot_frame(p, t, W, H):
    """The frame of shot p alone at time t of the film: its view, then halo, dust, drawing on top and label."""
    d = p.t1 - p.t0 + 0.5
    u = max(0.0, t - p.t0 + 0.25)
    rest = p.t1 - t
    o = p.vue.image(u, d, W, H, (lambda o, _: p.texte(o, t - p.t0, rest)) if p.texte else None)
    if p.halo:
        o = glow(o, *p.halo)
    if p.grains:
        o = dust(o, t, p.grains)
    if p.dessus:
        o = p.dessus(o, t - p.t0, rest)
    if p.nom:
        o = label(o, p.nom, t - p.t0, rest, W, H, p.cote)
    return o


plan_image = shot_frame


def blend(a, b, t, e, W, H):
    """The frame at time t of the transition from shot a to shot b, e going from 0 to 1."""
    A, B = shot_frame(a, t, W, H), shot_frame(b, t, W, H)
    return b.tr(a, b, A, B, t, min(1.0, max(0.0, e)), W, H) if callable(b.tr) else transition(A, B, e, b.tr)


passage = blend


def frame(L, T, t, W, H):
    """The frame of the film at time t (seconds): the shot or the transition under way, the finish, the fades from and to black at both ends.

    L, T: the shots and the duration given by `layout`. A pure function of t: any frame can be computed alone.
    """
    i = max(0, bisect.bisect_right([p.t0 for p in L], t) - 1)
    A = L[i]
    nx = L[i + 1] if i + 1 < len(L) else None
    if nx is not None and nx.tr != "coupe" and t > nx.t0 - nx.dt * 0.55:
        o = blend(A, nx, t, (t - nx.t0 + nx.dt * 0.55) / nx.dt, W, H)
    elif i and A.tr != "coupe" and t < A.t0 + A.dt * 0.45:
        o = blend(L[i - 1], A, t, (t - A.t0 + A.dt * 0.55) / A.dt, W, H)
    else:
        o = shot_frame(A, t, W, H)
    k = min(1.0, t / 1.0, max(0.0, (T - t) / 2.2))
    o = finish(o, t)
    return o if k >= 1 else cv2.convertScaleAbs(o, alpha=smooth(k))


image = frame


def segment(a):
    """Encode frames i0 to i1 of the film into one file (run in a worker process); a = (number, i0, i1, W, H, montage, chapters, bitrate, file)."""
    n, i0, i1, W, H, mod, chap, qual, f = a
    L, S, T = layout(load(mod, chap))
    with _ffmpeg.Encoder(f, W, H, FPS, _ffmpeg.film_encoding(qual, FPS), what=f"segment {n} ({f}) could not be written") as encoder:
        for i in range(i0, i1):
            encoder.write(frame(L, T, i / FPS, W, H))
    return f


def load(mod=None, chap=None):
    """The chapters of montage `mod` (that of `project.MONTAGE` by default); chap = numbers to keep, or None for all."""
    m = project.montage(mod)  # a missing montage stops there, with a message that names it
    if not hasattr(m, "film"):
        raise SystemExit(f"{m.__name__}.py does not define a film() function")
    c = m.film()
    return [x for i, x in enumerate(c) if chap is None or i in chap]


charger = load


def views(v):
    """The elementary views inside a view: [(view, width, height as fractions of the screen)], going through Split and Burst."""
    if isinstance(v, Split):
        return [(w, c[3], c[4]) for c in v.cases for w, _, _ in views(c[0])]
    if isinstance(v, Burst):
        return [x for w in v.v for x in views(w)]
    return [(v, 1.0, 1.0)]


vues = views


def _prep(a):
    """Prepare one view at W x H (run in a worker process); a = (view, W, H)."""
    v, W, H = a
    v.prep() if isinstance(v, Video) else v.base(W, H)


def prepare(L, W, H, j):
    """Prepare the files of every view of the shots L at W x H, with j processes; returns the number of views prepared."""
    t = {}
    for p in L:
        if isinstance(p.vue, Split):
            for c in p.vue.cases:
                X0, Y0, X1, Y1 = _panel_box(*c[1:5], p.vue.j * W, W, H)
                for v, _, _ in views(c[0]):
                    t[id(v)] = (v, X1 - X0, Y1 - Y0)
        else:
            for v, _, _ in views(p.vue):
                t[id(v)] = (v, W, H)
    cl = [x[0].p for x in t.values() if isinstance(x[0], Clip)]
    if cl:
        from atelier.video import clips

        clips.preparer_tous(cl)
    t = [x for x in t.values() if isinstance(x[0], (Photo, Video)) and not isinstance(x[0], Clip)]
    with ProcessPoolExecutor(j) as ex:
        list(ex.map(_prep, t))
    return len(t)


preparer = prepare


def mix_audio(S, T, f, L=()):
    """Write the sound track f: the pieces of music in sequence + the original sound of the videos (the music ducks under the sounds).

    S, T: the sounds and the duration given by `layout`; L: the shots, for their own sounds.
    """
    e, g = [], []
    AN = json.load(open(D + "/apercu/analyse.json")) if os.path.exists(D + "/apercu/analyse.json") else {}
    for i, (m, d0, t0, dur, fi, fo, ga, cr) in enumerate(S):
        q = 0.35 if i + 1 < len(S) else 0
        nx = S[i + 1][7] if i + 1 < len(S) else 0
        spare = R[m]["dur"] - d0 - dur
        if cr:
            a = min(cr * 0.55, d0, t0)
            d0, t0, dur, fi = d0 - a, t0 - a, dur + a, max(cr * 0.9, 0.3)  # the next one is already rising before the chapter changes
        if nx:
            q = max(0.0, min(nx * 0.55, spare - 0.05))
            fo = q + nx * 0.6  # the previous one dies out afterwards
        mf = f"{D}/musique/{m}.wav"
        e += (
            ["-ss", f"{d0:.3f}", "-t", f"{dur + q:.3f}", "-i", mf]
            if os.path.exists(mf)
            else ["-f", "lavfi", "-t", f"{dur + q:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        )  # no music yet: silence, the sounds of the videos are kept all the same
        g.append(f"[{i}]afade=t=in:d={fi}:curve=qsin,afade=t=out:st={dur + q - fo:.3f}:d={fo}:curve=qsin,volume={ga}dB,adelay={int(t0 * 1000)}:all=1[a{i}]")
    mus = ";".join(g) + ";" + "".join(f"[a{i}]" for i in range(len(S))) + f"amix=inputs={len(S)}:normalize=0:duration=longest,atrim=0:{T:.3f}"
    k = len(S)
    fx = []
    for p in L:
        v = p.vue
        du = p.t1 - p.t0
        if getattr(p, "bruit", None):
            src, d0, gain = p.bruit
            src = src if os.path.isabs(src) else D + "/" + src  # a chosen sound, under a photo or a video
        elif isinstance(v, Clip) and v.son:  # the original sound of a clip, raised when it is weak
            nn, d0, src = v.p.n[:6], v.p.debut + 0.25 + v.dec, v.p.src()
            n = AN.get(nn, {}).get("son", [])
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


son = mix_audio


def contact_sheet(L, T, fichier=None):
    """One frame per shot, with its time and its chapter -> work/film_planche.jpg (or `fichier`); returns the file written."""
    r = [cv2.resize(frame(L, T, min(p.t1 - 0.25, p.t0 + (p.t1 - p.t0) * 0.62), 1280, 720), (480, 270), interpolation=3) for p in L]
    for p, o in zip(L, r):
        _sheets.label(o, f"{p.t0:.0f}s {p.chap}", (6, 16))
    return _sheets.write(fichier or D + "/work/film_planche.jpg", _sheets.grid(r, 5))


planche = contact_sheet


def render(mod, chapitres=None, apercu=False, sortie=None, muet=False, processus=7, seulement_planche=False):
    """Render the film (or its contact sheet); returns the file written.

    mod: module of the montage; chapitres: numbers of the chapters to keep, None for all; apercu: preview in 1280 x 720
    instead of 3840 x 2160; sortie: file to write; muet: without the sound; processus: number of parallel processes;
    seulement_planche: only the contact sheet.
    """
    W, H = (1280, 720) if apercu else (3840, 2160)
    L, S, T = layout(load(mod, chapitres))
    if not L:
        raise SystemExit(f"{mod}.film() contains no shot")
    t = time.time()
    n = prepare(L, W, H, processus)
    print(f"{len(L)} shots, {T:.1f} s, {n} views ready in {time.time() - t:.0f} s", flush=True)
    if seulement_planche:
        return contact_sheet(L, T)
    N = round(T * FPS)
    w = D + "/work/seg/" + os.path.splitext(os.path.basename(sortie or "film"))[0]
    os.makedirs(w, exist_ok=True)
    step = 300 if not apercu else 450
    seg = [
        (i, x, min(N, x + step), W, H, mod, chapitres, "10M" if apercu else "55M", f"{w}/{'a' if apercu else 'f'}{i:03d}.mp4")
        for i, x in enumerate(range(0, N, step))
    ]
    t = time.time()
    f = []
    with ProcessPoolExecutor(processus) as ex:
        for k, x in enumerate(ex.map(segment, seg)):
            f.append(x)
            if k % 8 == 0:
                print(f"segment {k + 1}/{len(seg)} {time.time() - t:.0f} s", flush=True)
    if muet or (not all(os.path.exists(f"{D}/musique/{x[0]}.wav") for x in S) and not any(getattr(p, "bruit", None) for p in L)):
        o = _ffmpeg.join(f, w + "/l.txt", sortie or D + "/work/apercu.mp4")
        print(o, "mute")
        return o
    mix_audio(S, T, w + "/son.m4a", L)
    o = _ffmpeg.join(f, w + "/l.txt", sortie or D + ("/work/apercu.mp4" if apercu else f"/{project.NAME} - 4K.mp4"), w + "/son.m4a")
    print(o, f"{N} frames in {time.time() - t:.0f} s")
    return o


rendre = render


def main(argv=None):
    """Command line of the montage: see the documentation of the module."""
    p = argparse.ArgumentParser(prog="atelier montage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preview", "--apercu", dest="apercu", action="store_true", help="1280 x 720 instead of 3840 x 2160")
    p.add_argument("--sheet", "--planche", dest="planche", action="store_true", help="one frame per shot, without rendering the film")
    p.add_argument("--mute", "--muet", dest="muet", action="store_true", help="without the sound")
    p.add_argument("--chapter", "--chapitre", dest="chapitre", help="numbers of the chapters to keep, separated by commas")
    p.add_argument("--output", "--sortie", dest="sortie", help=".mp4 file to write")
    p.add_argument("--montage", "--film", dest="montage", default=project.MONTAGE, help="module of the montage (story by default)")
    p.add_argument("--processes", "--processus", dest="processus", type=int, default=7, help="computations in parallel (7)")
    a = p.parse_args(argv)
    chapitres = [int(x) for x in a.chapitre.split(",")] if a.chapitre else None
    render(a.montage, chapitres, a.apercu, a.sortie, a.muet, a.processus, a.planche)
    return 0


if __name__ == "__main__":
    sys.exit(main())
