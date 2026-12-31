"""Remix the sound of a film that is already rendered, without redoing the image: the music of the montage, and voices on top.

    atelier mix film.mp4 output.mp4                       voices described in work/voices.json
    atelier mix film.mp4 output.mp4 voices.json           … in another file
    atelier mix film.mp4 output.mp4 voices.json draft     … and the music of the montage draft.py (instead of story.py)

The image of `film.mp4` is copied as it is; the sound is rebuilt: the music of the chapters, as in a render,
then each voice (speech, song, piano, ambience) placed at its time. The music fades under it.

voices.json, written by hand or by `atelier voices`:

    [{"sound": "work/voices/00.wav",  the sound to place, path from the film folder (or a full path)
      "t": 62.4,                   the second of the film where the FILE starts
      "ducking": 13,                dB taken off the music during this sound: 13 for a voice, 60 to cut it, 0 to change nothing
      "gain": 0}]                  dB added to the sound itself (optional)

The music starts going down 0.6 s before the sound and comes back up in 1.2 s; two sounds less than 2.5 s
apart keep the music low between them.

Writes `output.mp4` (AAC sound at 320 kb/s, brought to -15 LUFS and limited) and `work/mix/<output>.wav`, the
mix before leveling. Prints the report: for each sound, its time, its length, and by how many dB it stands
above the music (aim for 10 to 14 dB for a voice).

Limit: the crossfades between chapters (`crossfade=` of a Chapter) and the original sound of the clips are not
rebuilt here; only a render (`atelier preview`, `atelier final`) mixes them.
"""

import argparse
import json
import os
import sys

import numpy as np

from atelier import project
from atelier.media import ffmpeg, lufs, timeline

SR = 48000
D = project.D


def read(f, d0=0.0, d=None):
    """Return the sound of the file `f` in stereo at 48 kHz, from d0 seconds and for d seconds (all of it by default): an array (instants, 2)."""
    return ffmpeg.sound(f, SR, channels=2, start=d0, duration=d).copy()


def music(S, T):
    """Return the music of the chapters laid end to end over T seconds, with fades and gains; S: the sounds of `montage.layout`."""
    o = np.zeros((int(T * SR) + 1, 2), np.float32)
    for i, (m, d0, t0, duration, fi, fo, ga, *_) in enumerate(S):
        x = read(ffmpeg.require_file(f"{D}/music/{m}.wav", "music"), d0, duration + (0.35 if i + 1 < len(S) else 0))
        n = len(x)
        t = np.arange(n) / SR
        k = np.sin(np.clip(t / max(fi, 0.01), 0, 1) * np.pi / 2) * np.sin(np.clip((n / SR - t) / max(fo, 0.01), 0, 1) * np.pi / 2) * 10 ** (ga / 20)
        a = int(t0 * SR)
        b = min(len(o), a + n)
        o[a:b] += (x * k[:, None])[: b - a]
    return o


def _smooth(u):
    """Smooth rise from 0 to 1 (no jolt at either end)."""
    return np.clip(u, 0, 1) ** 2 * (3 - 2 * np.clip(u, 0, 1))


def envelope(V, n):
    """Return how much the music goes down, in dB, for each of the n samples (computed at 100 points per second, no jolt); V: the voices, with "t" and "duration"."""
    N = n * 100 // SR + 2
    t = np.arange(N) / 100
    e = np.zeros(N)
    V = sorted(V, key=lambda v: v["t"])
    for i, v in enumerate(V):
        a, b = v["t"], v["t"] + v["duration"]
        g = V[i + 1]["t"] - b if i + 1 < len(V) else 99
        if 0 <= g < 2.5:
            b += g
        e = np.maximum(e, v.get("ducking", 13) * _smooth((t - a + 0.6) / 0.6) * _smooth((b + 1.2 - t) / 1.2))
    return np.interp(np.arange(n) / SR, t, e)


def db(x):
    """Return the mean volume (RMS) of a sound, in dB."""
    return 20 * np.log10(np.sqrt((x**2).mean()) + 1e-9)


def load_voices(path):
    """Return the voices described by a voices.json, each with its decoded sound ("x") and its length ("duration")."""
    ffmpeg.require_file(path, "list of voices", "write it by hand (format: atelier mix -h) or make it with `atelier voices`")
    try:
        with open(path, encoding="utf-8") as f:
            V = json.load(f)
    except ValueError as e:
        raise SystemExit(f"{path} is not valid JSON: {e}") from None
    for v in V:
        if not isinstance(v, dict) or "sound" not in v or "t" not in v:
            raise SystemExit(f'{path}: each voice is {{"sound": "file.wav", "t": second of the film, "ducking": dB, "gain": dB}} (found: {v!r})')
        v["x"] = read(ffmpeg.require_file(v["sound"] if os.path.isabs(v["sound"]) else f"{D}/{v['sound']}", "sound of a voice")) * 10 ** (v.get("gain", 0) / 20)
        v["duration"] = len(v["x"]) / SR
    return V


def mix(V, S, T):
    """Return (the mix of music and voices over T seconds, the lines of the report)."""
    m = music(S, T)
    m *= 10 ** (-envelope(V, len(m))[:, None] / 20).astype(np.float32)
    o = m.copy()
    lines = []
    for v in V:
        a = int(v["t"] * SR)
        b = min(len(o), a + len(v["x"]))
        if b <= a:
            raise SystemExit(f"{v['sound']}: nothing to place at {v['t']} s (empty sound, or a time after the end of the film, which lasts {T:.1f} s)")
        o[a:b] += v["x"][: b - a]
        lines.append(
            f"{int(v['t'] // 60)}:{v['t'] % 60:04.1f} {os.path.basename(v['sound'])} {v['duration']:.1f} s, voice above the music: {db(v['x'][: b - a]) - db(m[a:b]):.0f} dB"
        )
    return o, lines


def write(o, film, output):
    """Put the mix `o` on the image of `film` -> `output`; keep the raw mix in work/mix/; return the measured loudness (LUFS)."""
    w = D + "/work/mix"
    os.makedirs(w, exist_ok=True)
    raw = f"{w}/{os.path.splitext(os.path.basename(output))[0]}.wav"
    g = 10 ** (-3 / 20)
    ffmpeg.run(["-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-", "-c:a", "pcm_f32le", raw], f"writing {raw}", input=(o * g).tobytes())
    measured = lufs.measure(raw, f"measuring {raw}")
    if measured is None:
        raise SystemExit(f"the loudness of {raw} could not be measured")
    I = measured.integrated
    c = ["-v", "error", "-y", "-i", film, "-i", raw, "-map", "0:v", "-map", "1:a", "-c:v", "copy"]
    c += [
        "-af",
        f"volume={-15 - I:.2f}dB,alimiter=limit=0.84:attack=4:release=80:level=0,aresample=48000",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-movflags",
        "+faststart",
        output,
    ]
    ffmpeg.run(c, f"writing {output}")
    return I


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier mix", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("film", help="the rendered film, whose image is kept")
    p.add_argument("output", help="the film to write")
    p.add_argument("voices", nargs="?", help="the list of voices (default: work/voices.json)")
    p.add_argument("montage", nargs="?", help="the montage module, without .py (default: the film's own, story)")
    a = p.parse_args(argv)
    ffmpeg.require()
    ffmpeg.require_file(a.film, "film to remix")
    if os.path.abspath(a.film) == os.path.abspath(a.output):
        raise SystemExit("the output must be another file than the film: its image is copied while it is being read")
    film = timeline.laid_out_montage(a.montage, rhythm_first=True)
    T = film.duration
    o, lines = mix(load_voices(a.voices or D + "/work/voices.json"), film.sounds, T)
    if lines:
        print("\n".join(lines))
    write(o, a.film, a.output)
    print("written:", a.output, f"(music and voices, {T:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
