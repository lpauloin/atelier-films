"""Describe the sound of each video, second by second: level, share of voice, bass, treble, pulse, and what can be heard in it.

    atelier sound_analysis

Helps to choose the clips whose original sound will be kept (a clear voice, an ambience, a song). The tool
reads files to prepare in `work/sound/`:

- the sound of each video, as a 16-bit mono WAV:

      ffmpeg -i originals/X.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le work/sound/X.wav

- optional, on a Mac: `classes.tsv`, what Apple recognizes in each sound (speech, music, water, laughter…),
  written by swift/listen_timeline.swift, one line "X.wav <tab> second <tab> class:confidence,class:confidence":

      xcrun swiftc -O swift/listen_timeline.swift -o listen_timeline && ./listen_timeline work/sound/*.wav > work/sound/classes.tsv

Writes `work/sound/analyse.json` and prints a summary per video:

    {"X": {"duration": 12,                             whole seconds
           "moyen": -13.7,                          mean level, in dB (0 = full scale)
           "fort": [8, 2, 6, 4, 10],                the five loudest seconds
           "pulsation": 96,                         steady pulse per minute (40 to 200), or null
           "classes": [["music", 2.0], …],          what is heard most: class, summed confidence (six at most)
           "slices": [[0.0, 3.0, "music", 0.9]],  start, end, main class, best confidence
           "sec": [{"db": -13.8,                    per second: level (dB),
                    "voice": 0.41,                     share of the energy between 300 and 3400 Hz (the voice),
                    "grave": 0.22,                    share below 200 Hz,
                    "treble": 0.05,                     share above 4000 Hz,
                    "crete": -2.9}]}}                 and peak (dB)
"""

import argparse
import collections
import glob
import json
import os
import sys
import wave

import numpy as np

from atelier import project

PREPARE = "ffmpeg -i originals/X.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le work/sound/X.wav"


def read_classes(path):
    """Return {name of the sound: [(second, [(class, confidence), …])]} read from a classes.tsv; empty if the file does not exist."""
    C = collections.defaultdict(list)
    if not os.path.isfile(path):
        return C
    with open(path, encoding="utf-8") as lines:
        for no, l in enumerate(lines, 1):
            if not l.strip():
                continue
            try:
                f, t, k = l.rstrip("\n").split("\t")
                C[f[:-4]].append((float(t), [(x.split(":")[0], float(x.split(":")[1])) for x in k.split(",") if x]))
            except (ValueError, IndexError):
                raise SystemExit(f'{path}, line {no}: expected "file.wav <tab> second <tab> class:confidence,…" (found: {l.strip()!r})') from None
    return C


def read(path):
    """Return (samples between -1 and 1, samples per second) of a 16-bit mono WAV."""
    try:
        with wave.open(path) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() % 50:
                raise SystemExit(f"{path}: a 16-bit mono WAV is needed, at 16000 Hz for example ({PREPARE})")
            return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768, w.getframerate()
    except (wave.Error, EOFError) as e:
        raise SystemExit(f"{path} is not a readable WAV ({e}): {PREPARE}") from None


def per_second(x, sr):
    """Return, for each whole second of the sound: level (db), shares of voice, bass and treble in the energy, peak."""
    sec = []
    for s in range(len(x) // sr):
        y = x[s * sr : (s + 1) * sr]
        F = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        fr = np.fft.rfftfreq(len(y), 1 / sr)
        tot = F.sum() + 1e-12
        sec.append(
            dict(
                db=round(float(10 * np.log10((y**2).mean() + 1e-10)), 1),
                voice=round(float(F[(fr > 300) & (fr < 3400)].sum() / tot), 2),
                bass=round(float(F[fr < 200].sum() / tot), 2),
                treble=round(float(F[fr > 4000].sum() / tot), 2),
                peak=round(float(20 * np.log10(np.abs(y).max() + 1e-6)), 1),
            )
        )
    return sec


def pulse(x, sr):
    """Return the steady pulse of the sound, per minute (40 to 200), or None if there is no clear one."""
    S = len(x) // sr
    env = np.abs(x[: S * sr]).reshape(-1, sr // 50).mean(1) if S else np.zeros(1)  # volume, 50 times per second
    e = env - env.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1 :] if len(e) > 100 else np.zeros(200)
    lag = np.arange(15, 75)
    if len(ac) > 80 and ac[0] > 0:
        k = lag[np.argmax(ac[15:75])]
        return round(60 * 50 / k) if ac[k] / ac[0] > 0.12 else None
    return None


def segments(C):
    """Return [[start, end, main class, best confidence]]: the classes of a sound grouped for as long as the first one does not change."""
    seg = []
    for t, k in C:
        if k and (not seg or seg[-1][2] != k[0][0]):
            seg.append([t, t + 2, k[0][0], k[0][1]])
        elif k:
            seg[-1][1] = t + 2
            seg[-1][3] = max(seg[-1][3], k[0][1])
    return seg


def describe(path, C=()):
    """Return the entry of a sound for analyse.json; C: its lines of classes.tsv."""
    x, sr = read(path)
    S = len(x) // sr
    sec = per_second(x, sr)
    tot = collections.Counter()
    for _, k in C:
        for c, p in k:
            tot.update({c: p})
    db = [s["db"] for s in sec]
    return dict(
        duration=S,
        mean=round(float(np.mean(db)), 1) if db else None,
        loudest=[int(i) for i in np.argsort(db)[::-1][:5]] if db else [],
        pulse=pulse(x, sr),
        classes=[(c, round(p, 1)) for c, p in tot.most_common(6)],
        slices=[(a, b, c, round(p, 2)) for a, b, c, p in segments(C)],
        sec=sec,
    )


def summary(n, r):
    """Return the readable summary of the entry `r` of the sound `n`."""
    db = [s["db"] for s in r["sec"]]
    return (
        f"\n{n} ({r['duration']} s) mean level {r['mean']} dB, pulse {r['pulse']}\n  heard: "
        + ", ".join(f"{c} {p}" for c, p in r["classes"])
        + "\n  over time: "
        + " | ".join(f"{a:.0f}-{b:.0f}s {c}" for a, b, c, p in r["slices"][:14])
        + "\n  level per 4 s: "
        + " ".join(str(int(np.mean(db[i : i + 4]))) for i in range(0, len(db), 4))
    )


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier sound_analysis", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args(argv)
    folder = project.D + "/work/sound"
    paths = sorted(glob.glob(glob.escape(folder) + "/*.wav"))
    if not paths:
        raise SystemExit(f"no sound in {folder}: put the sound of each video there first\n  {PREPARE}")
    C = read_classes(folder + "/classes.tsv")
    R = {}
    for f in paths:
        n = os.path.basename(f)[:-4]
        R[n] = describe(f, C.get(n, []))
        print(summary(n, R[n]))
    with open(folder + "/analysis.json", "w") as f:
        json.dump(R, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
