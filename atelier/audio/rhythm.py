"""Find the tempo, the beats and the bars of each piece of music of the film, and the energy of each bar.

    atelier rhythm

Reads every `musique/*.wav` of the film and writes `work/rythme.json`, which the montage reads to put each
shot on a beat. Without music: a silent rhythm at 100 bpm, named S100, and the film is rendered without sound.

When a tempo is wrong (most often twice or half the real one), give the expected range in
`musique/tempos.json`:

    {"AB1": [70, 92], "AB": [100, 130]}

The key is the beginning of the file name; the longest matching key wins. Without a range, the tempo is
searched between 70 and 170 bpm.

Format of work/rythme.json: one entry per piece, under the file name without ".wav".

    {"AB1": {"dur": 183.4,              length of the piece, in seconds
             "bpm": 96.0,               tempo: 60 / median gap between two beats
             "temps": [0.37, 0.995, …], the time of each beat, in seconds from the start of the file
             "mesures": [0.37, 2.87, …],the time of the first beat of each bar (one beat out of four)
             "db": [-14.2, …],          mean level (RMS, dB) of each bar: one value fewer than there are bars
             "grave": [31.5, …],        bass energy (20 to 130 Hz, dB) of each bar
             "force": [2.31, …]}}       sharpness of the attack on each beat (in standard deviations of the novelty)

Bars always have four beats. The silent rhythm only has "dur", "bpm", "temps" and "mesures".

The algorithm, with no dependency other than numpy and ffmpeg:

1. spectrum: the piece in mono at 22,050 Hz, in windows of 1024 samples taken every 256 (86 per second);
2. novelty: what appears from one window to the next (sum of the rises of the spectrum, on a logarithmic
   scale), minus its average over 0.8 s: what remains is a peak at each attack;
3. tempo: the autocorrelation of the novelty, scored for each tempo of the range (in steps of 0.1 bpm)
   at lags of 1, 2, 4, 8 and 16 beats;
4. beats: the regular grid of that tempo, at the offset that best falls on the peaks, then gently pulled
   towards the nearby attacks (played music drifts a little);
5. bars: of the four ways to group the beats by four, the one whose first beat carries the most bass
   and, for half the score, the sharpest attacks.
"""

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from atelier import project
from atelier.media import ffmpeg

SR, HOP, N = 22050, 256, 1024  # samples per second; step between two windows; window size
FPS = SR / HOP  # windows per second
DEFAULT_RANGE = (70, 170)  # tempo range (bpm) when musique/tempos.json says nothing
MIN_SECONDS = 2.0  # below this there is no rhythm to find
OTHER_FORMATS = (".mp3", ".m4a", ".aac", ".flac", ".aif", ".aiff", ".ogg")  # music that must be converted to WAV first


def tempo_ranges(folder):
    """Return {beginning of the file name: [min bpm, max bpm]} read from `folder`/tempos.json; {} if there is none."""
    f = folder + "/tempos.json"
    if not os.path.isfile(f):
        return {}
    try:
        with open(f, encoding="utf-8") as file:
            table = json.load(file)
    except ValueError as e:
        raise SystemExit(f"{f} is not valid JSON: {e}") from None
    expected = f'{f}: expected {{"beginning of the file name": [min bpm, max bpm]}}, for example {{"AB1": [70, 92]}}'
    if not isinstance(table, dict):
        raise SystemExit(expected)
    for key, v in table.items():
        if not (isinstance(v, list) and len(v) == 2 and all(isinstance(b, (int, float)) for b in v) and 0 < v[0] < v[1]):
            raise SystemExit(f"{expected} (found: {key!r}: {v!r})")
    return table


def tempo_range(path, table=None):
    """Return the (min bpm, max bpm) range in which to search the tempo of a piece; `table`: the content of tempos.json, read next to the file by default."""
    table = tempo_ranges(os.path.dirname(os.path.abspath(path))) if table is None else table
    n = os.path.basename(path)
    c = [k for k in table if n.startswith(k)]
    return tuple(table[max(c, key=len)]) if c else DEFAULT_RANGE


def read(path):
    """Return the piece in mono at 22,050 Hz: float32 samples between -1 and 1."""
    return ffmpeg.sound(path, SR)


def spectrum(x):
    """Step 1: return the amplitude of each frequency in each window, an array (windows, 513)."""
    nf = (len(x) - N) // HOP
    w = np.hanning(N).astype(np.float32)
    S = np.empty((nf, N // 2 + 1), np.float32)
    for a in range(0, nf, 4000):  # in batches, so that a long piece does not fill the memory
        i = np.arange(a, min(nf, a + 4000))
        S[i] = np.abs(np.fft.rfft(x[i[:, None] * HOP + np.arange(N)] * w, axis=1))
    return S


def novelty(S):
    """Step 2: return (novelty of the whole spectrum, in standard deviations and without its background; novelty of the bass), one value per window."""
    Lg = np.log1p(50 * S)
    fl = np.r_[0, np.maximum(0, np.diff(Lg, axis=0)).sum(1)]  # what rises from one window to the next
    gr = np.r_[0, np.maximum(0, np.diff(np.log1p(20 * S[:, 1:7].sum(1))))]  # the same for the bass alone (20 to 130 Hz)
    k = int(FPS * 0.8)
    o = np.maximum(0, fl - np.convolve(fl, np.ones(k) / k, "same"))  # minus the average over 0.8 s: the attacks remain
    o /= o.std() + 1e-9
    return o, gr


def tempo(o, low=DEFAULT_RANGE[0], high=DEFAULT_RANGE[1]):
    """Step 3: return the tempo (bpm, to a tenth) whose period and its multiples show best in the novelty."""
    ac = np.correlate(o, o, "full")[len(o) - 1 :]  # autocorrelation: ac[k] is high when the novelty repeats every k windows
    lags = np.arange(len(ac))
    return max(np.arange(low, high, 0.1), key=lambda b: sum(np.interp(j * 60 * FPS / b, lags, ac) / j**0.5 for j in (1, 2, 4, 8, 16)))


def beat_grid(o, T):
    """Step 4: return the position of each beat, in windows, for a period of T windows."""
    nf = len(o)
    ph = np.arange(0, T, 0.5)  # every possible offset of the grid, by half a window
    sc = [np.interp(np.arange(p, nf - 1, T), np.arange(nf), o).mean() for p in ph]
    p = ph[int(np.argmax(sc))]
    b = []
    t = p
    e = 0.0  # regular grid with a small local correction: e follows the gap between the grid and the real attacks
    while t < nf - 1:
        a0, a1 = int(max(0, t - 3)), int(min(nf, t + 4))
        loc = a0 + int(np.argmax(o[a0:a1])) if o[a0:a1].max() > 1.5 else t  # the nearest sharp attack, if there is one
        e = 0.85 * e + 0.15 * np.clip(loc - t, -2, 2)
        t2 = t + e * 0.3
        b.append(t2)
        t = t2 + T
    return np.array(b)


def downbeat(b, o, gr):
    """Step 5: return (rank, 0 to 3, of the beat that opens the bars; strength of the attack on each beat)."""
    lo = np.array([gr[int(max(0, q - 3)) : int(q + 5)].max() for q in b])  # push of the bass around each beat
    hi = np.array([o[int(max(0, q - 3)) : int(q + 5)].max() for q in b])  # sharpness of the attack around each beat
    d = max(range(4), key=lambda m: lo[m::4].mean() / (lo.std() + 1e-6) + 0.5 * hi[m::4].mean() / (hi.std() + 1e-6))
    return d, hi


def analyze(path):
    """Return (name of the piece, its entry for work/rythme.json: dur, bpm, temps, mesures, db, grave, force)."""
    x = read(path)
    if len(x) < MIN_SECONDS * SR:
        raise SystemExit(f"music too short to find a rhythm in it ({len(x) / SR:.1f} s): {path}")
    S = spectrum(x)
    o, gr = novelty(S)
    best = tempo(o, *tempo_range(path))
    T = 60 * FPS / best
    b = beat_grid(o, T)
    d, hi = downbeat(b, o, gr)
    bt = b / FPS + N / 2 / SR  # in seconds, at the middle of the window
    ms = bt[d::4]
    rms = [float(20 * np.log10(np.sqrt((x[int(u * SR) : int(v * SR)] ** 2).mean()) + 1e-6)) for u, v in zip(ms[:-1], ms[1:])]
    bas = [float(10 * np.log10((S[int(u * FPS) : int(v * FPS), 1:7] ** 2).mean() + 1e-6)) for u, v in zip(ms[:-1], ms[1:])]
    return os.path.basename(path)[:-4], dict(
        dur=len(x) / SR,
        bpm=float(60 / np.median(np.diff(bt))),
        temps=[round(float(v), 3) for v in bt],
        mesures=[round(float(v), 3) for v in ms],
        db=[round(v, 1) for v in rms],
        grave=[round(v, 1) for v in bas],
        force=[round(float(v), 2) for v in hi],
    )


def silent_rhythm():
    """Return the rhythm of a film without music: half an hour at 100 bpm, under the name S100."""
    return {"S100": {"dur": 1800, "bpm": 100, "temps": [round(i * 0.6, 3) for i in range(3000)], "mesures": [round(i * 2.4, 3) for i in range(750)]}}


def music_files(film=None):
    """Return the musique/*.wav files of the film, sorted by name."""
    return sorted(glob.glob(glob.escape(film or project.D) + "/musique/*.wav"))


def compute(paths, processes=5):
    """Return {name: entry} for a list of music files, analyzed in parallel."""
    ffmpeg.require()
    with ProcessPoolExecutor(processes) as ex:
        return dict(ex.map(analyze, paths))


def print_summary(R):
    """Print, for each piece: length, tempo, number of bars, level and bass per group of four bars."""
    for n, r in R.items():
        print(
            f"{n:14s} {r['dur']:.0f}s bpm {r['bpm']:.1f} bars {len(r['mesures'])}\n  dB/4 bars",
            [round(float(np.mean(r["db"][i : i + 4]))) for i in range(0, len(r["db"]), 4)],
            "\n  bass     ",
            [round(float(np.mean(r["grave"][i : i + 4]))) for i in range(0, len(r["grave"]), 4)],
        )


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier rhythm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args(argv)
    film = project.D
    if not any(os.path.isdir(f"{film}/{d}") for d in ("musique", "originaux")):
        raise SystemExit(f"{film} is not a film folder (neither musique/ nor originaux/): go there, or run `atelier --folder FILM rhythm`")
    os.makedirs(film + "/work", exist_ok=True)
    paths = music_files(film)
    if not paths:
        with open(film + "/work/rythme.json", "w") as f:
            json.dump(silent_rhythm(), f)
        print("no music in musique/: silent rhythm S100 (100 bpm); the film will be rendered without sound")
        others = sorted(x for x in os.listdir(film + "/musique") if x.lower().endswith(OTHER_FORMATS + (".wav",))) if os.path.isdir(film + "/musique") else []
        if others:
            print(f"  ({', '.join(others)}: only files ending in .wav are read; convert with  ffmpeg -i music.mp3 music.wav)")
        return 0
    R = compute(paths)
    with open(film + "/work/rythme.json", "w") as f:
        json.dump(R, f)
    print_summary(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
