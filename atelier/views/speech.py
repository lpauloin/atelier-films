"""Shots that follow a sound heard in one go (a speech, a piece being played): the pictures change, the sound never slips.

voice_envelope(path, start, duration)      strength of the voice, 100 measurements per second
played_notes(wav, start, duration, fps)    which notes are being played at each frame of the film
VoiceLine      a line drawn across a view, vibrating with the voice (the theme draws the line)
CutAlong       several views in straight cuts along one continuous sound
SpeechShot     one speech in ONE shot: its own picture, cutaways from the same file, 3D scenes, photos
mark_sound(shot, …), sound_lines(shots)    what the sound tools need to know about those shots
"""

import functools

import numpy as np

from atelier.compose.easing import smootherstep
from atelier.core.engine import D
from atelier.media import ffmpeg


@functools.lru_cache(8)
def voice_envelope(path, start, duration):
    """Strength of the voice (0 to about 1) in `duration` seconds of the file from `start`, 100 measurements per second: quick to rise, slow to fall."""
    x = ffmpeg.sound(path, 8000, start=str(start), duration=str(duration), tolerant=True)
    m = len(x) // 80
    e = np.sqrt((x[: m * 80].reshape(m, 80) ** 2).mean(1))
    e = np.clip((e - np.percentile(e, 15)) / (np.percentile(e, 95) - np.percentile(e, 15) + 1e-6), 0, 1.2)
    o = np.zeros(m)
    v = 0.0
    for i in range(m):
        v += (e[i] - v) * (0.22 if e[i] > v else 0.055)
        o[i] = v
    return o


def played_notes(wav, start, duration, fps, lowest=48, n=36):
    """Notes played, frame by frame (`fps` frames per second): strength 0..1 of each of the `n` semitones from the midi note `lowest`.

    From spectral peaks (harmonics removed); a note rises sharply and falls gently. -> array (frames, n).
    """
    a = ffmpeg.sound(wav, 11025, start=str(start), duration=str(duration + 0.5), tolerant=True)
    N = 4096
    w = np.hanning(N)
    R = []
    fr = 440 * 2 ** ((lowest + np.arange(n + 24) - 69) / 12)
    a = np.pad(a, N // 2)
    for i in range(int(duration * fps)):
        c = int(i / fps * 11025)
        s = np.abs(np.fft.rfft(a[c : c + N] * w, 4 * N)) if c + N <= len(a) else np.zeros(2 * N + 1)
        e = np.array([s[int(f * 2 ** (-1 / 30) * 4 * N / 11025) : int(f * 2 ** (1 / 30) * 4 * N / 11025) + 2].max() for f in fr])
        R.append(e)
    R = np.log1p(np.array(R) * 6)
    R[:, 12:] -= 0.55 * R[:, :-12]  # the octave and the twelfth of a note are its harmonics, not other notes
    R[:, 19:] -= 0.30 * R[:, :-19]
    R = R[:, :n]
    V = np.maximum(0, R - np.percentile(R, 70, axis=1, keepdims=True))
    V[(V < np.roll(V, 1, 1)) | (V < np.roll(V, -1, 1))] = 0
    se = np.sort(V, 1)[:, -4][:, None]
    B = ((V >= np.maximum(se, 0.35 * V.max(1, keepdims=True))) & (V > 0.25 * np.percentile(V.max(1), 80))).astype(float)
    B = np.array([np.convolve(B[:, k], np.ones(5) / 5, "same") > 0.5 for k in range(n)]).T.astype(float)
    O = np.zeros_like(B)
    v = np.zeros(n)
    for i in range(len(B)):
        v = np.where(B[i] > 0, np.minimum(1, v + 0.34), np.maximum(0, v - 0.13))
        O[i] = v
    return O


class VoiceLine:
    """A shot during which a speech is heard: a line stretched across the bottom of the image vibrates with the voice.

    view = the view shown; f = file of originals/; ta = second of the source at the start of the shot; seg = (start,
    duration) of the whole speech; y = height of the line, k = its swing (fractions of the height).
    The theme writes `draw(o, y, x0, x1)`: its line along the heights `y` (one per column), from column x0 to x1.
    """

    lead = 0.25

    def __init__(s, view, f, ta, seg, y=0.925, k=0.030):
        s.v, s.f, s.ta, s.seg, s.y, s.k = view, f, ta, seg, y, k
        s.form = getattr(view, "form", "voice")

    def draw(s, o, y, x0, x1):
        raise NotImplementedError

    def image(s, t, d, W, H, under=None):
        o = s.v.image(t, d, W, H).copy()
        T = s.ta + t - s.lead
        e = voice_envelope(f"{D}/originals/{s.f}", s.seg[0], s.seg[1] + 0.6)
        q = float(np.interp((T - s.seg[0]) * 100, np.arange(len(e)), e))
        u = np.arange(W, dtype=np.float32) / W
        a = np.sin(np.pi * u) ** 0.6 * s.k * H * (0.05 + q)
        y = s.y * H + a * (np.sin(2 * np.pi * (3 * u - 1.9 * T)) + 0.45 * np.sin(2 * np.pi * (7 * u + 2.6 * T))) * 0.7
        x1 = W * smootherstep((T - s.seg[0] + 0.1) / 0.8)  # the line is drawn as the speech starts,
        x0 = W * smootherstep((T - s.seg[0] - s.seg[1] + 0.7) / 0.7)  # and leaves as it ends
        return s.draw(o, y, int(x0), max(2, int(x1))) if x1 - x0 > 4 else o


class CutAlong:
    """Several views in straight cuts along one continuous thread (a voice, a piece being played): segs = [(instant, view, seconds already elapsed in the view)]."""

    lead = 0.25

    def __init__(s, segs, name="cuts"):
        s.s = segs
        s.form = name

    def image(s, t, d, W, H, under=None):
        i = max(k for k, q in enumerate(s.s) if k == 0 or t - s.lead >= q[0] - 1e-4)
        a, v, o = s.s[i]
        f = s.s[i + 1][0] - a if i + 1 < len(s.s) else d - 2 * s.lead - a
        return v.image(t - a + o, f + 2 * s.lead, W, H)


class SpeechShot:
    """A speech heard in one go, in ONE shot. f = file of originals/, from a to z (seconds of the source).

    segs = [(instant since a, view)]; view: None = the picture of the speech; a number = another second of the same
    file (cutaway); (scene, start) = a 3D scene that contains the video; otherwise a view (a photo).
    thread = True: a line vibrates with the voice (not over a 3D scene). remaining = seconds kept after z.
    The theme says how each kind is built: clip(f, start, duration), scene(name, start, second of the source),
    voice(view, f, second of the source, (a, duration of the speech)).
    """

    lead = 0.25

    def clip(s, f, start, duration):
        raise NotImplementedError

    def scene(s, name, start, source_second):
        raise NotImplementedError

    def voice(s, view, f, source_second, speech):
        raise NotImplementedError

    def __init__(s, f, a, z, segs, remaining=0.6, thread=True):
        s.f, s.a, s.z, s.form, s.segs = f, a, z, "speech", []
        for i, (t0, v) in enumerate(segs):
            d = round((segs[i + 1][0] if i + 1 < len(segs) else z - a + remaining) - t0 + 0.1, 2)
            w = (
                s.clip(f, round(a + t0, 2), d)
                if v is None
                else s.clip(f, v, d)
                if isinstance(v, (int, float))
                else s.scene(v[0], v[1], a + t0)
                if isinstance(v, tuple)
                else v
            )
            s.segs.append((t0, d, s.voice(w, f, round(a + t0, 2), (a, round(z - a, 2))) if thread and not isinstance(v, tuple) else w))

    def image(s, t, d, W, H, under=None):
        u = t - s.lead
        i = max(k for k, q in enumerate(s.segs) if k == 0 or u >= q[0] - 1e-3)
        t0, du, v = s.segs[i]
        return v.image(t - t0, du + 2 * s.lead, W, H)


def mark_sound(p, what, f, a, duration, delay=0.0):
    """Mark the shot `p` with a sound line: `duration` seconds of the file f from second a, heard `delay` seconds after the shot starts; -> p."""
    p.sounds = getattr(p, "sounds", []) + [(what, f, a, duration, delay)]
    return p


def sound_lines(L):
    """The sound lines of the shots marked by `mark_sound`, for the voice tool: [{what, t (second of the film), src, a, d}]."""
    return [dict(what=q, t=round(p.t0 + r, 3), src=f, a=a, d=d) for p in L for q, f, a, d, r in getattr(p, "sounds", [])]
