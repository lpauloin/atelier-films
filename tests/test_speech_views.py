"""Shots that follow a sound: the envelope of a voice, the notes played, straight cuts along a speech."""

import os
import shutil
import wave

import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.views import speech

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
W, H = 64, 36


def write_wav(path, samples, rate=22050):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(samples, -1, 1) * 32000).astype(np.int16).tobytes())
    return str(path)


def tone(frequency, seconds, rate=22050):
    return np.sin(2 * np.pi * frequency * np.arange(int(seconds * rate)) / rate)


def test_voice_envelope_rises_fast_and_falls_slowly(tmp_path):
    silence = np.zeros(22050 // 2)
    f = write_wav(tmp_path / "v.wav", np.r_[silence, 0.8 * tone(300, 0.5), silence, silence])
    e = speech.voice_envelope(f, 0, 2.0)
    assert len(e) == 200 and e[:45].max() < 0.05, "100 measurements a second; silence first"
    assert e[60] > 0.6 and e[95] > 0.9, "the voice comes up within a tenth of a second"
    assert 0.02 < e[115] < e[105] < e[99], "and dies away more slowly"
    assert len(speech.voice_envelope(f, "0.5", "0.5")) == 50, "a part of the file"
    assert speech.voice_envelope(f, 0, 2.0) is e


def test_played_notes_finds_the_note(tmp_path):
    a4 = 0.6 * (tone(440, 1.5) + 0.3 * tone(880, 1.5))  # with its octave harmonic
    f = write_wav(tmp_path / "n.wav", np.r_[np.zeros(11025), a4])
    N = speech.played_notes(f, 0, 2.0, 10, lowest=57, n=24)  # from the A below: A4 is semitone 12
    assert N.shape == (20, 24) and N.min() >= 0 and N.max() <= 1
    assert N[:4].max() == 0, "nothing is played yet"
    assert N[12].argmax() == 12 and N[12, 12] == 1.0 and N[12, 0] == 0, "the note itself, not its harmonics nor its neighbours"
    assert N[12, 23] == 0 or N[12, 23] < N[12, 12]


def test_voice_line_asks_the_theme_for_its_line(film, tmp_path):
    f = write_wav(f"{film}/originals/ZZ_voice.wav", 0.8 * tone(300, 4.5))
    drawn = []

    class Line(speech.VoiceLine):
        def draw(s, o, y, x0, x1):
            drawn.append((len(y), float(np.ptp(y)), x0, x1))
            return o

    class Still:
        form = "portrait"

        def image(s, t, d, W, H):
            return np.zeros((H, W, 3), np.uint8)

    try:
        v = Line(Still(), "ZZ_voice.wav", 0.0, (0.5, 3.0))
        assert v.form == "portrait"
        v.image(0.25, 4, W, H)
        assert drawn == [], "before the speech: no line"
        v.image(0.25 + 1.5, 4, W, H)
        n, swing, x0, x1 = drawn[-1]
        assert n == W and swing > 0.05 and (x0, x1) == (0, W), "one height per column, swinging with the voice, across the frame"
        v.image(0.25 + 3.2, 4, W, H)
        assert drawn[-1][2] > 0, "it leaves from the left as the speech ends"
    finally:
        os.remove(f)


class Shot:
    def __init__(s, name):
        s.name, s.asked = name, []

    def image(s, t, d, W, H):
        s.asked.append((round(t, 3), round(d, 3)))
        return s.name


def test_cut_along_keeps_each_view_on_its_own_clock():
    a, b = Shot("a"), Shot("b")
    v = speech.CutAlong([(0.0, a, 0.0), (1.0, b, 0.0), (2.0, a, 5.0)], "piano")
    assert v.form == "piano"
    assert [v.image(0.25 + u, 4.5, W, H) for u in (-0.2, 0.5, 1.0, 1.9, 2.5)] == ["a", "a", "b", "b", "a"]
    assert a.asked == [(0.05, 1.5), (0.75, 1.5), (5.75, 2.5)] and b.asked == [(0.25, 1.5), (1.15, 1.5)]


def test_speech_shot_builds_each_kind_of_picture():
    class Speech(speech.SpeechShot):
        def clip(s, f, start, duration):
            return Shot(("clip", f, start, duration))

        def scene(s, name, start, source_second):
            return Shot(("scene", name, start, source_second))

        def voice(s, view, f, source_second, speech_):
            return Shot(("voice", view.name, f, source_second, speech_))

    photo = Shot("photo")
    v = Speech("talk.mov", 10.0, 14.0, [(0.0, None), (1.0, 20.0), (2.0, ("room", 3.0)), (3.0, photo)])
    kinds = [w.name for _, _, w in v.segs]
    assert kinds[0] == ("voice", ("clip", "talk.mov", 10.0, 1.1), "talk.mov", 10.0, (10.0, 4.0)), "the picture of the speech, under the voice line"
    assert kinds[1][1] == ("clip", "talk.mov", 20.0, 1.1), "a cutaway: another second of the same file"
    assert kinds[2] == ("scene", "room", 3.0, 12.0), "a 3D scene: no line over it"
    assert kinds[3][:2] == ("voice", "photo") and v.segs[3][1] == pytest.approx(1.7), "the last one lasts to the end of the speech and a little more"
    assert v.image(0.25 + 2.5, 5, W, H) == kinds[2] and v.segs[2][2].asked == [(0.75, 1.6)]
    plain = Speech("talk.mov", 10.0, 14.0, [(0.0, None), (3.0, photo)], thread=False)
    assert plain.segs[0][2].name[0] == "clip" and plain.segs[1][2] is photo


def test_sound_lines_of_marked_shots():
    class P:
        t0 = 12.3456

    p = speech.mark_sound(speech.mark_sound(P(), "voice", "a.mov", 1.0, 2.0), "voice", "b.mov", 3.0, 4.0, 0.5)
    assert speech.sound_lines([p, P()]) == [dict(what="voice", t=12.346, src="a.mov", a=1.0, d=2.0), dict(what="voice", t=12.846, src="b.mov", a=3.0, d=4.0)]
