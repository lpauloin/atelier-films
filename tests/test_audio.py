"""The sound tools: rhythm of the music, levels and loudness of a film, remix with voices, lip sync.

Everything runs on the demo film of conftest (a 40 s piece at 120 bpm) and on small sounds and videos made
here with ffmpeg. The tests marked `lent` need the preview of the film, rendered once per session.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import wave

import numpy as np
import pytest

from atelier import compat, demo
from atelier.audio import mix, levels, rhythm, voices

RHYTHM_KEYS = {"dur", "bpm", "temps", "mesures", "db", "grave", "force"}
SHAKE = "crop=640:360:80+12*sin(n*1.9)+7*sin(n*0.7):80+9*sin(n*2.3)+5*sin(n*1.1)"  # a hand-held camera, for the ffmpeg crop filter


def ffmpeg(*arguments):
    """Run ffmpeg quietly; fail the test if it fails."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", *arguments], check=True, capture_output=True)


def decode(path, rate=8000):
    """Return the sound of a file as mono float samples at `rate` Hz."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768


def tone(x, hz, rate=8000):
    """Return the share of the energy of `x` found at `hz` (within 5 Hz)."""
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / rate)
    return float(spectrum[np.abs(freqs - hz) < 5].sum() / (spectrum.sum() + 1e-12))


def streams(path):
    """Return the kinds of streams of a media file, e.g. ["video", "audio"]."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return r.stdout.split()


def clean(r):
    """Assert that a finished tool failed the way a user error must: a message, a non-zero code, no traceback."""
    assert r.returncode != 0
    assert "Traceback" not in r.stderr, r.stderr
    return r.stderr


def film_folder(path, **music):
    """Make a minimal film folder at `path` with pieces of music {name: (seconds, bpm)}; return its path as text."""
    os.makedirs(f"{path}/musique", exist_ok=True)
    for name, (seconds, bpm) in music.items():
        demo.music(f"{path}/musique/{name}.wav", seconds, bpm, seed=len(name))
    return str(path)


def rhythm_of(folder):
    with open(f"{folder}/work/rythme.json") as f:
        return json.load(f)


# ---------------------------------------------------------------- rhythm


def test_rhythm_of_the_demo_film(film):
    """conftest ran `atelier rhythm`: the 120 bpm piece is found, in the documented format"""
    R = rhythm_of(film)
    assert list(R) == ["DEMO"]
    r = R["DEMO"]
    assert set(r) == RHYTHM_KEYS
    assert r["dur"] == pytest.approx(40.0, abs=0.01)
    assert r["bpm"] == pytest.approx(120, abs=0.5)
    beats, bars = np.array(r["temps"]), r["mesures"]
    assert 76 <= len(beats) <= 80 and 0 <= beats[0] < 0.5 and beats[-1] < 40
    assert np.allclose(np.diff(beats), 0.5, atol=0.03), "beats are half a second apart at 120 bpm"
    assert any(bars == r["temps"][d::4] for d in range(4)), "a bar opens every fourth beat"
    assert len(r["db"]) == len(r["grave"]) == len(bars) - 1
    assert len(r["force"]) == len(beats)
    assert all(-30 < v < 0 for v in r["db"]) and all(v > 0 for v in r["force"])
    assert all(round(v, 3) == v for v in r["temps"]), "times are rounded to the millisecond"


def test_rhythm_steps(tmp_path):
    """each named step of the algorithm, on a 96 bpm piece"""
    f = str(tmp_path / "piece.wav")
    demo.music(f, 20, 96, seed=3)
    x = rhythm.read(f)
    assert x.dtype == np.float32 and len(x) == pytest.approx(20 * rhythm.SR, abs=rhythm.SR // 10)
    S = rhythm.spectrum(x)
    assert S.shape == ((len(x) - rhythm.N) // rhythm.HOP, rhythm.N // 2 + 1) and S.min() >= 0
    o, bass = rhythm.novelty(S)
    assert len(o) == len(bass) == len(S) and o.min() >= 0 and o.std() == pytest.approx(1, abs=1e-3)
    bpm = rhythm.tempo(o)
    assert bpm == pytest.approx(96, abs=0.5)
    assert 180 <= rhythm.tempo(o, 180, 200) < 200, "the tempo is searched inside the given range only"
    grid = rhythm.beat_grid(o, 60 * rhythm.FPS / bpm)
    assert np.allclose(np.diff(grid), 60 * rhythm.FPS / 96, atol=1.5) and grid[-1] < len(o)
    first, strength = rhythm.downbeat(grid, o, bass)
    assert first in range(4) and len(strength) == len(grid)
    name, entry = rhythm.analyze(f)
    assert name == "piece" and set(entry) == RHYTHM_KEYS and entry["bpm"] == pytest.approx(96, abs=0.5)


def test_tempo_range(tmp_path):
    """the longest matching key of tempos.json wins; without a match, the wide default range"""
    table = {"AB": [100, 130], "AB1": [70, 92]}
    assert rhythm.tempo_range("x/AB1_slow.wav", table) == (70, 92)
    assert rhythm.tempo_range("x/AB2.wav", table) == (100, 130)
    assert rhythm.tempo_range("x/other.wav", table) == rhythm.DEFAULT_RANGE == (70, 170)
    (tmp_path / "tempos.json").write_text(json.dumps({"N": [80, 100]}))
    assert rhythm.tempo_ranges(str(tmp_path)) == {"N": [80, 100]}
    assert rhythm.tempo_range(str(tmp_path / "N1.wav")) == (80, 100), "by default the table is read next to the file"
    assert rhythm.tempo_ranges(str(tmp_path / "nowhere")) == {}
    for wrong in ('{"N": [100, 80]}', '{"N": 90}', "[1, 2]", "{not json"):
        (tmp_path / "tempos.json").write_text(wrong)
        with pytest.raises(SystemExit, match="tempos.json"):
            rhythm.tempo_ranges(str(tmp_path))


def test_tempos_json_is_obeyed(tmp_path, run):
    """a 100 bpm piece is found at 100, and at 200 when tempos.json asks for 180 to 220; other pieces keep the default"""
    folder = film_folder(tmp_path / "film", DOUBLE=(30, 100), OTHER=(20, 100))
    r = run("--folder", folder, "rhythm")
    assert r.returncode == 0, r.stderr
    assert "bpm 100.0" in r.stdout and "bars" in r.stdout
    assert rhythm_of(folder)["DOUBLE"]["bpm"] == pytest.approx(100, abs=0.5)
    with open(f"{folder}/musique/tempos.json", "w") as f:
        json.dump({"DOU": [180, 220]}, f)
    assert run("--folder", folder, "rhythm").returncode == 0
    R = rhythm_of(folder)
    assert list(R) == ["DOUBLE", "OTHER"], "one entry per piece, in name order"
    assert R["DOUBLE"]["bpm"] == pytest.approx(200, abs=1)
    assert R["OTHER"]["bpm"] == pytest.approx(100, abs=0.5)
    assert len(R["DOUBLE"]["temps"]) == pytest.approx(100, abs=4), "twice as many beats: 30 s at 200 bpm"


def test_film_without_music_gets_a_silent_rhythm(tmp_path, run):
    """no .wav in musique/: rythme.json holds S100, 100 bpm, and the tool says the film will be silent"""
    folder = film_folder(tmp_path / "film")
    open(f"{folder}/musique/song.mp3", "w").close()
    r = run("--folder", folder, "rhythm")
    assert r.returncode == 0, r.stderr
    assert "silent rhythm S100" in r.stdout
    assert "song.mp3" in r.stdout and ".wav" in r.stdout, "a music file in another format is pointed out"
    R = rhythm_of(folder)
    assert R == rhythm.silent_rhythm() and list(R) == ["S100"]
    s = R["S100"]
    assert set(s) == {"dur", "bpm", "temps", "mesures"} and s["bpm"] == 100
    assert len(s["temps"]) == 3000 and s["temps"][:3] == [0.0, 0.6, 1.2] and s["mesures"][:2] == [0.0, 2.4]


def test_rhythm_user_errors(tmp_path, run, env):
    """not a film folder, unreadable music, music too short, ffmpeg missing: a message and a non-zero code"""
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "is not a film folder" in clean(run("--folder", str(empty), "rhythm"))
    assert not os.path.exists(empty / "work" / "rythme.json"), "no rhythm is written in a folder that is not a film"

    bad = film_folder(tmp_path / "bad")
    with open(f"{bad}/musique/NOISE.wav", "wb") as f:
        f.write(b"this is not a sound file")
    assert "unreadable sound" in clean(run("--folder", bad, "rhythm"))
    assert not os.path.exists(f"{bad}/work/rythme.json")

    short = film_folder(tmp_path / "short", BLIP=(1, 120))
    assert "too short" in clean(run("--folder", short, "rhythm"))

    good = film_folder(tmp_path / "good", OK=(5, 120))
    nothing = tmp_path / "no_programs"
    nothing.mkdir()
    r = subprocess.run(
        [sys.executable, "-m", "atelier.audio.rhythm"],
        cwd=good,
        env=dict(env, PROJET=good, ATELIER_PROJECT=good, PATH=str(nothing)),
        capture_output=True,
        text=True,
    )
    assert "ffmpeg not found" in clean(r)


def test_nothing_runs_at_import(tmp_path, env):
    """importing the sound tools in an empty folder reads nothing, writes nothing and parses no argument"""
    modules = [
        "atelier.media.ffmpeg",
        "atelier.media.lufs",
        "atelier.media.timeline",
        "atelier.audio.rhythm",
        "atelier.audio.levels",
        "atelier.audio.loudness",
        "atelier.audio.mix",
        "atelier.audio.voices",
        "atelier.audio.lipsync",
    ]
    e = {k: v for k, v in env.items() if k not in ("PROJET", "ATELIER_PROJECT")}
    r = subprocess.run(
        [sys.executable, "-c", "import sys; sys.argv[1:] = ['--bogus']; import " + ", ".join(modules)], cwd=tmp_path, env=e, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout == "" and os.listdir(tmp_path) == []
    for m in modules[3:]:
        h = subprocess.run([sys.executable, "-m", m, "-h"], cwd=tmp_path, env=e, capture_output=True, text=True)
        assert h.returncode == 0 and h.stdout.startswith("usage: atelier "), m


def test_french_names_still_resolve(tmp_path, run):
    """The names from before the translation still lead to the same tools, as modules and as commands."""
    french = ["rythme", "niveaux", "volumes", "mixage", "voix", "synchro"]
    assert [compat.full_name(name) for name in french] == [f"atelier.audio.{name}" for name in ("rhythm", "levels", "loudness", "mix", "voices", "lipsync")]
    assert run("niveaux", "nothing.mp4").stderr == run("levels", "nothing.mp4").stderr != ""
    folder = film_folder(tmp_path / "old_names", PIECE=(8, 120))
    assert run("--dossier", folder, "rythme").returncode == 0 and "PIECE" in rhythm_of(folder), "the French command and its --dossier option"


# ---------------------------------------------------------------- levels and loudness


@pytest.fixture(scope="module")
def film_sound(film, run):
    """the sound of the montage alone, built by `atelier loudness` -> (file, what the tool printed)"""
    r = run("loudness")
    assert r.returncode == 0, r.stderr
    return f"{film}/work/essai.m4a", r.stdout


@pytest.fixture(scope="session")
def preview(film, run):
    """the preview of the demo film, rendered once per session (about half a minute)"""
    f = f"{film}/{os.path.basename(film)} - preview.mp4"
    if not os.path.exists(f):
        r = run("preview")
        assert r.returncode == 0, r.stderr[-3000:]
    return f


LOUDNESS_LINE = re.compile(r"^(.{18}) (\S+)\s+(\d+):(\d\d\.\d)\s+(\d+) s  (-?\d+\.\d) LUFS  gain (-?[\d.]+)$")


def loudness_lines(text):
    """Return the parsed lines "chapter  music  m:ss.s  length s  loudness LUFS  gain g" of what `atelier loudness` printed."""
    found = [LOUDNESS_LINE.match(line) for line in text.splitlines() if "LUFS" in line]
    assert found and all(found), text
    return found


def test_loudness_builds_and_measures_the_sound(film, film_sound):
    """without an argument: work/essai.m4a is written and each chapter gets a line with its loudness"""
    path, printed = film_sound
    assert streams(path) == ["audio"]
    lines = loudness_lines(printed)
    assert len(lines) == 1 and lines[0][2] == "DEMO" and lines[0][3] == "0"
    assert -17 < float(lines[0][6]) < -13, "the sound of a render is leveled around -15 LUFS"
    assert int(lines[0][5]) == pytest.approx(len(decode(path)) / 8000, abs=1), "the chapter lasts as long as the sound built"


def test_levels_of_a_sound(film_sound, run):
    """`atelier levels file`: one line per block of music, then the final fade per half second"""
    path, _ = film_sound
    r = run("levels", path)
    assert r.returncode == 0, r.stderr
    block, end = r.stdout.strip().splitlines()
    m = re.match(r"DEMO\s+0\.0 ->\s+(\d+\.\d) s\s+(-\d+\.\d) dB$", block)
    assert m and -25 < float(m[2]) < -8, block
    assert end.startswith("end, per half second: ")
    fade = [int(v) for v in end.split(": ")[1].split()]
    assert len(fade) == 14 and fade[-1] < fade[0] - 5, "the last half second is quieter than seven seconds before the end"


def test_level_and_report():
    """the measure itself: RMS in dB between two instants, gaps between blocks, dip at a join"""
    t = np.arange(levels.F * 20) / levels.F
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    x[levels.F * 10 :] *= 0.5  # second block 6 dB quieter
    x[int(levels.F * 9.8) : int(levels.F * 10.2)] = 0  # a hole at the join
    assert levels.level(x, 1, 9) == pytest.approx(-3.01, abs=0.01)
    assert levels.level(x, 11, 19) == pytest.approx(-9.03, abs=0.01)
    assert levels.level(x, 30, 31) == -99.0 and levels.level(x, -5, 0) == -99.0, "outside the sound"
    S = [("A", 0, 0.0, 10.0, 0.05, 1.2, 0.0, 0.0), ("B", 0, 10.0, 10.0, 0.05, 1.2, 0.0, 0.0), ("JINGLE", 0, 20.0, 2.0, 0, 0, 0, 0)]
    lines = levels.report(x, S, 20.0)
    assert len(lines) == 3, "blocks shorter than 3 s are left out"
    assert re.match(r"A\s+0\.0 ->\s+10\.0 s\s+-3\.0 dB$", lines[0])
    assert "gap -6.0" in lines[1] and "dip at the join -1" in lines[1] and lines[1].endswith("!!")
    assert lines[2].startswith("end, per half second: ") and len(lines[2].split(": ")[1].split()) == 14


def test_levels_and_loudness_user_errors(tmp_path, run):
    """missing file, file without sound, rhythm not computed yet"""
    assert "not found" in clean(run("levels", "nothing.mp4"))
    assert "not found" in clean(run("loudness", "nothing.mp4"))
    mute = str(tmp_path / "mute.mp4")
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x90:rate=10:duration=1", "-c:v", "mpeg4", mute)
    assert "unreadable sound" in clean(run("levels", mute))
    assert "ffmpeg failed" in clean(run("loudness", mute))
    folder = film_folder(tmp_path / "film", A=(5, 120))
    for tool in ("loudness", "prepare_clips", "voices"):
        assert "atelier rhythm" in clean(run("--folder", folder, tool)), tool


@pytest.mark.slow
def test_levels_of_the_preview(preview, run):
    """`atelier levels` alone measures the preview of the film"""
    r = run("levels")
    assert r.returncode == 0, r.stderr
    assert re.match(r"DEMO\s+0\.0 ->\s+\d+\.\d s\s+-\d+\.\d dB\nend, per half second: ", r.stdout), r.stdout


@pytest.mark.slow
def test_loudness_of_the_preview(preview, film_sound, run):
    """the rendered preview is as loud as the sound built alone: same mix"""
    r = run("loudness", preview)
    assert r.returncode == 0, r.stderr
    assert "essai.m4a" not in r.stdout
    assert float(loudness_lines(r.stdout)[0][6]) == pytest.approx(float(loudness_lines(film_sound[1])[0][6]), abs=0.5)


# ---------------------------------------------------------------- remix


def test_envelope_and_db():
    """the music goes down 0.6 s before a voice and comes back 1.2 s after; close voices keep it down"""
    sr = mix.SR
    one = mix.envelope([dict(t=2.0, dur=1.0, baisse=13)], 6 * sr)
    assert len(one) == 6 * sr
    assert one[int(1.3 * sr)] == 0 and one[int(4.3 * sr)] == 0, "untouched away from the voice"
    assert 0 < one[int(1.7 * sr)] < 13 and 0 < one[int(3.6 * sr)] < 13, "on its way down, then up"
    assert one[int(2.0 * sr) : int(3.0 * sr)].min() == pytest.approx(13, abs=0.05), "fully down under the voice"
    assert np.abs(np.diff(one)).max() < 0.01, "no jolt"
    two = mix.envelope([dict(t=5.0, dur=1.0), dict(t=2.0, dur=1.0)], 9 * sr)
    assert two[int(4.0 * sr)] == pytest.approx(13, abs=0.05), "13 dB by default, kept down between two voices 2 s apart"
    far = mix.envelope([dict(t=1.0, dur=1.0), dict(t=6.0, dur=1.0)], 9 * sr)
    assert far[int(4.0 * sr)] == 0, "the music comes back between two voices 4 s apart"
    assert mix.db(np.full(1000, 0.5, np.float32)) == pytest.approx(-6.02, abs=0.01)


def test_music_of_the_chapters(film):
    """the music laid end to end, from the eight values `montage.layout` gives per block (seven used to be expected)"""
    S = [("DEMO", 2.0, 0.0, 3.0, 0.5, 1.0, -6.0, 0.0), ("DEMO", 10.0, 3.0, 2.0, 0.05, 1.0, 0.0, 0.0)]
    o = mix.music(S, 5.0)
    assert o.shape == (5 * mix.SR + 1, 2) and o.dtype == np.float32
    first, second = o[int(1.0 * mix.SR) : int(2.5 * mix.SR)], o[int(3.3 * mix.SR) : int(4.0 * mix.SR)]
    assert mix.db(second) - mix.db(first) == pytest.approx(6, abs=2.5), "the gain of each block is applied"
    assert np.abs(o[:100]).max() < 0.01 and np.abs(o[-2000:]).max() < 0.02, "faded in and out"
    with pytest.raises(SystemExit, match="music not found"):
        mix.music([("ABSENT", 0, 0, 1, 0, 0, 0, 0)], 1.0)


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    """a 3 s voice (a 330 Hz tone), and the voix.json that places it 6 s into the film -> (folder, list, sound)"""
    d = tmp_path_factory.mktemp("voice")
    sound = str(d / "voice.wav")
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=330:duration=3", "-ac", "2", "-ar", "48000", sound)
    with open(d / "voix.json", "w") as f:
        json.dump([{"son": sound, "t": 6.0, "baisse": 13, "gain": 6}], f)
    return d, str(d / "voix.json"), sound


def check_remix(r, output, film):
    """what a remix must give: the report, a film with image and sound, the raw mix, the voice where it was placed"""
    assert r.returncode == 0, r.stderr
    line, written = r.stdout.strip().splitlines()
    assert re.match(r"0:06\.0 voice\.wav 3\.0 s, voice above the music: -?\d+ dB$", line), line
    assert re.match(r"written: .* \(music and voices, \d+\.\d s\)$", written), written
    assert streams(output) == ["video", "audio"]
    raw = f"{film}/work/mixage/{os.path.splitext(os.path.basename(output))[0]}.wav"
    assert os.path.isfile(raw)
    for sound in (raw, output):
        x = decode(sound)
        assert tone(x[int(6.5 * 8000) : int(8.5 * 8000)], 330) > 0.5, f"the voice is heard at 6 s in {sound}"
        assert tone(x[int(12 * 8000) : int(14 * 8000)], 330) < 0.01, f"and not elsewhere in {sound}"
    with_voice = decode(raw)
    return float(np.sqrt((with_voice[int(1 * 8000) : int(4 * 8000)] ** 2).mean()))


def test_simple_remix(film, voice, run):
    """a film without sound gets the music of the montage and the voice on top"""
    d, voices, _ = voice
    silent, output = str(d / "silent.mp4"), str(d / "remix.mp4")
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=30", "-c:v", "mpeg4", "-q:v", "9", silent)
    assert check_remix(run("mix", silent, output, voices), output, film) > 0.01, "the music plays before the voice"


@pytest.mark.slow
def test_remix_keeps_the_image_of_the_preview(film, preview, voice, run):
    """remixing the preview copies its image untouched and redoes only the sound"""
    d, voices, _ = voice
    output = str(d / "preview_remix.mp4")
    check_remix(run("mix", preview, output, voices, "story"), output, film)

    def image(path):
        return subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v", "-c", "copy", "-f", "md5", "-"], capture_output=True, check=True).stdout

    assert image(output) == image(preview)


def test_remix_user_errors(film, voice, run, tmp_path):
    """no film, no list, a voice after the end, output over the input, unknown montage"""
    d, voices, sound = voice
    silent = str(tmp_path / "silent.mp4")
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x90:rate=10:duration=2", "-c:v", "mpeg4", silent)
    out = str(tmp_path / "out.mp4")
    assert "film to remix not found" in clean(run("mix", "nothing.mp4", out, voices))
    if not os.path.exists(f"{film}/work/voix.json"):
        assert "atelier voices" in clean(run("mix", silent, out)), "the default list is work/voix.json, made by `atelier voices`"
    assert "must be another file" in clean(run("mix", silent, silent, voices))
    assert "montage not found: nowhere.py" in clean(run("mix", silent, out, voices, "nowhere"))
    late = str(tmp_path / "late.json")
    with open(late, "w") as f:
        json.dump([{"son": sound, "t": 500.0}], f)
    assert "after the end of the film" in clean(run("mix", silent, out, late))
    with open(late, "w") as f:
        json.dump([{"t": 1.0}], f)
    assert "each voice is" in clean(run("mix", silent, out, late))
    assert not os.path.exists(out)


# ---------------------------------------------------------------- voices and lip sync

SPEECH = "TEST_speech.mp4"
VOICE_MONTAGE = '''"""test montage for `atelier voices`: three marked sounds, one per treatment"""
from atelier.core.montage import Chapter, P
from atelier.themes import thread_bricks as fil_briques


def film():
    v = "TEST_speech.mp4"
    shots = [P(None, 8), fil_briques.son(P(None, 8), "discours d'essai", v, 0.5, 3.0), fil_briques.son(P(None, 8), "piano d'essai", v, 0.0, 2.0, 0.5)]
    return [Chapter("Voices", "DEMO", 0, shots + [fil_briques.son(P(None, 8), "ambiance d'essai", v, 1.0, 2.5)])]
'''


@pytest.fixture(scope="module")
def speech(film, tmp_path_factory):
    """a 4 s hand-held video with a 220 Hz tone in originaux/, and a montage that marks three sounds in it; removed afterwards"""
    d = tmp_path_factory.mktemp("speech")
    still, video, montage = str(d / "still.png"), f"{film}/originaux/{SPEECH}", f"{film}/voices_test_montage.py"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=800x520:rate=30", "-frames:v", "1", still)
    ffmpeg(
        "-loop",
        "1",
        "-framerate",
        "30",
        "-i",
        still,
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=220:duration=4",
        "-vf",
        SHAKE,
        "-t",
        "4",
        "-c:v",
        "mpeg4",
        "-q:v",
        "3",
        "-c:a",
        "aac",
        video,
    )
    with open(montage, "w") as f:
        f.write(VOICE_MONTAGE)
    yield video
    for f in (video, montage, f"{film}/work/voix.json"):
        if os.path.exists(f):
            os.remove(f)
    shutil.rmtree(f"{film}/work/voix", ignore_errors=True)


def test_treatment():
    """the first word of what is heard chooses filter, loudness, final fade and how far the music goes down"""
    assert voices.treatment("discours du maire") == (voices.VOICE, -15.5, 0.1, 14)
    assert voices.treatment("piano à quatre mains") == (voices.PIANO, -15, 0.35, 0)
    assert voices.treatment("ambiance de rivière") == (voices.AMBIENCE, -24, 0.35, 4)
    assert voices.treatment("les vœux du matin") == (voices.VOICE, -15.5, 0.1, 0), "music already low in the montage"


def test_voices_of_a_montage(film, speech, run):
    """`atelier voices montage`: one cleaned WAV per marked sound, and work/voix.json ready for the remix"""
    r = run("voices", "voices_test_montage")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert len(lines) == 4 and lines[-1] == "3 sounds -> work/voix.json"
    assert re.match(r"0:\d\d\.\d\d discours d'essai 3\.0 s, -?\d+\.\d -> -15\.5 LUFS$", lines[0]), lines[0]
    assert lines[1].endswith("-> -15 LUFS") and lines[2].endswith("-> -24 LUFS")
    with open(f"{film}/work/voix.json") as f:
        V = json.load(f)
    assert [set(v) for v in V] == [{"son", "t", "baisse", "quoi", "src", "a", "d"}] * 3
    assert [v["son"] for v in V] == ["work/voix/00.wav", "work/voix/01.wav", "work/voix/02.wav"]
    assert [v["baisse"] for v in V] == [14, 0, 4]
    assert [(v["src"], v["a"], v["d"]) for v in V] == [(SPEECH, 0.5, 3.0), (SPEECH, 0.0, 2.0), (SPEECH, 1.0, 2.5)]
    assert V[0]["t"] < V[1]["t"] < V[2]["t"] and V[0]["t"] == pytest.approx(4, abs=0.3), "the second shot starts after 8 beats at 120 bpm"
    for v in V:
        with wave.open(f"{film}/{v['son']}") as w:
            assert (w.getframerate(), w.getnchannels()) == (48000, 2)
            assert w.getnframes() / 48000 == pytest.approx(v["d"], abs=0.05)
        assert tone(decode(f"{film}/{v['son']}"), 220) > 0.5, "the tone of the video is in the extracted sound"
    loud, soft = (decode(f"{film}/{V[i]['son']}") for i in (0, 2))
    assert mix.db(loud) - mix.db(soft) == pytest.approx(8.5, abs=2), "a voice at -15.5 LUFS, an ambience at -24"


def test_voices_user_errors(film, speech, run):
    """a marked sound whose video is missing stops the tool with its name"""
    with open(f"{film}/voices_broken_montage.py", "w") as f:
        f.write(VOICE_MONTAGE.replace("TEST_speech.mp4", "TEST_absent.mp4"))
    try:
        error = clean(run("voices", "voices_broken_montage"))
    finally:
        os.remove(f"{film}/voices_broken_montage.py")
    assert "not found" in error and "TEST_absent.mp4" in error and "discours d'essai" in error
    assert "montage not found: nowhere.py" in clean(run("voices", "nowhere"))


def test_lip_sync(film, speech, run, tmp_path):
    """a film that shows the source at the right instant has an offset of 0; shifted by 0.2 s, the offset is found"""
    voices = str(tmp_path / "sync.json")
    with open(voices, "w") as f:
        json.dump([{"quoi": "speech", "t": 1.0, "src": SPEECH, "a": 0.0, "d": 4.0}], f)
    for delay, expected in ((1.0, 0.0), (1.2, 0.2)):
        shown = str(tmp_path / f"film_{delay}.mp4")  # the source, after `delay` seconds of its first image
        ffmpeg("-i", speech, "-vf", f"tpad=start_duration={delay}:start_mode=clone", "-an", "-c:v", "mpeg4", "-q:v", "3", shown)
        r = run("lipsync", shown, voices)
        assert r.returncode == 0, r.stderr
        m = re.match(r"speech 0\.0 \| worst offset (\d\.\d\d) s over (\d) images \[", r.stdout)
        assert m and float(m[1]) == pytest.approx(expected, abs=0.04) and int(m[2]) == 3, r.stdout
    unrelated = str(tmp_path / "unrelated.mp4")
    ffmpeg("-f", "lavfi", "-i", "color=c=gray:size=320x180:rate=30:duration=6", "-c:v", "mpeg4", unrelated)
    r = run("lipsync", unrelated, voices)
    assert r.returncode == 0 and "nothing comparable" in r.stdout


def test_lip_sync_user_errors(film, speech, run, tmp_path):
    """no film, no list, a list that does not come from `atelier voices`, a missing source"""
    voices = str(tmp_path / "sync.json")
    assert "film to check not found" in clean(run("lipsync", "nothing.mp4"))
    assert "list of sounds not found" in clean(run("lipsync", speech, voices))
    with open(voices, "w") as f:
        json.dump([{"son": "x.wav", "t": 1.0}], f)
    assert "lacks src, a, d" in clean(run("lipsync", speech, voices))
    with open(voices, "w") as f:
        json.dump([{"t": 1.0, "src": "TEST_absent.mp4", "a": 0, "d": 3}], f)
    assert "original video not found" in clean(run("lipsync", speech, voices))
