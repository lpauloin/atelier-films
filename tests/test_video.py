"""The video tools: analysis of the videos, stabilization and shake, the clips of a film, backdrops, sound of the videos.

The videos are made here with ffmpeg (a test pattern, still or held by a shaking hand, with a tone), put in
the originaux/ folder of the demo film for the time of this file, then removed.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import wave

import cv2
import numpy as np
import pytest

from atelier import compat, paths
from atelier.video import analyze, clips, backdrop, backdrop_photos, stabilize, shake, videos
from atelier.video import sound_analysis as video_sound

CALM, SHAKY, MUTE = "PXL_20261223_101010123.mp4", "PXL_20261223_111111456.mp4", "PXL_20261223_121212789.mp4"
LAYOUT = "TEST_layout.mp4"
SHAKE = "crop=640:360:80+12*sin(n*1.9)+7*sin(n*0.7):80+9*sin(n*2.3)+5*sin(n*1.1)"  # a hand-held camera, for the ffmpeg crop filter
ENCODE = ["-c:v", "mpeg4", "-q:v", "3", "-c:a", "aac"]


def ffmpeg(*arguments):
    """Run ffmpeg quietly; fail the test if it fails."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", *arguments], check=True, capture_output=True)


def probe(path):
    """Return {"video": (width, height, images), "audio": True} for the streams a media file has."""
    c = ["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,width,height,nb_read_frames", "-of", "json", path]
    found = {}
    for s in json.loads(subprocess.run(c, capture_output=True, text=True, check=True).stdout)["streams"]:
        found[s["codec_type"]] = (s["width"], s["height"], int(s["nb_read_frames"])) if s["codec_type"] == "video" else True
    return found


def clean(r):
    """Assert that a finished tool failed the way a user error must: a message, a non-zero code, no traceback."""
    assert r.returncode != 0
    assert "Traceback" not in r.stderr, r.stderr
    return r.stderr


def layout_scene(w=800, h=600):
    """Return a model layout to test backdrops: a plain light wall on top, a textured table below, a dark train where they meet; and the mask of the train."""
    rng = np.random.default_rng(7)
    a = np.full((h, w, 3), (226, 228, 230), np.uint8)
    table = int(h * 0.58)
    a[table:] = cv2.GaussianBlur(np.clip(rng.normal((70, 100, 120), 30, (h - table, w, 3)), 0, 255).astype(np.uint8), (0, 0), 3)
    m = np.zeros((h, w), np.uint8)
    for image, color in ((a, (30, 40, 150)), (m, 255)):
        cv2.rectangle(image, (int(w * 0.3), int(h * 0.44)), (int(w * 0.7), int(h * 0.62)), color, -1)
    for x in (0.38, 0.5, 0.62):  # pantographs: thin lines above the train, inside a mask that is too generous
        cv2.line(a, (int(w * x), int(h * 0.44)), (int(w * x), int(h * 0.30)), (40, 40, 40), 3)
        cv2.rectangle(m, (int(w * x) - 10, int(h * 0.30)), (int(w * x) + 10, int(h * 0.44)), 255, -1)
    return a, m


def green_backdrop(w=1200, h=675):
    """Return a backdrop that cannot be mistaken for the scene: green, lighter towards the top."""
    b = np.zeros((h, w, 3), np.uint8)
    b[..., 1] = np.linspace(230, 120, h, dtype=np.uint8)[:, None]
    b[..., 0] = 40
    return b


@pytest.fixture(scope="module")
def originals(film, tmp_path_factory):
    """three videos in originaux/: a still pattern with a 440 Hz tone, the same held by a shaking hand with a 220 Hz tone, a moving pattern without sound"""
    d = tmp_path_factory.mktemp("videos")
    still = str(d / "still.png")
    o = film + "/originaux/"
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
        "sine=frequency=440:duration=4",
        "-vf",
        "crop=640:360:80:80",
        "-t",
        "4",
        *ENCODE,
        o + CALM,
    )
    ffmpeg("-loop", "1", "-framerate", "30", "-i", still, "-f", "lavfi", "-i", "sine=frequency=220:duration=4", "-vf", SHAKE, "-t", "4", *ENCODE, o + SHAKY)
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=3", "-c:v", "mpeg4", "-q:v", "3", o + MUTE)
    yield {"calm": o + CALM, "shaky": o + SHAKY, "mute": o + MUTE}
    for f in (o + CALM, o + SHAKY, o + MUTE, film + "/apercu/analyse.json"):
        if os.path.exists(f):
            os.remove(f)
    shutil.rmtree(film + "/work/video", ignore_errors=True)
    if os.path.isdir(film + "/apercu") and not os.listdir(film + "/apercu"):
        os.rmdir(film + "/apercu")


def test_nothing_runs_at_import(tmp_path, env):
    """importing the video tools in an empty folder reads nothing, writes nothing and parses no argument"""
    libraries = ["atelier.video.clips", "atelier.video.backdrop"]  # without a command
    tools = [
        "atelier.video.analyze",
        "atelier.video.sound_analysis",
        "atelier.video.prepare_clips",
        "atelier.video.videos",
        "atelier.video.stabilize",
        "atelier.video.shake",
        "atelier.video.backdrop_photos",
    ]
    e = {k: v for k, v in env.items() if k not in ("PROJET", "ATELIER_PROJECT")}
    r = subprocess.run(
        [sys.executable, "-c", "import sys; sys.argv[1:] = ['--bogus']; import " + ", ".join(libraries + tools)],
        cwd=tmp_path,
        env=e,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout == "" and os.listdir(tmp_path) == []
    for m in tools:
        h = subprocess.run([sys.executable, "-m", m, "-h"], cwd=tmp_path, env=e, capture_output=True, text=True)
        assert h.returncode == 0 and h.stdout.startswith("usage: atelier "), m


def test_french_names_still_resolve(run):
    """The names from before the translation still lead to the same tools, as modules and as commands."""
    french = {"analyse": "analyze", "stabiliser": "stabilize", "tremblement": "shake", "preparer": "prepare_clips", "decor": "backdrop"}
    french.update({"decor_photos": "backdrop_photos", "son": "sound_analysis"})
    assert {name: compat.full_name(name) for name in french} == {name: f"atelier.video.{english}" for name, english in french.items()}
    assert run("analyse", "nothing.mp4").stderr == run("analyze", "nothing.mp4").stderr != ""


# ---------------------------------------------------------------- analysis


def test_analysis_of_the_videos(film, originals, run):
    """`atelier analyze`: apercu/analyse.json has, per video and per second, sound level, motion and sharpness"""
    r = run("analyze")
    assert r.returncode == 0, r.stderr
    with open(film + "/apercu/analyse.json") as f:
        R = json.load(f)
    assert {"101010", "111111", "121212"} <= set(R), "the key is the time in the phone file name"
    assert all(set(v) == {"son", "mouv", "net"} for v in R.values())
    calm, shaky, mute = R["101010"], R["111111"], R["121212"]
    assert calm["son"] == [-21] * 4 and shaky["son"] == [-21] * 4, "a tone at -18 dB peak, for each of the 4 seconds"
    assert mute["son"] == [], "a video without sound has no sound level"
    assert len(calm["mouv"]) == 3 and len(calm["net"]) == 4 and len(mute["mouv"]) == 2
    assert max(calm["mouv"]) < 0.5 < min(shaky["mouv"]), "a still image does not move, a shaking one does"
    assert min(calm["net"]) > 2, "a test pattern is sharp"
    assert "101010 \n sound  -21 -21 -21 -21 \n motion" in r.stdout
    one = run("analyze", originals["mute"])
    assert one.returncode == 0
    with open(film + "/apercu/analyse.json") as f:
        assert json.load(f) == {"121212": mute}, "with file names, only these files are measured"


def test_analysis_key_and_clashes(originals, tmp_path, capsys):
    """the key comes from the file name; two videos with the same key are pointed out"""
    assert analyze.key("/x/PXL_20261223_142803123.mp4") == "142803"
    twin = str(tmp_path / "PXL_20270101_101010999.mp4")
    shutil.copy(originals["calm"], twin)
    R = analyze.analyze([originals["calm"], twin])
    assert list(R) == ["101010"]
    assert "same key" in capsys.readouterr().err
    key, measures = analyze.measure(originals["shaky"])
    assert key == "111111" and len(measures["son"]) == 4


def test_analysis_user_errors(tmp_path, run):
    """a missing file, a file that is not a video, a film without videos"""
    assert "video not found" in clean(run("analyze", "nothing.mp4"))
    assert "unreadable video" in clean(run("analyze", "story.py"))
    (tmp_path / "originaux").mkdir()
    assert "no .mp4 video" in clean(run("--folder", str(tmp_path), "analyze"))
    assert not os.path.exists(tmp_path / "apercu")


# ---------------------------------------------------------------- stabilization and shake


def test_trajectory_of_a_shaky_video(originals):
    """one correction matrix per image, a zoom that hides the edges, both modes, French mode names still accepted"""
    R, zoom, largest = stabilize.trajectory(originals["shaky"], 0.5, 2)
    assert len(R) == 60 and all(M.shape == (2, 3) and M.dtype == np.float32 for M in R)
    assert 1.03 < zoom <= 1 + stabilize.MAX_ZOOM and largest > 15, "a hand that shakes by 20 pixels of a 640 image needs a real correction"
    still = stabilize.trajectory(originals["calm"], 0.5, 2)
    assert still[1] == pytest.approx(1.01, abs=0.005) and still[2] < 1, "a still video needs none"
    tripod = stabilize.trajectory(originals["shaky"], 0.5, 2, "tripod")
    assert len(tripod[0]) == 60 and tripod[2] > 15 and not np.array_equal(tripod[0], R), "bringing every image to one place is another correction"
    for french, english in (("fluide", "smooth"), ("trepied", "tripod")):
        a, b = stabilize.trajectory(originals["shaky"], 0.5, 1, french), stabilize.trajectory(originals["shaky"], 0.5, 1, english)
        assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]
    with pytest.raises(ValueError, match="unknown stabilization mode"):
        stabilize.trajectory(originals["shaky"], 0.5, 1, "wobbly")
    assert stabilize.duration_of(originals["shaky"]) == pytest.approx(4, abs=0.1)


def test_stabilization_removes_the_shake(originals, run, tmp_path):
    """`atelier stabilize … --output`: a 1080p clip that shakes much less than its source; `atelier shake --video` measures both"""
    out = str(tmp_path / "stable.mp4")
    r = run("stabilize", originals["shaky"], "0.5", "2", "--output", out)
    assert r.returncode == 0, r.stderr
    assert re.match(rf"{SHAKY} 0\.5 smooth zoom 1\.\d+ largest correction \d+ px \(60 images\)\nwritten: .*stable\.mp4 \(60 images\)", r.stdout), r.stdout
    assert probe(out) == {"video": (1920, 1080, 60)}
    before, after = shake.shake(shake.read(originals["shaky"], 0.5, 2)), shake.shake(shake.read(out))
    assert before > 15 and after < before / 4, (before, after)
    m = run("shake", "--video", originals["shaky"], out, originals["calm"])
    assert m.returncode == 0, m.stderr
    px = [float(line.split(" px")[0]) for line in m.stdout.strip().splitlines()]
    assert len(px) == 3 and px[1] == pytest.approx(after, abs=0.06) and px[2] < 0.5 < px[1] < px[0]
    info = run("stabilize", originals["shaky"], "--mode", "trepied")
    assert info.returncode == 0 and "tripod zoom" in info.stdout and "(120 images)" in info.stdout, "without times: the whole video; nothing written"


def test_shake_measure():
    """the measure itself: zero for a still image, small for a steady pan, large for a trembling image"""
    rng = np.random.default_rng(3)
    texture = cv2.GaussianBlur(rng.integers(0, 255, (270, 480)).astype(np.uint8), (0, 0), 3)
    still = np.stack([texture] * 40)
    pan = np.stack([np.roll(texture, i, axis=1) for i in range(90)])
    offsets = rng.integers(-4, 5, (90, 2))
    trembling = np.stack([np.roll(texture, tuple(o), axis=(0, 1)) for o in offsets])
    assert shake.shake(still) == pytest.approx(0, abs=0.05)
    assert 0 < shake.shake(pan) < 3 < 8 < shake.shake(trembling), "a pan only counts at both ends; a tremble of 4 pixels here is 16 of a 1920 image"
    with pytest.raises(ValueError):
        shake.shake(still[:1])


def test_reading_stops_ffmpeg_when_abandoned(originals, monkeypatch):
    """a reader that is dropped before the end does not leave an ffmpeg process behind"""
    started = []
    real = subprocess.Popen

    def recording(*a, **k):
        started.append(real(*a, **k))
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", recording)  # ffmpeg is started by atelier.media.ffmpeg
    reader = stabilize.read(originals["shaky"], 0, 3, 64, 36)
    assert next(reader).shape == (36, 64, 3)
    reader.close()
    assert len(started) == 1 and started[0].poll() is not None
    assert len(list(stabilize.read(originals["shaky"], 3.5, 2, 64, 36))) == 15, "reading stops at the end of the video"


def test_stabilization_user_errors(originals, run, tmp_path):
    """missing video, file that is not a video, clip after the end, unknown clip for the shake"""
    assert "video not found" in clean(run("stabilize", "nothing.mp4"))
    assert "unreadable video" in clean(run("stabilize", "story.py"))
    assert "after the end" in clean(run("stabilize", originals["shaky"], "9"))
    assert "no image read" in clean(run("shake", "--video", "story.py"))
    assert "video not found" in clean(run("shake", "--video", "nothing.mp4"))
    assert "atelier videos" in clean(run("--folder", str(tmp_path), "shake")), "without a catalogue, say which tool writes it"


# ---------------------------------------------------------------- the clips of a film (atelier videos)

CLIP_LIST = [
    {"name": "shaky", "source": "originaux/" + SHAKY, "start": 0.5, "duration": 2.0},
    {"name": "mute", "source": "originaux/" + MUTE, "start": 0, "duration": 1.5, "mode": "tripod"},
    {"name": "gone", "source": "originaux/TEST_absent.mp4", "start": 0, "duration": 2, "sound": False},
]


@pytest.fixture(scope="module")
def made_clips(film, originals, run):
    """clips.json in the film, and two of its three clips made by `atelier videos` -> what the tool printed"""
    with open(film + "/clips.json", "w") as f:
        json.dump(CLIP_LIST, f)
    r = run("videos", "shaky", "mute")
    assert r.returncode == 0, r.stderr
    yield r.stdout
    os.remove(film + "/clips.json")
    shutil.rmtree(film + "/work/clips", ignore_errors=True)
    for f in glob.glob(film + "/work/clips_planche_*.jpg"):
        os.remove(f)


def test_clips_are_made(film, made_clips, run):
    """each clip: a 1080p video without sound, its sound apart, before / after images; and the catalogue of the whole list"""
    C = film + "/work/clips/"
    assert made_clips.strip().splitlines() == ["1 / 2 shaky", "2 / 2 mute (no sound: the source has none)"]
    assert probe(C + "shaky.mp4") == {"video": (1920, 1080, 60)} and probe(C + "mute.mp4") == {"video": (1920, 1080, 45)}
    with wave.open(C + "shaky.wav") as w:
        assert (w.getframerate(), w.getnchannels()) == (48000, 2) and w.getnframes() / 48000 == pytest.approx(2, abs=0.05)
    assert not os.path.exists(C + "mute.wav") and not os.path.exists(C + "gone.mp4")
    for image in ("shaky_avant.jpg", "shaky_apres.jpg", "mute_avant.jpg", "mute_apres.jpg"):
        assert cv2.imread(C + image).shape == (270, 480, 3), image
    with open(C + "catalogue.json") as f:
        catalogue = json.load(f)
    assert catalogue == [
        {"nom": "shaky", "source": "originaux/" + SHAKY, "debut": 0.5, "duree": 2.0, "son": True},
        {"nom": "mute", "source": "originaux/" + MUTE, "debut": 0, "duree": 1.5, "son": True},
        {"nom": "gone", "source": "originaux/TEST_absent.mp4", "debut": 0, "duree": 2, "son": False},
    ], "the catalogue keeps its keys: montages and `atelier shake` read it"
    made = os.path.getmtime(C + "shaky.mp4")
    again = run("videos", "shaky")
    assert again.returncode == 0 and again.stdout.strip() == "1 / 1 shaky" and os.path.getmtime(C + "shaky.mp4") == made, "a clip that exists is not redone"


def test_shake_of_the_clips(film, made_clips, run):
    """`atelier shake`: before and after for each clip made; a clip listed in brut.json is then made without stabilization"""
    C = film + "/work/clips/"
    r = run("shake")
    assert r.returncode == 0, r.stderr
    assert re.match(r"mean shake before \d+\.\d px -> after \d+\.\d px\nshakiest after: \[", r.stdout), r.stdout
    with open(C + "tremblement.json") as f:
        T = json.load(f)
    assert set(T) == {"shaky", "mute"} and T["shaky"][0] > 15 and T["shaky"][1] < T["shaky"][0] / 4
    assert run("shake", "shaky").returncode == 0
    with open(C + "tremblement.json") as f:
        assert json.load(f) == {"shaky": T["shaky"]}, "with names, only these clips"
    assert "not in the catalogue" in clean(run("shake", "unknown"))
    with open(C + "brut.json", "w") as f:
        json.dump(["shaky"], f)
    os.remove(C + "shaky.mp4")
    assert videos.is_raw("shaky") and not videos.is_raw("mute")
    assert run("videos", "shaky").returncode == 0
    assert shake.shake(shake.read(C + "shaky.mp4")) > T["shaky"][0] / 2, "raw: as shaky as its source"


def test_contact_sheet_of_the_clips(film, made_clips, run):
    """`--contact-sheet` (and the old `--planche`): before and after side by side, three clips per row"""
    sheet = film + "/work/clips_planche_0.jpg"
    for option in ("--contact-sheet", "--planche"):
        if os.path.exists(sheet):
            os.remove(sheet)
        r = run("videos", option)
        assert r.returncode == 0 and r.stdout.startswith("written: ") and sheet in r.stdout, r.stderr
        assert cv2.imread(sheet).shape == (270, 3 * 960, 3)


def test_clip_list_user_errors(film, made_clips, run, tmp_path):
    """unknown clip, missing source, no list, a list that is wrong"""
    assert "clip not in the list: unknown" in clean(run("videos", "unknown"))
    r = run("videos", "gone")
    assert r.returncode == 1 and "1 / 1 gone (empty): source not found" in r.stdout
    other = str(tmp_path)
    error = clean(run("--folder", other, "videos"))
    assert "no list of clips" in error and '"name": "geyser"' in error, "the message shows what to write"
    assert "no list of clips" in clean(run("--folder", other, "videos", "--contact-sheet"))
    for wrong, message in (
        ("{not json", "is not valid JSON"),
        ('[{"name": "a", "source": "x.mp4"}]', "a clip lacks start, duration"),
        ('[{"name": "a", "source": "x.mp4", "start": 0, "duration": 1, "mode": "wobbly"}]', "unknown mode"),
        ('[{"name": "a", "source": "x.mp4", "start": 0, "duration": 1}, {"name": "a", "source": "y.mp4", "start": 0, "duration": 1}]', "listed twice"),
    ):
        with open(other + "/clips.json", "w") as f:
            f.write(wrong)
        assert message in clean(run("--folder", other, "videos")), wrong


def test_grading_lut(film):
    """the color grading of a clip: one rising curve per color, learned on one image"""
    a = cv2.imread(film + "/originaux/DEMO_0002.jpg")
    lut = videos.grading_lut(cv2.resize(a, (480, 320)))
    assert lut.shape == (256, 1, 3) and lut.dtype == np.uint8
    assert (np.diff(lut[:, 0].astype(int), axis=0) >= 0).all(), "a darker value never becomes lighter than a lighter one"
    assert np.abs(lut[:, 0].astype(int) - np.arange(256)[:, None]).max() < 80, "at half strength it stays near the original"


# ---------------------------------------------------------------- the clips of a montage (clips.py, atelier prepare_clips)

CLIP_MONTAGE = '''"""test montage for `atelier prepare_clips`: three shots, two different clips of the same video"""
from atelier.core.montage import Chapter, P
from atelier.core.engine import Clip
from atelier.video.clips import Passage


def film():
    return [Chapter("Clips", "DEMO", 0, [P(Clip(Passage("111111", 0.5, 1.0)), 4), P(Clip(Passage("111111", 0.5, 1.0, mode="tripod")), 4), P(Clip(Passage("111111", 0.5, 1.0)), 4)])]
'''


def test_passage(film, originals):
    """a clip finds its video by name, and its folders depend on its settings only (their names must not change: films are on disk)"""
    assert clips.Passage(111111, 0.5, 3.004).duree == 3.0, "lengths are rounded to the hundredth"
    p = clips.Passage(111111, 0.5, 3)
    assert (p.n, p.mode) == ("111111", "fluide")
    assert p.src() == originals["shaky"]
    assert clips.Passage(SHAKY, 0, 1).src() == originals["shaky"] and clips.Passage("101010123", 0, 1).src() == originals["calm"]
    with pytest.raises(SystemExit, match="no video"):
        clips.Passage("DEMO_0001", 0, 1).src()  # a photo is not a video
    assert p.base() == film + "/work/video/111111_b1fbfc7c" and p.folder() == p.base() + "/71291db6" == p.dossier()
    tripod = clips.Passage("111111", 1.0, 2, mode="trepied", lissage=1.0)
    assert tripod.base() == film + "/work/video/111111_0a932b7f"
    assert clips.Passage("111111", 1.0, 2, mode="tripod", lissage=1.0).base() == tripod.base(), "English and French mode names give the same folder"
    assert clips.Passage("111111", 0.5, 3, decor="alps").base() == p.base() and clips.Passage("111111", 0.5, 3, decor="alps").folder() != p.folder()
    assert clips.preparer_tous is clips.prepare_all, "the engine calls the French name"


def test_clips_of_a_montage_are_prepared(film, originals, run):
    """`atelier prepare_clips`: the images of each clip of the montage, 1920x1080, 30 per second; nothing redone the second time"""
    with open(film + "/clips_test_montage.py", "w") as f:
        f.write(CLIP_MONTAGE)
    try:
        r = run("--montage", "clips_test_montage", "prepare_clips")
        assert r.returncode == 0, r.stderr
        assert re.search(r"^3 clips prepared in \d+ s$", r.stdout, re.M), r.stdout
        for p in (clips.Passage("111111", 0.5, 1.0), clips.Passage("111111", 0.5, 1.0, mode="tripod")):
            images = sorted(os.listdir(p.folder()))
            assert images == [f"{i:05d}.jpg" for i in range(1, 31)] + ["ok"]
            assert sorted(os.listdir(p.base() + "/s")) == images[:-1] and os.path.exists(p.base() + "/a_ok")
            assert cv2.imread(p.folder() + "/00015.jpg").shape == (1080, 1920, 3)
        first = clips.Passage("111111", 0.5, 1.0).folder() + "/00001.jpg"
        made = os.path.getmtime(first)
        assert run("--montage", "clips_test_montage", "prepare_clips").returncode == 0 and os.path.getmtime(first) == made
    finally:
        os.remove(film + "/clips_test_montage.py")
    quiet = run("prepare_clips")
    assert quiet.returncode == 0 and "0 clips prepared" in quiet.stdout, "the demo montage has no clip"


@pytest.fixture(scope="module")
def layout(film, tmp_path_factory):
    """a hand-held video of the test layout in originaux/, and a green backdrop in visuels/; removed afterwards"""
    d = tmp_path_factory.mktemp("layout")
    a, _ = layout_scene(1200, 900)
    cv2.imwrite(str(d / "layout.png"), a)
    video, backdrop = f"{film}/originaux/{LAYOUT}", film + "/visuels/test_backdrop.png"
    os.makedirs(film + "/visuels", exist_ok=True)
    ffmpeg(
        "-loop",
        "1",
        "-framerate",
        "30",
        "-i",
        str(d / "layout.png"),
        "-vf",
        "crop=960:540:120+9*sin(n*1.9)+5*sin(n*0.7):170+7*sin(n*2.3),scale=640:360",
        "-t",
        "2",
        "-c:v",
        "mpeg4",
        "-q:v",
        "2",
        video,
    )
    cv2.imwrite(backdrop, green_backdrop())
    yield "TEST_layout"
    for f in (video, backdrop):
        os.remove(f)
    for f in glob.glob(film + "/work/video/TEST_layout_*"):
        shutil.rmtree(f)
    for f in ("liste_video.txt", "birefnet.log"):
        if os.path.exists(f"{film}/work/{f}"):
            os.remove(f"{film}/work/{f}")


def test_clip_with_a_backdrop(film, layout, monkeypatch):
    """the three steps of a clip with a backdrop: stabilized images, cutout (here by hand), wall replaced by the backdrop"""
    p = clips.Passage(layout, 0.2, 0.5, decor="test_backdrop", nuit=0.3)
    assert p.src() == f"{film}/originaux/{LAYOUT}", "a video is also found by its plain name"
    clips.stabilize_clip(p)
    stabilized = sorted(glob.glob(p.base() + "/s/*.jpg"))
    assert len(stabilized) == 15

    calls = []

    def cutout(command, **k):  # stands for BiRefNet: fails the first time, then writes the masks asked for
        calls.append(command)
        if len(calls) == 1:
            return subprocess.CompletedProcess(command, 3)
        for line in open(command[-1]).read().split("\n"):
            image, mask = line.split("\t")
            g = cv2.imread(image)
            os.makedirs(os.path.dirname(mask), exist_ok=True)
            cv2.imwrite(mask, ((g[..., 2] > 110) & (g[..., 1] < 80)).astype(np.uint8) * 255)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(clips.subprocess, "run", cutout)
    with pytest.raises(SystemExit, match="cutout of the clips failed.*birefnet.log"):
        clips.cut_out([p])
    assert clips.cut_out([p, clips.Passage(layout, 0.2, 0.5)]) == 15, "only clips with a backdrop are cut out"
    assert calls[1][: len(paths.QUEUE)] == paths.QUEUE and calls[1][-3:-1] == ["-m", "atelier.sorting.birefnet"], (
        "through the queue, as a module of the package"
    )
    assert clips.cut_out([p]) == 0 and len(calls) == 2, "masks that exist are not asked again"
    monkeypatch.undo()

    clips.compose_clip(p)
    final = sorted(glob.glob(p.folder() + "/*.jpg"))
    assert len(final) == 15 and os.path.exists(p.folder() + "/ok")
    before, after = cv2.imread(stabilized[7]).astype(int), cv2.imread(final[7]).astype(int)
    wall, table = (slice(0, 200), slice(100, 1800)), (slice(900, 1060), slice(100, 1800))
    assert before[wall].std(axis=(0, 1)).max() < 12 and abs(before[wall][..., 1].mean() - before[wall][..., 2].mean()) < 6, "the wall was plain and gray"
    assert after[wall][..., 1].mean() - after[wall][..., 2].mean() > 80, "it is now the green backdrop"
    assert np.abs(after[table] - before[table] * (after[table].mean() / before[table].mean())).mean() < 12, "the table is still there, only darker (night)"
    assert after[table].mean() < before[table].mean() * 0.9

    with pytest.raises(SystemExit, match="backdrop missing"):
        clips.compose_clip(clips.Passage(layout, 0.2, 0.5, decor="no_such_backdrop"))
    with pytest.raises(SystemExit, match="no image read"):
        clips.stabilize_clip(clips.Passage(layout, 60, 1))


# ---------------------------------------------------------------- backdrops (the film of model trains)


def test_backdrop_functions():
    """backdrop.py still does its job on a layout in front of a light wall: wall found, mask refined, backdrop set, layers split"""
    a, m = layout_scene()
    h, w = a.shape[:2]
    K, L = backdrop.wall_mask(a, m)
    assert K.shape == (h, w) and 0 <= K.min() and K.max() <= 1 and L.shape == (w,)
    assert np.abs(L - 0.58 * h).max() < 0.03 * h, "the bottom of the wall is where the table starts"
    assert K[: int(0.3 * h)].mean() > 0.99 and K[int(0.7 * h) :].max() < 0.01, "backdrop above, layout below"
    assert K[int(0.5 * h), int(0.5 * w)] < 0.05, "and not on the train"

    mask = m.astype(np.float32) / 255
    fine = backdrop.refine_mask(a, mask, L, 2)
    assert fine.shape == mask.shape and (fine <= mask + 1e-6).all(), "refining only removes"
    pantograph = (slice(int(0.31 * h), int(0.40 * h)), slice(int(0.5 * w) + 5, int(0.5 * w) + 9))  # wall seen inside the mask
    body = (slice(int(0.47 * h), int(0.56 * h)), slice(int(0.35 * w), int(0.65 * w)))
    assert mask[pantograph].min() == 1 and fine[pantograph].max() < 0.3, "the wall shows through next to the pantograph"
    assert fine[int(0.31 * h) : int(0.40 * h), int(0.5 * w)].min() > 0.9, "and the pantograph itself stays"
    assert fine[body].min() > 0.95, "the body of the train stays solid"
    assert backdrop.refine_mask(a, np.zeros_like(mask), L).max() == 0

    col = np.linspace(100, 110, 300).astype(np.float32)
    noisy = col.copy()
    noisy[::17] += 40
    assert np.abs(backdrop.fit_line(noisy, np.ones(300, bool)) - col).max() < 1.5, "outliers do not bend the line"
    assert backdrop.fit_line(col, np.arange(300) < 10) is None, "too few reliable points: no line"

    green = green_backdrop()
    day, night = backdrop.composite(a, green, m), backdrop.composite(a, green, m, night=0.8)
    assert day.shape == a.shape and day.dtype == np.uint8
    top, table = (slice(0, int(0.3 * h)), slice(None)), (slice(int(0.75 * h), h), slice(None))
    assert day[top][..., 1].mean() - day[top][..., 2].mean() > 80, "the wall became the green backdrop"
    assert np.abs(day[table].astype(int) - a[table]).mean() < 3, "the table is untouched by day"
    assert night[table].mean() < 0.6 * day[table].mean(), "and darker by night"

    fg, share, bg = backdrop.layers(a, green, m, night=0.5, shadow=0.4)
    assert fg.shape == a.shape and share.shape == (h, w) and share.dtype == np.uint8
    assert bg.shape[:2] == (int(h * 1.14), int(w * 1.14)), "the backdrop is framed wider, to move behind"
    assert share[: int(0.25 * h)].min() == 255 and share[int(0.7 * h) :].max() == 0


def test_backdrop_photos(film, run):
    """backdrop_photos still writes the layers of a photo of the train film, and says which photo is missing"""
    a, m = layout_scene()
    made = [film + "/originaux/PXL_20261223_135222000.jpg", film + "/work/masques/PXL_20261223_135222000.png", film + "/visuels/depot.png"]
    os.makedirs(film + "/visuels", exist_ok=True)
    os.makedirs(film + "/work/decor", exist_ok=True)
    try:
        with pytest.raises(SystemExit, match="photo not found"):
            backdrop_photos.files_of(backdrop_photos.PHOTOS[0])
        cv2.imwrite(made[0], a)
        with pytest.raises(SystemExit, match="mask of the train not found"):
            backdrop_photos.files_of(backdrop_photos.PHOTOS[0])
        cv2.imwrite(made[1], m)
        cv2.imwrite(made[2], green_backdrop())
        assert backdrop_photos.files_of(backdrop_photos.PHOTOS[0]) == tuple(made)
        small = backdrop_photos.composite_photo(backdrop_photos.PHOTOS[0])
        assert small.shape == (480, 640, 3) and small[:100, :, 1].mean() - small[:100, :, 2].mean() > 50, "the backdrop is behind the train"
        assert sorted(f for f in os.listdir(film + "/work/decor") if f.startswith("135222_")) == [  # other tests keep their own layers there
            "135222_brut.jpg",
            "135222_depot_bg.jpg",
            "135222_depot_fg.jpg",
            "135222_depot_k.png",
            "135222_m.png",
        ]
        assert cv2.imread(film + "/work/decor/135222_depot_fg.jpg").shape == a.shape
        error = clean(run("backdrop_photos"))
        assert "photo not found" in error and "135253" in error, "the tool checks every photo of its list before working"
    finally:
        for f in made + glob.glob(film + "/work/decor/135222_*"):
            if os.path.exists(f):
                os.remove(f)


# ---------------------------------------------------------------- sound of the videos (atelier sound_analysis)


def test_sound_measures():
    """per second: where the energy is; the pulse of a regular beat; classes grouped over time"""
    sr = 16000
    t = np.arange(2 * sr) / sr
    for hz, band in ((100, "grave"), (1000, "voix"), (6000, "aigu")):
        seconds = video_sound.per_second(0.5 * np.sin(2 * np.pi * hz * t).astype(np.float32), sr)
        assert len(seconds) == 2 and set(seconds[0]) == {"db", "voix", "grave", "aigu", "crete"}
        assert seconds[0][band] > 0.99 and seconds[0]["db"] == pytest.approx(-9.0, abs=0.1) and seconds[0]["crete"] == pytest.approx(-6.0, abs=0.1), hz
    beat = np.zeros(10 * sr, np.float32)
    for start in range(0, 10 * sr, sr // 2):  # a click every half second: 120 per minute
        beat[start : start + 400] = 0.8
    assert video_sound.pulse(beat, sr) == 120
    assert video_sound.pulse(np.zeros(10 * sr, np.float32), sr) is None and video_sound.pulse(beat[:sr], sr) is None
    C = [(0.0, [("speech", 0.9), ("music", 0.2)]), (1.0, [("speech", 0.5)]), (2.0, [("water", 0.7)]), (3.0, [])]
    assert video_sound.segments(C) == [[0.0, 3.0, "speech", 0.9], [2.0, 4.0, "water", 0.7]]


def test_sound_of_the_videos(film, run, tmp_path):
    """`atelier sound_analysis`: work/son/analyse.json describes each WAV of work/son/, with what classes.tsv says is heard"""
    folder = film + "/work/son"
    try:
        error = clean(run("sound_analysis"))
        assert "no sound in" in error and "ffmpeg -i originaux/X.mp4" in error, "the message gives the command that prepares the sounds"
        os.makedirs(folder)
        ffmpeg("-i", film + "/musique/DEMO.wav", "-t", "12", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", folder + "/beat.wav")
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=1000:duration=4", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", folder + "/tone.wav")
        r = run("sound_analysis")
        assert r.returncode == 0, r.stderr
        with open(folder + "/analyse.json") as f:
            R = json.load(f)
        assert list(R) == ["beat", "tone"] and all(set(v) == {"duree", "moyen", "fort", "pulsation", "classes", "tranches", "sec"} for v in R.values())
        assert R["beat"]["duree"] == 12 and len(R["beat"]["sec"]) == 12 and len(R["beat"]["fort"]) == 5
        assert R["beat"]["pulsation"] in (60, 120), "the 120 bpm kick, or one beat out of two"
        assert R["tone"]["moyen"] == pytest.approx(-21, abs=0.5) and R["tone"]["sec"][0]["voix"] > 0.99 and R["tone"]["pulsation"] is None
        assert R["tone"]["classes"] == [] and R["tone"]["tranches"] == [], "without classes.tsv, nothing is said about what is heard"
        assert "\nbeat (12 s) mean level" in r.stdout and "level per 4 s: " in r.stdout

        with open(folder + "/classes.tsv", "w") as f:
            f.write(
                "beat.wav\t0.0\tmusic:0.81,drum:0.40\nbeat.wav\t1.0\tmusic:0.90\nbeat.wav\t2.0\tdrum:0.55,music:0.30\nbeat.wav\t3.0\t\ntone.wav\t0.0\tsine_wave:0.95\n"
            )
        r = run("sound_analysis")
        assert r.returncode == 0, r.stderr
        with open(folder + "/analyse.json") as f:
            R = json.load(f)
        assert R["beat"]["classes"] == [["music", 2.0], ["drum", 1.0]] and R["beat"]["tranches"] == [[0.0, 3.0, "music", 0.9], [2.0, 4.0, "drum", 0.55]]
        assert R["tone"]["classes"] == [["sine_wave", 0.9]] or R["tone"]["classes"] == [["sine_wave", 1.0]]
        assert "heard: music 2.0, drum 1.0" in r.stdout and "over time: 0-3s music | 2-4s drum" in r.stdout

        with open(folder + "/classes.tsv", "a") as f:
            f.write("a line that is not a class line\n")
        assert "classes.tsv, line 6" in clean(run("sound_analysis"))
        os.remove(folder + "/classes.tsv")
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=1000:duration=1", "-ac", "2", "-ar", "16000", "-c:a", "pcm_s16le", folder + "/stereo.wav")
        assert "16-bit mono WAV" in clean(run("sound_analysis"))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
