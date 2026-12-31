"""Video excerpts cut into folders of JPEG frames and replayed: one way of cutting, the conventions of each view kept."""

import os
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.media import ffmpeg
from atelier.views import clip_view

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is not installed")
W, H = 160, 90


def make_clip(path, rate="30", seconds=1.0, sound=False):
    """a small test-pattern video (Motion JPEG), optionally with a 440 Hz tone"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tone = ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"] if sound else []
    audio = ["-c:a", "pcm_s16le"] if sound else []
    video = ["-f", "lavfi", "-i", f"testsrc=size={W}x{H}:rate={rate}:duration={seconds}"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *video, *tone, "-c:v", "mjpeg", "-q:v", "3", *audio, path], check=True)
    return path


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_clip(str(tmp_path_factory.mktemp("clips") / "clip.mov"))


def jpgs(folder):
    return sorted(f for f in os.listdir(folder) if f.endswith(".jpg"))


# ---------------------------------------------------------------- cutting
def test_extract_cuts_once_and_marks_the_folder(clip, tmp_path):
    d = str(tmp_path / "a" / "frames")
    assert not clip_view.ready(d)
    assert clip_view.extract(clip, d, "fps=10", 0.2, 0.5) == d
    assert jpgs(d) == [f"{i:05d}.jpg" for i in range(1, 6)] and clip_view.ready(d) and open(d + "/ok").read() == ""
    os.remove(d + "/00003.jpg")
    clip_view.extract(clip, d, "fps=10", 0.2, 0.5)
    assert not os.path.exists(d + "/00003.jpg"), "a folder that has its marker is not cut again"


def test_extract_keeps_the_conventions_of_each_view(clip, tmp_path):
    d = str(tmp_path / "b")
    os.makedirs(d)
    open(d + "/stale.jpg", "w").close()
    clip_view.extract(clip, d, "fps=10", 0, 0.3, "%04d.jpg", "done_42", options=("-start_number", "0"), fresh=True)
    assert jpgs(d) == ["0000.jpg", "0001.jpg", "0002.jpg"] and clip_view.ready(d, "done_42") and not clip_view.ready(d), "numbered from 0, emptied first"
    e = clip_view.extract(clip, str(tmp_path / "c"), None, stamp="1")
    assert len(jpgs(e)) == 30 and open(e + "/ok").read() == "1", "no filter, no cut: every frame"
    with pytest.raises(SystemExit, match="ffmpeg failed"):
        clip_view.extract(str(tmp_path / "missing.mov"), str(tmp_path / "d"))
    assert not clip_view.ready(str(tmp_path / "d")), "a failed cut leaves no marker"


def test_extract_through_converts_each_frame(clip, tmp_path):
    seen = []

    def convert(a):
        seen.append((a.shape, a.dtype))
        return np.full((H, W, 3), len(seen), np.uint8)

    d = clip_view.extract_through(clip, str(tmp_path / "t"), convert, W, H, f"fps=10,scale={W}:{H}", 0, 0.3, marker="done")
    assert seen == [((H, W, 3), np.uint16)] * 3 and jpgs(d) == ["0000.jpg", "0001.jpg", "0002.jpg"] and clip_view.ready(d, "done")
    assert abs(int(cv2.imread(d + "/0002.jpg").mean()) - 3) <= 1
    clip_view.extract_through(clip, d, convert, W, H, "fps=10", marker="done")
    assert len(seen) == 3, "already cut"


def test_exclusive_makes_the_parent_folder_and_the_lock(tmp_path):
    d = str(tmp_path / "work" / "video" / "x")
    with clip_view.exclusive(d):
        assert os.path.exists(d + ".lock") and not os.path.exists(d)


def test_filter_chains():
    assert clip_view.stabilised_chain(30) == "fps=30,deshake=rx=32:ry=32,crop=iw*0.94:ih*0.94,scale=1920:-2"
    assert clip_view.stabilised_chain(25, 1280, True).startswith("yadif,fps=25,") and clip_view.stabilised_chain(25, 1280, True).endswith("scale=1280:-2")
    assert clip_view.crop_chain((0.1, 0.2, 0.5, 0.6)) == "crop=iw*0.5:ih*0.6:iw*0.1:ih*0.2"
    assert clip_view.fill_chain(640, 360, 30) == "setpts=PTS/1.0,fps=30,scale=640:360:force_original_aspect_ratio=increase:flags=lanczos,crop=640:360"
    chain = clip_view.fill_chain(640, 360, 24, (0, 0, 1, 0.5), "transpose=1", 2.0)
    assert chain.startswith("transpose=1,crop=iw*1:ih*0.5:iw*0:ih*0,setpts=PTS/2.0,fps=24,")
    assert clip_view.crc("abc") == 891568578


def test_probe_gives_the_frame_rate_the_views_decide_on(tmp_path):
    """thread's excerpt used to `eval` the text of ffprobe: same number, without eval"""
    for rate in ("25", "30", "30000/1001"):
        f = make_clip(str(tmp_path / f"r{rate.replace('/', '_')}.mov"), rate, 0.4)
        text = (
            subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", f],
                capture_output=True,
                text=True,
            )
            .stdout.split()[0]
            .strip(",")
        )
        n, d = text.split("/")
        assert ffmpeg.probe(f).fps == int(n) / int(d)
        assert (ffmpeg.probe(f).fps > 26) == (rate != "25")


# ---------------------------------------------------------------- replaying
def test_nearest_frame_holds_on_the_last_one(tmp_path):
    for i in (1, 2, 3):
        open(f"{tmp_path}/{i:05d}.jpg", "w").close()
    assert clip_view.nearest_frame(str(tmp_path), 2).endswith("00002.jpg") and clip_view.nearest_frame(str(tmp_path), 9).endswith("00003.jpg")
    assert clip_view.nearest_frame(str(tmp_path / "none"), 5).endswith("00001.jpg"), "nothing there: the first name, which the caller fails to read"
    open(f"{tmp_path}/0000.jpg", "w").close()
    assert clip_view.nearest_frame(str(tmp_path), 4, "{:04d}.jpg", 0).endswith("0000.jpg")
    assert clip_view.frame_count(str(tmp_path)) == 4 and clip_view.cached_frame_count(str(tmp_path)) == 4


def test_fill_and_free_window():
    a = np.zeros((90, 160, 3), np.uint8)
    a[:, 80:] = 255
    o = clip_view.fill(a, 320, 320)
    assert o.shape == (320, 320, 3) and o[:, :150].max() == 0 and o[:, 170:].min() == 255, "it fills the frame around the centre"
    assert clip_view.fill(a, 160, 90, 2.0)[45, 70].tolist() == [0, 0, 0]
    assert clip_view.free_window(a, 16 / 9, (0.5, 0.5), 1.0) == (0.0, 0.0, 1.0, 1.0)
    x, y, w, h = clip_view.free_window(a, 1.0, (0.9, 0.5), 2.0)
    assert w == pytest.approx(0.28125) and h == pytest.approx(0.5) and x == pytest.approx(1 - w) and y == pytest.approx(0.25), "kept inside the image"


def test_hlg_conversions(tmp_path):
    grey = np.full((2, 2, 3), 32768, np.uint16)
    o = clip_view.hlg_to_bt709(grey)
    assert o.shape == (2, 2, 3) and o.dtype == np.uint8 and len(set(o.ravel().tolist())) == 1, "a grey stays grey"
    assert clip_view.hlg_to_bt709(np.zeros((1, 1, 3), np.uint16)).max() == 0
    assert clip_view.hlg_to_bt709(np.full((1, 1, 3), 65535, np.uint16)).min() > o.max()
    ramp = np.zeros((1, 3, 3), np.uint16)
    ramp[0, 0, 0] = 60000  # red, in RGB
    assert clip_view.hlg_to_bt709(ramp)[0, 0].argmax() == 2, "written in BGR"
    cube = clip_view.hlg_cube(str(tmp_path / "x.cube"))
    lines = open(cube).read().split("\n")
    assert lines[0] == "LUT_3D_SIZE 33" and len(lines) == 1 + 33**3 and lines[1] == "0.00000 0.00000 0.00000"
    os.utime(cube, (1, 1))
    assert os.path.getmtime(clip_view.hlg_cube(cube)) == 1, "written once"


# ---------------------------------------------------------------- views
@pytest.fixture
def original(film):
    """a video in originals/, named in the index (in memory) as CLIP; removed afterwards"""
    f = make_clip(f"{film}/originals/ZZTEST_clip.MOV", seconds=1.0, sound=True)
    photos.FILES["CLIP"] = "ZZTEST_clip.MOV"
    yield "ZZTEST_clip.MOV"
    os.remove(f)
    del photos.FILES["CLIP"]
    for d in ("work/video", "work/film"):
        for x in os.listdir(f"{film}/{d}") if os.path.isdir(f"{film}/{d}") else ():
            if "CLIP" in x or "ZZTEST" in x or x.startswith("unit_"):
                shutil.rmtree(f"{film}/{d}/{x}", ignore_errors=True)


def test_stabilised_clip(film, original):
    class Clip(clip_view.StabilisedClip):
        def __init__(s, n, start, duration, speed=1.0):
            s.n, s.start, s.duration, s.speed = n, start, duration, speed

    v = Clip("CLIP", 0.2, 0.3)
    assert v.folder() == f"{film}/work/video/CLIP_0.2_0.3" and v.source() == original
    v.prep()
    n = len(jpgs(v.folder()))
    assert clip_view.ready(v.folder()) and 18 <= n <= 22, "0.3 s and the margin of 0.4 s, at the rate of the film"
    assert v.raw(0.0).shape[1] == 1920 and np.array_equal(v.raw(99.0), cv2.imread(f"{v.folder()}/{n:05d}.jpg")), "it holds on its last frame"
    from atelier.core import engine

    assert isinstance(v, engine.Video), "the montage prepares it before rendering"


def test_prepared_clip(film):
    make_clip(f"{film}/work/clips/unit_clip.mp4.mov", seconds=0.5)
    os.replace(f"{film}/work/clips/unit_clip.mp4.mov", f"{film}/work/clips/unit_clip.mp4")
    v = clip_view.PreparedClip("unit_clip", start=0.1)
    v.prep()
    assert v.folder() == f"{film}/work/clips/img/unit_clip" and len(jpgs(v.folder())) == 15
    o = v.image(0.0, 2.0, 320, 180)
    assert o.shape == (180, 320, 3)
    assert np.array_equal(v.image(0.0, 2.0, 320, 180, under=lambda a, m: 255 - a), 255 - o)
    shutil.rmtree(f"{film}/work/clips")


def test_cropped_clip_paces_and_labels(film, original):
    class Clip(clip_view.CroppedClip):
        def label(s, o, u, d):
            o[:] = 7
            return o

    v = Clip(original, 0.2, 0.4, frame=(0, 0, 0.5, 1), width=80, before=0.1)
    assert v.folder().endswith("work/film/ZZTEST_clip_0.20_0.40_0.000_0.000_0.500_1.000_80_m") and v.motif() == v.folder() + "/%05d.jpg"
    v.prep()
    assert v.number_of_frames() == 15 and v.raw_frame(0.0).shape == (90, 80, 3), "0.4 s and 0.1 s before, 30 frames a second, the left half"
    assert np.array_equal(v.raw_frame(9.0), cv2.imread(v.motif() % 15))
    assert v.image(1.0, 2.0, 160, 90).shape == (90, 160, 3) and v.image(1.0, 2.0, 160, 90).max() > 7, "no place name: no label"
    v.place = ("here", "there")
    assert (v.image(1.0, 2.0, 160, 90) == 7).all()


def test_filled_clip_cuts_at_the_size_asked(film, original):
    d = clip_view.extract_filled_once("unit_fill", original, 0.1, 0.3, 64, 64, 10)
    assert d == f"{film}/work/video/unit_fill_64x64" and jpgs(d)[0] == "0000.jpg" and cv2.imread(d + "/0000.jpg").shape == (64, 64, 3)
    marker = [f for f in os.listdir(d) if f.startswith("done_")]
    assert len(marker) == 1 and os.path.exists(d + ".lock")
    stamp = os.path.getmtime(d + "/0000.jpg")
    assert clip_view.extract_filled_once("unit_fill", original, 0.1, 0.3, 64, 64, 10) == d and os.path.getmtime(d + "/0000.jpg") == stamp
    clip_view.extract_filled_once("unit_fill", original, 0.1, 0.3, 64, 64, 10, speed=2.0)
    assert [f for f in os.listdir(d) if f.startswith("done_")] != marker, "other settings: cut again, under another marker"
    os.remove(d + ".lock")

    class Clip(clip_view.FilledClip):
        def fps(s):
            return 10

    v = Clip("unit_fill2", original, 0.1, 0.3, shift=0.1)
    assert v.form == "video unit_fill2" and v.image(0.25, 2.0, 64, 64).shape == (64, 64, 3)
    assert np.array_equal(v.image(0.25, 2.0, 64, 64), v.bare(0.1, 64, 64)) and np.array_equal(v.bare(9.0, 64, 64), v.bare(5.0, 64, 64))
    os.remove(f"{film}/work/video/unit_fill2_64x64.lock")


def test_windowed_clip(film, original):
    v = clip_view.WindowedClip("ZZTEST", 0.1, 0.4, hold=0.2, width=80)
    assert v.f == original and v.folder() == f"{film}/work/video/ZZTEST_clip_0.1_0.4_0_80"
    d = v.prep()
    assert open(d + "/ok").read() == "1" and len(jpgs(d)) == 15 and cv2.imread(d + "/00001.jpg").shape[1] == 80
    assert np.array_equal(v.raw_frame(0.0), v.raw_frame(0.2)) and not np.array_equal(v.raw_frame(0.2), v.raw_frame(0.3)), "the first frame stays frozen"
    assert v.clip_tile(0.3, 40, 40).shape == (40, 40, 3) and v.bare(0.5, 64, 36).shape == (36, 64, 3)
    cropped = clip_view.WindowedClip("ZZTEST", 0.1, 0.4, frame=(0.5, 0.0, 0.5), width=80)
    assert not np.array_equal(cropped.clip_tile(0.3, 40, 40), v.clip_tile(0.3, 40, 40))
    brighter = clip_view.WindowedClip("ZZTEST", 0.1, 0.4, lum=1.5, width=80)
    assert brighter.image(0.5, 2.0, 64, 36).mean() > clip_view.WindowedClip("ZZTEST", 0.1, 0.4, width=80).image(0.5, 2.0, 64, 36).mean()


def test_inset_clip_shows_the_video_inside_the_last_frame(film, tmp_path):
    os.makedirs(f"{film}/visuals/unit_scene")
    for i in range(3):
        cv2.imwrite(f"{film}/visuals/unit_scene/{i:04d}.jpg", np.full((90, 160, 3), 40 * i, np.uint8))

    class Film:
        def raw_frame(s, seconds):
            return np.full((90, 160, 3), 250, np.uint8)

    o = clip_view.InsetClip("unit_scene", Film(), 0.0, 2.0).image(1.0, 3.0, 160, 90)
    assert abs(int(o[45, 80, 0]) - 250) <= 1 and abs(int(o[5, 5, 0]) - 80) <= 2, "the video in the middle, the last frame of the scene around"
    shutil.rmtree(f"{film}/visuals/unit_scene")
