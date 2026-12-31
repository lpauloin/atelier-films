"""The media plumbing (atelier/media): running ffmpeg and ffprobe, probing, decoding, encoding, loudness, the montage laid out.

Every clip is synthetic and tiny (ffmpeg's own test sources), written with software encoders: nothing here needs
a graphics card, and the whole file runs in a few seconds.
"""

import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier.media import ffmpeg, lufs, timeline

SOFTWARE = ["-c:v", "mpeg4", "-q:v", "4"]  # an encoder every ffmpeg has, whatever the machine


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    """a 2 s video of 64 x 36 at 10 frames per second with a tone, the same without sound, and the tone alone"""
    d = tmp_path_factory.mktemp("media")
    paths = {name: str(d / file) for name, file in (("video", "clip.mp4"), ("mute", "mute.mp4"), ("tone", "tone.wav"), ("text", "notes.txt"))}
    picture = ["-f", "lavfi", "-i", "testsrc2=size=64x36:rate=10:duration=2"]
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=2"]
    ffmpeg.run(["-v", "error", "-y", *picture, *tone, *SOFTWARE, "-c:a", "aac", paths["video"]])
    ffmpeg.run(["-v", "error", "-y", *picture, *SOFTWARE, paths["mute"]])
    ffmpeg.run(["-v", "error", "-y", *tone, paths["tone"]])
    with open(paths["text"], "w") as f:
        f.write("not a film\n")
    return paths


# ---------------------------------------------------------------- running


def test_require(tmp_path, monkeypatch):
    ffmpeg.require()
    ffmpeg.require("ffmpeg", "ffprobe")
    with pytest.raises(SystemExit, match="no_such_program not found: install ffmpeg"):
        ffmpeg.require("ffmpeg", "no_such_program")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit, match="ffmpeg not found"):
        ffmpeg.require()
    with pytest.raises(SystemExit, match="ffmpeg not found"):
        ffmpeg.run(["-version"])
    with pytest.raises(SystemExit, match="ffprobe not found"):
        ffmpeg.probe("film.mp4")


def test_require_file(clips, tmp_path):
    assert ffmpeg.require_file(clips["text"], "notes") == clips["text"]
    with pytest.raises(SystemExit, match="list of voices not found: .*absent.json\nmake it first"):
        ffmpeg.require_file(str(tmp_path / "absent.json"), "list of voices", "make it first")
    with pytest.raises(SystemExit, match="folder is not a file not found"):
        ffmpeg.require_file(str(tmp_path), "folder is not a file")


def test_reason():
    assert ffmpeg.reason("first line\n  the real reason  \n\n") == "the real reason"
    assert ffmpeg.reason(b"bytes too\n") == "bytes too"
    assert ffmpeg.reason("") == ffmpeg.reason(None) == "ffmpeg gave no reason"


def test_run_reports_the_failure(clips, tmp_path):
    assert ffmpeg.run(["-v", "error", "-i", clips["video"], "-f", "null", "-"]).returncode == 0
    with pytest.raises(ffmpeg.Failure, match=r"^copying: ffmpeg failed \(.*Invalid data") as caught:
        ffmpeg.run(["-v", "error", "-y", "-i", clips["text"], str(tmp_path / "out.mp4")], "copying")
    assert isinstance(caught.value, SystemExit) and "Invalid data" in caught.value.stderr, "a message for the user, and ffmpeg's own words for the caller"
    with pytest.raises(ffmpeg.Failure, match=r"^ffmpeg failed \("):
        ffmpeg.run(["-v", "error", "-i", clips["text"], "-f", "null", "-"])
    assert isinstance(ffmpeg.run(["-hide_banner", "-i", clips["tone"], "-f", "null", "-"], text=True).stderr, str)


# ---------------------------------------------------------------- what a file holds


def test_probe(clips):
    info = ffmpeg.probe(clips["video"])
    assert info.duration == pytest.approx(2, abs=0.1) and info.fps == 10 and info.frames == 20
    assert (info.width, info.height, info.has_audio) == (64, 36, True)
    assert ffmpeg.probe(clips["mute"])[1:] == (10, 20, 64, 36, False)
    tone = ffmpeg.probe(clips["tone"])
    assert tone.duration == pytest.approx(2, abs=0.01) and tone[1:] == (0, 0, 0, 0, True), "a sound alone: no frame, no size"
    with pytest.raises(ffmpeg.Failure, match="cannot read .*notes.txt .*Invalid data") as caught:
        ffmpeg.probe(clips["text"])
    assert "Invalid data" in caught.value.stderr
    with pytest.raises(ffmpeg.Failure, match="cannot read nowhere.mp4"):
        ffmpeg.probe("nowhere.mp4")


def test_count_frames(clips, tmp_path):
    assert ffmpeg.count_frames(clips["video"]) == 20
    short = str(tmp_path / "short.mp4")
    ffmpeg.run(["-v", "error", "-y", "-i", clips["mute"], "-frames:v", "7", "-c", "copy", short])
    assert ffmpeg.count_frames(short) == 7
    assert ffmpeg.count_frames(clips["tone"]) == ffmpeg.count_frames(clips["text"]) == ffmpeg.count_frames("nowhere.mp4") == 0


# ---------------------------------------------------------------- decoding


def test_frames(clips):
    grey, process = ffmpeg.frames(clips["video"], 32, 18, "scale=32:18:flags=area,format=gray")
    assert grey.shape == (20, 18, 32) and grey.dtype == np.uint8 and process.returncode == 0 and grey.std() > 10
    few, _ = ffmpeg.frames(clips["video"], 32, 18, "scale=32:18:flags=area,format=gray", start="1.0000", count=3)
    assert few.shape == (3, 18, 32) and (few[0] == grey[10]).all(), "three frames from the second second"
    part, _ = ffmpeg.frames(clips["video"], 32, 18, "scale=32:18,format=gray", start=0.5, duration=1)
    assert len(part) == 10
    colour, _ = ffmpeg.frames(clips["video"], 32, 18, "scale=32:18", count=2, pix_fmt="bgr24")
    assert colour.shape == (2, 18, 32, 3)
    converted, _ = ffmpeg.frames(clips["video"], 32, 18, "scale=32:18", rate=5, pix_fmt="gray")
    assert converted.shape[1:] == (18, 32) and 9 <= len(converted) <= 12, "about half the frames at half the rate; ffmpeg converts to grey"
    nothing, process = ffmpeg.frames(clips["text"], 32, 18, "scale=32:18,format=gray")
    assert nothing.shape == (0, 18, 32) and process.returncode != 0 and "Invalid data" in ffmpeg.reason(process.stderr)
    late, process = ffmpeg.frames(clips["video"], 32, 18, "scale=32:18,format=gray", start=50)
    assert len(late) == 0 and process.returncode == 0, "after the end: no frame, and no error"


def test_frame_stream(clips, monkeypatch):
    read = list(ffmpeg.frame_stream(clips["video"], 32, 18, "fps=10,scale=32:18"))
    assert len(read) == 20 and read[0].shape == (18, 32, 3)
    assert len(list(ffmpeg.frame_stream(clips["video"], 32, 18, "fps=10,scale=32:18", start=1.5, duration=2, limit=30))) == 5, "reading stops at the end"
    assert len(list(ffmpeg.frame_stream(clips["video"], 32, 18, "fps=10,scale=32:18", limit=4))) == 4
    started, real = [], subprocess.Popen

    def recording(*a, **k):
        started.append(real(*a, **k))
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", recording)
    reader = ffmpeg.frame_stream(clips["video"], 32, 18, "fps=10,scale=32:18")
    next(reader)
    reader.close()
    assert len(started) == 1 and started[0].poll() is not None, "a reader dropped before the end leaves no ffmpeg behind"


def test_sound(clips):
    mono = ffmpeg.sound(clips["tone"], 8000)
    assert mono.dtype == np.float32 and len(mono) == pytest.approx(16000, abs=100) and 0.05 < np.abs(mono).max() <= 1
    stereo = ffmpeg.sound(clips["video"], 8000, channels=2, fmt="s16le")
    assert stereo.dtype == np.int16 and stereo.shape[1] == 2 and len(stereo) == pytest.approx(16000, abs=400)
    assert len(ffmpeg.sound(clips["tone"], 8000, start=0.5, duration=1)) == pytest.approx(8000, abs=50)
    assert (ffmpeg.sound(clips["tone"], 8000, start="0.5", duration="1") == ffmpeg.sound(clips["tone"], 8000, start=0.5, duration=1)).all()
    assert len(ffmpeg.sound(clips["mute"], 8000, tolerant=True)) == 0, "a video may have no sound"
    with pytest.raises(ffmpeg.Failure, match="unreadable sound: .*mute.mp4"):
        ffmpeg.sound(clips["mute"], 8000)


def test_extract_frames(clips, tmp_path):
    pattern = str(tmp_path / "%05d.jpg")
    assert ffmpeg.extract_frames(clips["video"], pattern, start=0.5, duration=1, video_filter="fps=10,scale=32:-2") == pattern
    written = sorted(os.listdir(tmp_path))
    assert written[0] == "00001.jpg" and 9 <= len(written) <= 11
    assert cv2.imread(str(tmp_path / "00001.jpg")).shape == (18, 32, 3)
    with pytest.raises(ffmpeg.Failure, match="extracting the frames of .*notes.txt: ffmpeg failed"):
        ffmpeg.extract_frames(clips["text"], pattern)
    assert sorted(os.listdir(tmp_path)) == written


# ---------------------------------------------------------------- encoding


def test_encoder_options():
    assert ffmpeg.h264("30M", gop=15) == ["-c:v", "h264_videotoolbox", "-b:v", "30M", "-g", "15"]
    assert ffmpeg.h264("14M", "20M", "28M", "high") == ["-c:v", "h264_videotoolbox", "-b:v", "14M", "-maxrate", "20M", "-bufsize", "28M", "-profile:v", "high"]
    film = ffmpeg.film_encoding("55M", 30)
    assert film[:2] == ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"]
    assert film[2:12] == ["-c:v", "h264_videotoolbox", "-b:v", "55M", "-maxrate", "82M", "-profile:v", "high", "-g", "30"]
    tags = dict(zip(film[12::2], film[13::2]))
    assert tags == {"-color_primaries": "bt709", "-color_trc": "bt709", "-colorspace": "bt709", "-color_range": "tv"}
    assert ffmpeg.film_encoding("10M", 30)[7] == "15M", "the peak bitrate is one and a half times the mean"
    small = ffmpeg.to_1080p("a - 4K.mp4", "a - 1080p.mp4")
    assert small[:4] == ["-v", "error", "-y", "-i"] and small[4] == "a - 4K.mp4" and small[-1] == "a - 1080p.mp4"
    assert "scale=1920:1080:flags=lanczos" in small and small[small.index("-c:a") + 1] == "copy" and small[small.index("-pix_fmt") + 1] == "yuv420p"


def test_encoder(clips, tmp_path):
    frames = [np.full((36, 64, 3), 40 * i, np.uint8) for i in range(6)]
    output = str(tmp_path / "encoded.mp4")
    with ffmpeg.Encoder(output, 64, 36, 10, SOFTWARE) as encoder:
        for frame in frames:
            encoder.write(frame)
    assert encoder.frames == 6 and ffmpeg.count_frames(output) == 6
    back, _ = ffmpeg.frames(output, 64, 36, "format=gray")
    assert [round(float(image.mean()) / 40) for image in back] == [0, 1, 2, 3, 4, 5], "the frames, in order"

    with pytest.raises(ffmpeg.Failure, match=r"^clip could not be written: ffmpeg failed \(") as caught:
        with ffmpeg.Encoder(str(tmp_path / "bad.mp4"), 64, 36, 10, ["-c:v", "no_such_encoder"], what="clip could not be written") as encoder:
            for frame in frames * 2000:  # ffmpeg stops at once: the pipe breaks long before the end
                encoder.write(frame)
    assert "no_such_encoder" in caught.value.stderr and encoder.frames < 12000

    partial = str(tmp_path / "partial.mp4")
    with pytest.raises(ZeroDivisionError):  # an error of the caller is passed on, and ffmpeg still closes the file
        with ffmpeg.Encoder(partial, 64, 36, 10, SOFTWARE) as encoder:
            encoder.write(frames[0])
            encoder.write(frames[1])
            1 / 0
    assert ffmpeg.count_frames(partial) == 2


def test_join(clips, tmp_path):
    assert ffmpeg.concat_line("/a/L'été/f000.mp4") == "file '/a/L'\\''été/f000.mp4'\n"
    listing, joined = str(tmp_path / "l.txt"), str(tmp_path / "joined.mp4")
    assert ffmpeg.join([clips["mute"], clips["mute"]], listing, joined) == joined
    assert open(listing).read() == f"file '{clips['mute']}'\n" * 2
    info = ffmpeg.probe(joined)
    assert ffmpeg.count_frames(joined) == 40 and not info.has_audio
    with_sound = str(tmp_path / "with sound.mp4")
    ffmpeg.join([clips["mute"]], listing, with_sound, clips["video"])
    assert ffmpeg.probe(with_sound).has_audio and ffmpeg.count_frames(with_sound) == 20
    with pytest.raises(ffmpeg.Failure, match="assembling .*broken.mp4: ffmpeg failed"):
        ffmpeg.join([str(tmp_path / "absent.mp4")], listing, str(tmp_path / "broken.mp4"))


# ---------------------------------------------------------------- loudness

EBUR128_REPORT = """
[Parsed_ebur128_0 @ 0x600] t: 1.9  TARGET:-23 LUFS    M: -20.1 S: -20.3     I: -20.4 LUFS       LRA:   0.5 LU
[Parsed_ebur128_0 @ 0x600] Summary:

  Integrated loudness:
    I:         -14.8 LUFS
    Threshold: -25.0 LUFS

  Loudness range:
    LRA:         3.2 LU
    Threshold: -35.0 LUFS
    LRA low:   -17.5 LUFS
    LRA high:  -14.3 LUFS

  True peak:
    Peak:       -1.5 dBFS
"""


def test_parse_a_loudness_report():
    assert lufs.parse(EBUR128_REPORT) == (-14.8, 3.2, -1.5), "the summary, not the running values before it"
    without_peak = lufs.parse(EBUR128_REPORT.split("  True peak")[0])
    assert without_peak == lufs.Loudness(-14.8, 3.2, None)
    assert lufs.parse("Output file does not contain any stream") is None and lufs.parse("") is None and lufs.parse(None) is None


def test_measure(clips):
    plain = lufs.measure(clips["tone"], "measuring the tone")
    assert -30 < plain.integrated < -15 and plain.range is not None and plain.true_peak is None
    louder = lufs.measure(clips["tone"], "measuring the tone", filters="volume=6dB")
    assert louder.integrated - plain.integrated == pytest.approx(6, abs=0.2)
    part = lufs.measure(clips["video"], "measuring the film", start=0.5, duration=1, channels=2, peak=True)
    assert part.integrated == pytest.approx(plain.integrated, abs=4) and part.true_peak == pytest.approx(-18, abs=1.5), "a sine at an eighth of full scale"
    with pytest.raises(ffmpeg.Failure, match="measuring the mute film: ffmpeg failed"):
        lufs.measure(clips["mute"], "measuring the mute film")


def test_write_levelled(clips, tmp_path):
    output = str(tmp_path / "levelled.m4a")
    measured = lufs.write_levelled(["-i", clips["tone"]], "[0]volume=-3dB", output, ["-c:a", "aac", "-b:a", "128k"], target=-16)
    assert float(measured["input_i"]) == pytest.approx(lufs.measure(clips["tone"], "tone").integrated - 3, abs=0.5), "the first pass measures the graph"
    assert lufs.measure(output, "measuring the result").integrated == pytest.approx(-16, abs=1)
    info = ffmpeg.probe(output)
    assert info.has_audio and info.duration == pytest.approx(2, abs=0.1)
    with pytest.raises(ffmpeg.Failure, match="mixing: ffmpeg failed"):
        lufs.write_levelled(["-i", clips["mute"]], "[0]volume=0dB", str(tmp_path / "none.m4a"), ["-c:a", "aac"], what="mixing")
    assert not os.path.exists(tmp_path / "none.m4a")


# ---------------------------------------------------------------- the montage laid out


def test_montage_name():
    assert timeline.montage_name("voyage.py") == "voyage" and timeline.montage_name("voyage") == "voyage"
    assert timeline.montage_name() == timeline.montage_name(None) == "story"


def in_the_film(code, film, env):
    """Run Python code in a process of its own, in the demo film: a montage sets the engine for the whole process (see tests/conftest.py)."""
    return subprocess.run([sys.executable, "-c", code], cwd=film, env=env, capture_output=True, text=True, timeout=120)


LAID_OUT = """
import json
from atelier.media import timeline

laid = timeline.laid_out_montage(rhythm_first=True)
again = timeline.laid_out_montage("story.py", chapters=[0])
chapters, shots, sounds, duration, warnings = again
print(json.dumps(dict(
    chapters=len(laid.chapters), shots=len(laid.shots), duration=laid.duration, warnings=laid.warnings, music=laid.sounds[0][0],
    start=laid.shots[0].t0, end=laid.shots[-1].t1, same=len(shots) == 12 and sounds == laid.sounds and duration == laid.duration,
    beyond=len(timeline.laid_out_montage(chapters=[5]).shots),
)))
"""


def test_laid_out_montage(film, env):
    r = in_the_film(LAID_OUT, film, env)
    assert r.returncode == 0, r.stderr
    laid = json.loads(r.stdout)  # nothing else is printed: the montage has no warning
    assert (laid["chapters"], laid["shots"], laid["music"], laid["warnings"]) == (1, 12, "DEMO", [])
    assert laid["duration"] == pytest.approx(28, abs=0.1) and laid["start"] == 0 and laid["end"] == pytest.approx(laid["duration"])
    assert laid["same"], "the name of the montage may end in .py; chapters are chosen by their numbers"
    assert laid["beyond"] == 0, "a chapter that does not exist: nothing, and no error"
    r = in_the_film("from atelier.media import timeline\ntimeline.laid_out_montage('nowhere')", film, env)
    assert r.returncode != 0 and "Traceback" not in r.stderr and "montage not found: nowhere.py" in r.stderr


LONG_MONTAGE = """from atelier.core.montage import Chapter, P


def film():
    return [Chapter("Long", "DEMO", 0, [P(None, 200)])]
"""
WARNINGS = """
import json
from atelier.media import timeline

quiet = timeline.laid_out_montage("media_long_montage", announce=False)
print("--")
timeline.laid_out_montage("media_long_montage")
print(json.dumps(quiet.warnings))
"""


def test_warnings_of_the_engine_are_kept_and_printed_once(film, env):
    """a montage longer than its music: the "!!" line of the engine is in `warnings`; it is printed unless `announce` is off"""
    with open(film + "/media_long_montage.py", "w") as f:
        f.write(LONG_MONTAGE)
    try:
        r = in_the_film(WARNINGS, film, env)
    finally:
        os.remove(film + "/media_long_montage.py")
    assert r.returncode == 0, r.stderr
    mark, printed, kept = r.stdout.splitlines()
    assert mark == "--" and printed.startswith("!! Long: music too short") and json.loads(kept) == [printed]


def test_rhythm_not_computed(tmp_path, monkeypatch):
    monkeypatch.setattr(timeline.project, "D", str(tmp_path))
    with pytest.raises(SystemExit, match="work/rythme.json is missing in .*: run `atelier rhythm` first"):
        timeline.require_rhythm()
    with pytest.raises(SystemExit, match="run `atelier rhythm` first"):
        timeline.laid_out_montage(rhythm_first=True)
    os.makedirs(tmp_path / "work")
    with open(tmp_path / "work" / "rythme.json", "w") as f:
        json.dump({}, f)
    timeline.require_rhythm()
