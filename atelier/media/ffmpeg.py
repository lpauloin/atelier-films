"""The one place that runs ffmpeg and ffprobe: clear messages, probing, decoding frames and sound, encoding H.264.

A library for the tools and the engine; it is not run on its own, and it knows nothing about a film.

    from atelier.media import ffmpeg

    ffmpeg.require("ffmpeg", "ffprobe")                           # a message if a program is missing
    ffmpeg.run(["-v", "error", "-y", "-i", a, b], f"writing {b}")  # a message with ffmpeg's last error line if it fails
    info = ffmpeg.probe("film.mp4")                               # duration, fps, frames, width, height, has_audio
    frames, process = ffmpeg.frames("film.mp4", 160, 90, "scale=160:90:flags=area,format=gray")
    samples = ffmpeg.sound("music.wav", 22050)
    ffmpeg.extract_frames("clip.mov", "work/clip/%05d.jpg", start=12, duration=4, video_filter="fps=30,scale=1920:-2")
    with ffmpeg.Encoder("clip.mp4", 1920, 1080, 30, ["-vf", "format=yuv420p", *ffmpeg.h264("30M", gop=15)]) as encoder:
        encoder.write(frame)

A failure is a `Failure`: a `SystemExit` (a message, no traceback) that keeps what ffmpeg wrote in `stderr`, for the
callers that word the message themselves.
"""

import json
import os
import shutil
import subprocess
import tempfile
from collections import namedtuple

import numpy as np

Info = namedtuple("Info", "duration fps frames width height has_audio")  # what `probe` returns
BT709 = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]  # colour tags of every film written
SAMPLE_FORMATS = {"f32le": np.float32, "s16le": np.int16}


class Failure(SystemExit):
    """ffmpeg or ffprobe failed: the message for the user, and in `stderr` everything the program wrote."""

    def __init__(self, message, stderr=""):
        super().__init__(message)
        self.stderr = stderr


def require(*programs):
    """Stop with a message if one of these programs is not installed (`ffmpeg` alone when none is named)."""
    for program in programs or ("ffmpeg",):
        if not shutil.which(program):
            raise SystemExit(f"{program} not found: install ffmpeg (on a Mac: brew install ffmpeg); `atelier doctor` lists what is missing")


def require_file(path, what, hint=""):
    """Return `path` if the file exists; otherwise stop, saying what is missing (`what`) and how to get it (`hint`)."""
    if not os.path.isfile(path):
        raise SystemExit(f"{what} not found: {path}" + (f"\n{hint}" if hint else ""))
    return path


def reason(stderr):
    """Return the last meaningful line ffmpeg wrote when it failed."""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    lines = [x.strip() for x in (stderr or "").split("\n") if x.strip()]
    return lines[-1] if lines else "ffmpeg gave no reason"


def _text(stderr):
    return stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else stderr or ""


def run(arguments, what=None, **options):
    """Run `ffmpeg arguments` with captured output and return the finished process; if it fails, stop with `what` and the reason.

    options: those of `subprocess.run` (`text=True` to read `stderr` as text, `input=` for bytes piped to ffmpeg)."""
    require("ffmpeg")
    r = subprocess.run(["ffmpeg", *arguments], capture_output=True, **options)
    if r.returncode:
        raise Failure((f"{what}: " if what else "") + f"ffmpeg failed ({reason(r.stderr)})", _text(r.stderr))
    return r


# ---------- what a file holds


def probe(path):
    """Return Info(duration in seconds, frames per second, number of frames, width, height, has_audio) of a media file, read by ffprobe.

    fps, frames, width and height are those of the first video stream, 0 when the file has none. The number of
    frames is the one the file announces, else duration x fps: `count_frames` counts them for real.
    A file ffprobe cannot read, or without a duration, is a `Failure`."""
    require("ffprobe")
    entries = "stream=codec_type,nb_frames,r_frame_rate,width,height:format=duration"
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", entries, "-of", "json", path], capture_output=True, text=True)
    try:
        report = json.loads(r.stdout)
        duration = float(report["format"]["duration"])
        streams = report.get("streams", [])
        video = next((s for s in streams if s.get("codec_type") == "video"), {})
        numerator, denominator = video.get("r_frame_rate", "0/1").split("/")
        fps = float(numerator) / float(denominator) if float(denominator) else 0.0
        announced = str(video.get("nb_frames", ""))
        frames = int(announced) if announced.isdigit() else round(duration * fps)
        size = int(video.get("width", 0)), int(video.get("height", 0))
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Failure(f"cannot read {path} ({reason(r.stderr)})", r.stderr.strip()) from None
    return Info(duration, fps, frames, *size, any(s.get("codec_type") == "audio" for s in streams))


def count_frames(path):
    """Return the number of video frames really present in a file (its packets are counted); 0 if it is missing or cannot be read."""
    command = ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path]
    count = subprocess.run(command, capture_output=True, text=True).stdout.strip().strip(",")
    return int(count) if count.isdigit() else 0


# ---------- decoding


def _decode_command(path, video_filter, start, duration, count, rate, pix_fmt, hwaccel):
    """Return the ffmpeg command that writes the raw frames of a video to its standard output."""
    command = ["ffmpeg", "-v", "error", *(["-hwaccel", hwaccel] if hwaccel else [])]
    command += (["-ss", str(start)] if start is not None else []) + (["-t", str(duration)] if duration is not None else []) + ["-i", path]
    command += (["-frames:v", str(count)] if count is not None else []) + (["-r", str(rate)] if rate is not None else [])
    return command + ["-an", "-vf", video_filter, "-f", "rawvideo", *(["-pix_fmt", pix_fmt] if pix_fmt else []), "-"]


def frames(path, width, height, video_filter, start=None, duration=None, count=None, rate=None, pix_fmt=None, hwaccel=None):
    """Decode a video at a small size, all at once: return (frames, the finished ffmpeg process).

    frames: a uint8 array (number, height, width) in grey, or (number, height, width, 3) in BGR when `pix_fmt` is
    "bgr24"; only whole frames are kept. video_filter: the `-vf` chain; it must end at width x height, and in grey
    (`format=gray`) unless `pix_fmt` asks ffmpeg for the conversion.
    start, duration: seconds (a number, or text formatted by the caller); count: number of frames; rate: frames per
    second written; hwaccel: a hardware decoder ("videotoolbox").
    Nothing is checked here: a caller that needs frames looks at how many came, then at `process.returncode` and
    `reason(process.stderr)`."""
    require("ffmpeg")
    r = subprocess.run(_decode_command(path, video_filter, start, duration, count, rate, pix_fmt, hwaccel), capture_output=True)
    shape = (height, width, 3) if pix_fmt == "bgr24" else (height, width)
    whole = len(r.stdout) // int(np.prod(shape))
    return np.frombuffer(r.stdout, np.uint8, whole * int(np.prod(shape))).reshape(-1, *shape), r


def frame_stream(path, width, height, video_filter, start=None, duration=None, limit=None, deep=False):
    """Yield the frames of a video one by one, as uint8 arrays (height, width, 3) in BGR; at most `limit` of them.

    video_filter: the `-vf` chain, which must end at width x height. Reading stops at the end of the video; when
    the caller stops early, ffmpeg is stopped too. deep=True: 16-bit frames instead, uint16 arrays in RGB order
    (for a conversion that needs more than 8 bits, such as HLG to bt709)."""
    require("ffmpeg")
    process = subprocess.Popen(
        _decode_command(path, video_filter, start, duration, None, None, "rgb48le" if deep else "bgr24", None),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    size, read = width * height * (6 if deep else 3), 0
    try:
        while limit is None or read < limit:
            raw = process.stdout.read(size)
            if len(raw) < size:
                break
            read += 1
            yield np.frombuffer(raw, np.uint16 if deep else np.uint8).reshape(height, width, 3)
    finally:  # even when the caller stops early: do not leave ffmpeg waiting behind us
        process.stdout.close()
        process.terminate()
        process.wait()


def sound(path, rate, channels=1, fmt="f32le", start=None, duration=None, tolerant=False):
    """Return the sound of a file decoded by ffmpeg: a numpy array at `rate` Hz (one row of `channels` values per instant if channels > 1).

    `fmt`: "f32le" (float32 between -1 and 1) or "s16le" (int16). `start`, `duration`: in seconds (a number, rounded
    to the millisecond, or text formatted by the caller).
    A file without sound stops the tool, unless `tolerant`: the array is then empty."""
    require("ffmpeg")
    seconds = lambda value: value if isinstance(value, str) else f"{value:.3f}"
    cut = (["-ss", seconds(start)] if start is not None else []) + (["-t", seconds(duration)] if duration else [])
    r = subprocess.run(["ffmpeg", "-v", "error", *cut, "-i", path, "-f", fmt, "-ac", str(channels), "-ar", str(rate), "-"], capture_output=True)
    if r.returncode and not tolerant:
        raise Failure(f"unreadable sound: {path} ({reason(r.stderr)})", _text(r.stderr))
    x = np.frombuffer(r.stdout, SAMPLE_FORMATS[fmt])
    return x if channels == 1 else x[: len(x) - len(x) % channels].reshape(-1, channels)


def extract_frames(source, pattern, start=None, duration=None, video_filter=None, quality=2, options=(), what=None):
    """Write the frames of a video, or of a part of it, as numbered JPEG files; return `pattern`.

    pattern: where to write them, with the number as ffmpeg reads it ("folder/%05d.jpg"; the folder must exist).
    start, duration: seconds (a number, or text formatted by the caller); video_filter: the `-vf` chain (frame rate,
    crop, scale); quality: 1 (best) to 31; options: other ffmpeg options of the output."""
    cut = (["-ss", str(start)] if start is not None else []) + (["-t", str(duration)] if duration is not None else [])
    chain = ["-vf", video_filter] if video_filter else []
    run(["-v", "error", "-y", *cut, "-i", source, "-an", *chain, *options, "-q:v", str(quality), pattern], what or f"extracting the frames of {source}")
    return pattern


# ---------- encoding


def h264(bitrate, maxrate=None, bufsize=None, profile=None, gop=None):
    """Return the ffmpeg options of the hardware H.264 encoder (VideoToolbox).

    bitrate, maxrate, bufsize: written as ffmpeg reads them ("55M"); profile: "high"; gop: frames between two key frames."""
    options = ["-c:v", "h264_videotoolbox", "-b:v", bitrate]
    for flag, value in (("-maxrate", maxrate), ("-bufsize", bufsize), ("-profile:v", profile), ("-g", gop)):
        if value is not None:
            options += [flag, str(value)]
    return options


def film_encoding(bitrate, fps):
    """Return the ffmpeg options that encode the frames of a film: full-range BGR to bt709 video range, H.264 high profile, one key frame per second."""
    maxrate = str(int(bitrate[:-1]) * 3 // 2) + "M"
    conversion = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"]
    return [*conversion, *h264(bitrate, maxrate, profile="high", gop=fps), *BT709, "-color_range", "tv"]


def to_1080p(source, output):
    """Return the ffmpeg arguments that write the 1920 x 1080 copy of a larger film: H.264 at 14 Mb/s, bt709, sound kept as it is."""
    encoding = ["-vf", "scale=1920:1080:flags=lanczos", *h264("14M", "20M", "28M", "high"), "-pix_fmt", "yuv420p", *BT709]
    return ["-v", "error", "-y", "-i", source, *encoding, "-c:a", "copy", "-movflags", "+faststart", output]


def join_reduced(files, listing, output, width, height, sound=None, bitrate="6M"):
    """Join video files end to end into ONE smaller film: scaled to width x height and encoded again (H.264, bt709), with the sound track `sound` if one is given; return `output`.

    The list of the files is written to `listing` (ffmpeg reads it). For a light copy of a film from its rendered segments."""
    with open(listing, "w") as concat_list:
        concat_list.write("".join(concat_line(f) for f in files))
    inputs = ["-f", "concat", "-safe", "0", "-i", listing, *(["-i", sound, "-map", "0:v", "-map", "1:a"] if sound else [])]
    megabits = int(bitrate[:-1])
    encoding = [
        "-vf",
        f"scale={width}:{height}:flags=lanczos",
        *h264(bitrate, f"{megabits * 3 // 2}M", f"{megabits * 2}M", "high"),
        "-pix_fmt",
        "yuv420p",
        *BT709,
    ]
    run(["-v", "error", "-y", *inputs, *encoding, *(["-c:a", "copy"] if sound else []), "-movflags", "+faststart", output], f"writing {output}")
    return output


class Encoder:
    """Raw BGR frames piped to ffmpeg, which encodes them into `output`.

        with ffmpeg.Encoder(output, width, height, fps, options, what=f"{output} could not be written") as encoder:
            encoder.write(frame)          # a uint8 array (height, width, 3)

    options: the ffmpeg options of the output (filters, encoder), for example `film_encoding("55M", 30)`.
    Leaving the block waits for ffmpeg; if it failed, a `Failure` is raised with `what` and its last error line.
    If ffmpeg stops while frames are being written, the block is left at once and the same `Failure` is raised.
    Another error in the block is passed on once ffmpeg has finished the file with the frames it received."""

    def __init__(self, output, width, height, fps, options, what=None):
        require("ffmpeg")
        self.output, self.what, self.frames = output, what or f"writing {output}", 0
        self._errors = tempfile.TemporaryFile()  # a file, not a pipe: ffmpeg never waits for us to read it
        source = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
        self._process = subprocess.Popen(["ffmpeg", "-v", "error", "-y", *source, *options, output], stdin=subprocess.PIPE, stderr=self._errors)

    def write(self, frame):
        """Send one frame; a BrokenPipeError means ffmpeg has stopped (leave the block: the reason is reported there)."""
        self._process.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self):
        """Wait for ffmpeg and return the number of frames sent; stop with `what` and ffmpeg's reason if it failed."""
        try:
            self._process.stdin.close()
        except BrokenPipeError:  # ffmpeg stopped before reading everything: its return code says so
            pass
        code = self._process.wait()
        self._errors.seek(0)
        errors = self._errors.read().decode("utf-8", "replace")
        self._errors.close()
        if code:
            raise Failure(f"{self.what}: ffmpeg failed ({reason(errors)})", errors)
        return self.frames

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if kind is not None and not issubclass(kind, BrokenPipeError):
            try:
                self.close()
            except Failure:  # the error of the block is the one to report
                pass
            return False
        self.close()
        if kind is not None:  # the pipe broke and yet ffmpeg reports no error
            raise Failure(f"{self.what}: ffmpeg stopped reading the frames")
        return False


def concat_line(file):
    """Return the line of a file in an ffmpeg concat list (a quote in the path is escaped)."""
    return "file '" + file.replace("'", "'\\''") + "'\n"


def join(files, listing, output, sound=None):
    """Join video files end to end without encoding them again, with the sound track `sound` if one is given; return `output`.

    The list of the files is written to `listing` (ffmpeg reads it)."""
    with open(listing, "w") as concat_list:
        concat_list.write("".join(concat_line(f) for f in files))
    inputs = ["-f", "concat", "-safe", "0", "-i", listing, *(["-i", sound, "-map", "0:v", "-map", "1:a"] if sound else [])]
    run(["-v", "error", "-y", *inputs, "-c", "copy", "-movflags", "+faststart", output], f"assembling {output}")
    return output
