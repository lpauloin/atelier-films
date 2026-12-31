"""Perceived loudness (EBU R 128, in LUFS) with ffmpeg: measuring a sound, and levelling a mix in two passes.

A library for the sound tools and the montage; it is not run on its own.

    from atelier.media import lufs

    found = lufs.measure("film.mp4", "measuring film.mp4", start=1.5, duration=20)   # None when there is nothing to measure
    print(found.integrated, found.range)                                             # LUFS, LU
    lufs.write_levelled(["-i", "a.wav"], "[0]volume=2dB", "out.m4a", ["-c:a", "aac", "-b:a", "320k"], target=-15)
"""

import json
import re
from collections import namedtuple

from atelier.media import ffmpeg

Loudness = namedtuple("Loudness", "integrated range true_peak")  # LUFS, LU, dBFS (None when ffmpeg was not asked for it)


def _last(pattern, report):
    found = re.findall(pattern, report or "")
    return float(found[-1]) if found else None


def parse(report):
    """Return Loudness(integrated, range, true peak) read in what the ebur128 filter wrote (ffmpeg's stderr), or None if it measured nothing."""
    integrated = _last(r"I:\s*(-?[\d.]+) LUFS", report)
    if integrated is None:
        return None
    return Loudness(integrated, _last(r"LRA:\s*(-?[\d.]+) LU\b", report), _last(r"Peak:\s*(-?[\d.]+) dBFS", report))


def measure(path, what, start=None, duration=None, filters=None, channels=None, peak=False):
    """Return the Loudness of a film or of a sound, or None if ffmpeg found nothing to measure.

    what: the beginning of the message if ffmpeg fails ("measuring …"); start, duration: the part to measure, in
    seconds; filters: an ffmpeg audio filter chain applied before the measure; channels: number of channels the
    sound is brought to first; peak: also measure the true peak (slower)."""
    cut = (["-ss", str(start)] if start is not None else []) + (["-t", str(duration)] if duration is not None else [])
    meter = (filters + "," if filters else "") + "ebur128" + ("=peak=true" if peak else "")
    arguments = ["-nostdin", "-hide_banner", *cut, "-i", path, "-vn", *(["-ac", str(channels)] if channels else []), "-af", meter, "-f", "null", "-"]
    return parse(ffmpeg.run(arguments, what, text=True).stderr)


def write_levelled(inputs, graph, output, encoding, target=-15, true_peak=-1.5, loudness_range=11, rate=48000, what=None):
    """Write the sound made by an ffmpeg filter graph, brought to `target` LUFS in two passes; return what the first pass measured.

    inputs: the ffmpeg arguments of the inputs ("-ss", …, "-i", file, …); graph: the `-filter_complex` graph, without
    a label on its output; encoding: the ffmpeg options of the output ("-c:a", "aac", …).
    First pass: the loudnorm filter measures the whole sound. Second pass: it applies one constant gain (linear
    mode), so the dynamics of the mix are kept; the true peak stays under `true_peak` dBTP."""
    what = what or f"writing {output}"
    goal = f"loudnorm=I={target:g}:TP={true_peak:g}:LRA={loudness_range:g}"
    first = ffmpeg.run(["-hide_banner", *inputs, "-filter_complex", f"{graph},{goal}:print_format=json[o]", "-map", "[o]", "-f", "null", "-"], what, text=True)
    try:
        report = first.stderr
        m = json.loads(report[report.rindex("{") : report.rindex("}") + 1])
        measured = f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}"
    except (ValueError, KeyError):
        raise ffmpeg.Failure(f"{what}: ffmpeg did not report the loudness of the sound ({ffmpeg.reason(first.stderr)})", first.stderr) from None
    second = f"{graph},{goal}:linear=true:{measured},aresample={rate}[o]"
    ffmpeg.run(["-v", "error", "-y", *inputs, "-filter_complex", second, "-map", "[o]", *encoding, output], what)
    return m
