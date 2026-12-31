"""Stabilize a clip: track points of the scenery, smooth the path of the camera, crop just what is needed.

    atelier stabilize video.mp4                       the whole file: prints the zoom and the correction it needs
    atelier stabilize video.mp4 12 8                  8 seconds from second 12
    atelier stabilize video.mp4 12 8 --mode tripod    for a shot that was meant to be still
    atelier stabilize video.mp4 12 8 --output s.mp4   also writes the stabilized clip (1920x1080, 30 images per second, no sound)

Two modes: `smooth` (the default) keeps the intended movement, pan or travelling, and removes the shakes;
`tripod` brings every image back to the median position, as if the camera stood on a tripod. The French names
`fluide` and `trepied` are accepted too. `--smoothing` (seconds, 1.2 by default) sets how gentle the smooth mode is.

The tool prints the crop zoom (capped at 1.22: beyond that, too much of the image would be lost) and the largest
correction, in pixels of a 1920-wide image. Without `--output`, nothing is written.
`atelier shake --video before.mp4 after.mp4` measures what was gained.

For the other modules: `trajectory(src, start, duration)` returns the correction matrices, `frames(…)` the
stabilized images. `atelier videos` and the clips of a montage (`clips.Passage`) use them.

Method: on images reduced to 640x360, up to 400 corners are followed from one image to the next (Lucas-Kanade
optical flow), which gives an overall shift and rotation (RANSAC: what moves inside the scene does not count);
their running sum is the path of the camera; the correction is the gap between that path and its smoothed version.
"""

import argparse
import os
import sys

import cv2
import numpy as np

from atelier.media import ffmpeg

W, H, FPS = 1920, 1080, 30
MAX_ZOOM = 0.22  # share of the image we accept to lose when cropping
MODES = {"smooth": "smooth", "fluide": "smooth", "tripod": "tripod", "trepied": "tripod"}  # accepted name -> mode
CLIP_ENCODING = ["-vf", "format=yuv420p", *ffmpeg.h264("30M", gop=15)]  # how a stabilized clip is written: H.264, 30 Mb/s, two key frames per second


def read(src, start, duration, w=W, h=H):
    """Yield the images of `duration` seconds of the video `src` from `start`, at 30 per second, in w x h (BGR); stops at the end of the video."""
    ffmpeg.require()
    ffmpeg.require_file(src, "video")
    yield from ffmpeg.frame_stream(src, w, h, f"fps={FPS},scale={w}:{h}", start, duration + 0.1, limit=int(duration * FPS))


def duration_of(src):
    """Return the length of a video in seconds, read by ffprobe."""
    ffmpeg.require_file(src, "video")
    try:
        return ffmpeg.probe(src).duration
    except ffmpeg.Failure as failure:
        raise SystemExit(f"unreadable video: {src} ({ffmpeg.reason(failure.stderr)})") from None


def trajectory(src, start, duration, mode="smooth", smoothing=1.2):
    """Return (2x3 matrices to apply to each 1080p image, crop zoom, largest correction in pixels) for a clip of `src`."""
    if mode not in MODES:
        raise ValueError(f"unknown stabilization mode {mode!r}: use one of {', '.join(MODES)}")
    prev = None
    T = [np.zeros(3)]  # running dx, dy, angle: the path of the camera, in pixels of the 640x360 image
    for a in read(src, start, duration, 640, 360):
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            p0 = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8)
            d = np.zeros(3)
            if p0 is not None and len(p0) > 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=3)
                ok = st[:, 0] == 1
                if ok.sum() > 12:
                    M, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if M is not None:
                        d = np.array([M[0, 2], M[1, 2], np.arctan2(M[1, 0], M[0, 0])])
            T.append(T[-1] + d)
        prev = g
    T = np.array(T)
    n = len(T)
    if MODES[mode] == "tripod":
        S = np.tile(np.median(T, 0), (n, 1))
    else:
        k = int(smoothing * FPS) | 1
        pad = np.pad(T, ((k, k), (0, 0)), mode="edge")
        g = cv2.getGaussianKernel(2 * k + 1, k / 2.2)[:, 0]
        S = np.stack([np.convolve(pad[:, i], g, "valid") for i in range(3)], 1)
    C = S - T  # the correction: from the real path to the wanted path
    e = W / 640
    cx, cy = W / 2, H / 2
    R = []
    amp = max(np.abs(C[:, 0]).max() * e / W, np.abs(C[:, 1]).max() * e / H) * 2 + np.abs(C[:, 2]).max() * 0.9
    z = 1 + min(MAX_ZOOM, amp + 0.01)  # enough zoom for the edge of the image never to enter the frame
    for dx, dy, da in C:
        c, s = np.cos(da) * z, np.sin(da) * z
        R.append(np.float32([[c, -s, cx - c * cx + s * cy + dx * e], [s, c, cy - s * cx - c * cy + dy * e]]))
    return R, z, float(np.abs(C[:, :2]).max() * e)


def frames(src, start, duration, mode="smooth", smoothing=1.2):
    """Yield the stabilized 1920x1080 images of a clip of `src`, one by one."""
    R, z, amp = trajectory(src, start, duration, mode, smoothing)
    for a, M in zip(read(src, start, duration), R):
        yield cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def write(src, start, duration, output, mode="smooth", smoothing=1.2):
    """Write the stabilized clip to `output` (H.264, 30 Mb/s, no sound); return the number of images."""
    with ffmpeg.Encoder(output, W, H, FPS, CLIP_ENCODING, what=f"{output} could not be written") as encoder:
        for a in frames(src, start, duration, mode, smoothing):
            encoder.write(a)
    if not encoder.frames:
        raise SystemExit(f"{output} could not be written: no image read in {src} at {start} s")
    return encoder.frames


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier stabilize", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="the original video")
    p.add_argument("start", nargs="?", type=float, default=0.0, help="start of the clip, in seconds (default 0)")
    p.add_argument("duration", nargs="?", type=float, help="length of the clip, in seconds (default: to the end)")
    p.add_argument("--mode", choices=tuple(MODES), default="smooth", help="smooth: movement smoothed; tripod: still shot")
    p.add_argument("--smoothing", type=float, default=1.2, help="how gentle the smooth mode is, in seconds (default 1.2)")
    p.add_argument("--output", help="write the stabilized clip to this .mp4 file")
    a = p.parse_args(argv)
    duration = a.duration if a.duration is not None else duration_of(a.video) - a.start
    if duration <= 0:
        raise SystemExit(f"nothing to stabilize: the clip starts at {a.start} s, after the end of {a.video}")
    R, z, amp = trajectory(a.video, a.start, duration, a.mode, a.smoothing)
    if len(R) < 2:
        raise SystemExit(f"no image read in {a.video} from {a.start} s: unreadable video, or clip outside the video")
    print(os.path.basename(a.video), a.start, MODES[a.mode], "zoom", round(z, 3), "largest correction", round(amp), "px", f"({len(R)} images)")
    if z >= 1 + MAX_ZOOM:
        print("  the zoom is at its maximum: the clip moves too much to be fully stabilized")
    if a.output:
        print("written:", a.output, f"({write(a.video, a.start, duration, a.output, a.mode, a.smoothing)} images)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
