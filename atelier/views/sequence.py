"""Replaying frames computed beforehand (a Blender scene, a map flight): the sequence plays once and holds on its last frame.

Every style replays such folders of `visuals/`. They all do the same four things, each with choices that show on
screen and are therefore OPTIONS here, with the value each style has always had:

    listing    "numbered": 0000.jpg, 0001.jpg… (the number of such files gives the length)
               "glob": every *.jpg of the folder, in alphabetical order
    large      what to do for a frame wider than 1920 pixels: "ignore" (the same folder is enlarged), "optional"
               (`<name>_4k` when it exists), "required" (`<name>_4k`, and the style stops when it is missing)
    rounding   which frame is shown at a given time: "floor", "round" (to the nearest, ties to even) or "half_up"
    reduce, enlarge   filters used when the frame read is larger or smaller than the one asked for

    frame_files(folder, listing)        the paths of the frames, in order
    large_suffix(folder, W, large)      "" or "_4k"
    position(t, fps, lead, …)           where the sequence is, in frames, t seconds into the shot
    index(x, n, rounding)               the frame shown at that position
    fit(a, W, H, reduce, enlarge)       the frame at the size asked for

    FrameSequence                       the view: a style subclasses it, sets the options, and lays its label or blends the
                                        last frames into the photo that follows (the joins are the style's own)
    TimedSequence                       the same, started `start` seconds in, with a callback that draws over each frame
    JoinedSequence                      joined to the views before and after it: its first and last frames slide towards them
    CarriedSequence                     joined to the view after it, which carries on alone once the camera of the sequence stops
    PacedSequence                       played from a given frame at a given speed; the large version must match the small one
    StretchedSequence                   a range of frames stretched exactly over the duration of the shot, joined at both ends
    LockedSequence                      locked on the second of a sound that runs across several shots
    CutInSequence                       a sequence into which other views are cut, time running on underneath
    ReversedSequence                    the frames played backwards, faster and faster, starting from the view it leaves

Joins: a 3D scene often starts or ends on a photo that a photo view then shows alone. The rendered photo is never as
sharp as the real one, so the sequence slides towards the bare frame of that view (its `bare(u, W, H)`) over a few
frames: `join_ends`.
"""

import functools
import glob
import os

import cv2
import numpy as np

from atelier.compose.easing import smootherstep
from atelier.core import engine
from atelier.core.engine import D


@functools.lru_cache(64)
def frame_files(folder, listing="numbered"):
    """The paths of the frames of the sequence kept in `folder`, in playing order (kept in memory: a sequence does not change during a render).

    "numbered": NNNN.jpg, counted (a missing folder is an error); "glob": every *.jpg, sorted (a missing folder is empty).
    """
    if listing == "glob":
        return tuple(sorted(glob.glob(f"{folder}/*.jpg")))
    n = len([f for f in os.listdir(folder) if f[:4].isdigit() and len(f) == 8])
    return tuple(f"{folder}/{i:04d}.jpg" for i in range(n))


def large_suffix(folder, W, large="ignore"):
    """What to add to `folder` to read the frames of a film W pixels wide: "_4k" beyond 1920 when the rule `large` says so."""
    if W <= 1920 or large == "ignore":
        return ""
    if large == "optional":
        return "_4k" if os.path.isdir(folder + "_4k") else ""
    return "_4k"


def position(t, fps, lead=0.25, offset=0.0, start=0, speed=1.0):
    """Position in the sequence, in frames (a float), t seconds into the shot.

    lead     seconds the shot holds its first frame (the transition into the shot covers them)
    offset   seconds skipped at the beginning
    start    first frame played
    speed    frames of the sequence per frame of the film
    """
    return start + max(0.0, t - lead + offset) * fps * speed


def index(x, n, rounding="half_up"):
    """The frame shown at position x of a sequence of n frames; after the end, the last one."""
    i = int(x) if rounding == "floor" else int(round(x)) if rounding == "round" else int(x + 0.5)
    return min(n - 1, i)


def fit(a, W, H, reduce=cv2.INTER_AREA, enlarge=cv2.INTER_AREA):
    """The frame `a` at W x H: itself when it already has that width, otherwise resized with `reduce` or `enlarge`."""
    return a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=reduce if a.shape[1] > W else enlarge)


class FrameSequence:
    """Frames of `<film>/<root>/<name>/` played once from the start of the shot. The instance holds `name`.

    Options (class attributes): root, listing, large, rounding, reduce, enlarge (see the module), lead; `fps()` is the
    rate at which the frames were computed.
    """

    root = "visuals"
    listing = "numbered"
    large = "ignore"
    rounding = "half_up"
    reduce = cv2.INTER_AREA
    enlarge = cv2.INTER_AREA
    lead = 0.25

    def fps(s):
        return engine.FPS

    def folder(s, W):
        """the folder read for a film W pixels wide"""
        f = f"{D}/{s.root}/{s.name}"
        return f + large_suffix(f, W, s.large)

    def files(s, W):
        return frame_files(s.folder(W), s.listing)

    def ready(s, W):
        """False while none of its frames is computed: `atelier final` then leaves the segments that show this shot for later."""
        return len(s.files(W)) > 0

    def inputs(s, W):
        """what this view reads, for the fingerprint of the segments that show it: its folder of frames"""
        return [s.folder(W)]

    def frame(s, t, W, H, offset=0.0, start=0, speed=1.0):
        """-> (the frame at W x H, its index, the number of frames, the position as a float), t seconds into the shot"""
        F = s.files(W)
        x = position(t, s.fps(), s.lead, offset, start, speed)
        i = index(x, len(F), s.rounding)
        return fit(cv2.imread(F[i]), W, H, s.reduce, s.enlarge), i, len(F), x

    def image(s, t, d, W, H, under=None):
        return s.frame(t, W, H)[0]


class TimedSequence(FrameSequence):
    """Frames of `<film>/<root>/<name>/` played from the second `start`; text(image, seconds) draws over each frame (a clock, a label)."""

    def __init__(s, name, start=0.0, text=None):
        s.name, s.start, s.text = name, start, text

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        a, _, _, x = s.frame(t, W, H, offset=s.start)
        return s.text(a, x / s.fps()) if s.text else a


# ---------------------------------------------------------------- joins with the neighbouring views
def join_ends(a, i, n, k, W, H, start=None, end=None):
    """Frame `a` (number i of n) blended into the views it is joined to, over k frames at each end; -> the frame.

    start  the view shown before: its last bare frame, `start.bare(1.0, W, H)`, fades out over the first k frames
    end    the view shown after: its first bare frame, `end.bare(0.0, W, H)`, fades in over the last k frames
    """
    if start and i < k:
        w = 1 - i / k
        a = cv2.addWeighted(a, 1 - w, start.bare(1.0, W, H), w, 0)
    if end and i > n - 1 - k:
        w = (i - (n - 1 - k)) / k
        a = cv2.addWeighted(a, 1 - w, end.bare(0.0, W, H), w, 0)
    return a


class JoinedSequence(FrameSequence):
    """Frames played once, joined to the views before and after (see `join_ends`). The instance holds name, and may hold start, end, k, place.

    join       frames of a join when the instance gives no `k`
    missing    None: a missing folder is an error. A colour (BGR): a sequence not rendered yet shows that colour in
               the preview; beyond 1920 pixels it must be there, with as many frames as the small one
    label(o, u)   the theme's place name, u seconds after the picture started moving
    """

    join = 10
    missing = None

    def files(s, W):
        if s.missing is None:
            return super().files(W)
        folder = s.folder(W)
        return frame_files(folder) if os.path.isdir(folder) else ()

    def label(s, o, u):
        return o

    def image(s, t, d, W, H, under=None):
        if s.missing is not None:
            folder = s.folder(W)
            n = len(s.files(W))
            assert n or W <= 1920, f"sequence missing at large size: {folder}"
            if not n:
                return np.full((H, W, 3), s.missing, np.uint8)
            small = f"{D}/{s.root}/{s.name}"
            assert W <= 1920 or n == (len(frame_files(small)) if os.path.isdir(small) else 0), folder
        a, i, n, _ = s.frame(t, W, H)
        a = join_ends(a, i, n, getattr(s, "k", s.join), W, H, getattr(s, "start", None), getattr(s, "end", None))
        return s.label(a, t - s.lead) if getattr(s, "place", None) else a


class CarriedSequence(FrameSequence):
    """Frames played once, then carried on by the view `end` it ends on. The instance holds name, end, place.

    As soon as the camera of the scene has stopped (`settle` frames before the end) the picture slides, over `over`
    frames, towards the exact sharpness of `end`, whose own movement then goes on alone until the end of the shot: no
    visible joint. `label(o, u)` is the theme's.
    """

    settle = 35
    over = 9

    def label(s, o, u):
        return o

    def image(s, t, d, W, H, under=None):
        a, _, n, _ = s.frame(t, W, H)
        fps, u = s.fps(), max(0.0, t - s.lead)
        k = (u * fps - n + s.settle) / s.over
        if s.end is not None and k > 0:
            b = s.end.bare((u - n / fps) / max(0.1, d - 2 * s.lead - n / fps), W, H)
            a = b if k >= 1 else cv2.addWeighted(a, 1 - k, b, k, 0)
        return s.label(a, t - s.lead) if s.place else a


class PacedSequence(FrameSequence):
    """Every *.jpg of the folder, played once from frame `start` at `speed` source frames per frame of the film.

    Beyond 1920 pixels the frames of `<name>_4k` are read: there must be as many as in the small folder (the small
    frames are never enlarged). A sequence not rendered yet shows a plain grey.
    """

    listing, rounding = "glob", "floor"
    grey = 60

    def __init__(s, name, speed=1.0, start=0):
        s.name, s.v, s.d = name, speed, start

    def files(s, W):
        F = frame_files(f"{D}/{s.root}/{s.name}", s.listing)
        if W > 1920:
            q = frame_files(f"{D}/{s.root}/{s.name}_4k", s.listing)
            assert len(q) == len(F), f"{s.name}: {len(q)} 4K frames for {len(F)}"
            F = q
        return F

    def image(s, t, d, W, H, under=None):
        if not s.files(W):
            return np.full((H, W, 3), s.grey, np.uint8)
        return s.frame(t, W, H, start=s.d, speed=s.v)[0]


class StretchedSequence(FrameSequence):
    """Frames i0 to i1 stretched over the duration of the shot (never a frozen frame, whatever the tempo); v = imposed speed, in frames per frame.

    Joined at both ends as in `join_ends`, but by position (a float): the blend does not step with the frames.
    Beyond 1920 pixels it reads `<name>_4k` and stops if it is missing.
    """

    large, enlarge = "required", cv2.INTER_CUBIC

    def __init__(s, name, i0=0, i1=None, start=None, end=None, k=10, v=None):
        s.name, s.i0, s.i1, s.start, s.end, s.k, s.v = name, i0, i1, start, end, k, v
        s.n = name
        s.form = "sequence " + name

    def image(s, t, d, W, H, under=None):
        folder = s.folder(W)
        n = len(frame_files(folder)) if os.path.isdir(folder) else 0
        assert n, f"sequence missing: {folder}"
        a_, b_ = s.i0, min(n, s.i1 or n) - 1
        v = s.v or (b_ - a_ + 1) / ((d - 2 * s.lead) * s.fps())
        x = min(b_, max(a_, a_ + (t - s.lead) * s.fps() * v))  # its own clock: the frames are stretched over the shot
        a = fit(cv2.imread(f"{folder}/{index(x, n):04d}.jpg"), W, H, s.reduce, s.enlarge)
        if s.start and x < a_ + s.k:
            a = cv2.addWeighted(a, (x - a_) / s.k, s.start.bare(1.0, W, H), 1 - (x - a_) / s.k, 0)
        if s.end and x > b_ - s.k:
            k = (x - b_ + s.k) / s.k
            a = cv2.addWeighted(a, 1 - k, s.end.bare(0.0, W, H), k, 0)
        return a


class LockedSequence:
    """A 3D scene that contains a video heard across several shots: it is locked on the second of the source.

    name = folder of visuals/ (`<name>_4k` beyond 1920 pixels: required); start = second of the source at frame 0;
    ta = second of the source when this shot starts. `rate` frames of the scene per second.
    """

    root = "visuals"
    rate = 30
    lead = 0.25

    def __init__(s, name, start, ta):
        s.name, s.start, s.ta, s.form = name, start, ta, "sequence " + name

    def image(s, t, d, W, H, under=None):
        name = s.name + large_suffix(f"{D}/{s.root}/{s.name}", W, "optional")
        assert W <= 1920 or name.endswith("_4k"), f"sequence missing at large size: {s.name}"
        n = len(frame_files(f"{D}/{s.root}/{name}"))
        i = min(n - 1, max(0, int((s.ta + t - s.lead - s.start) * s.rate + 0.5)))
        a = cv2.imread(f"{D}/{s.root}/{name}/{i:04d}.jpg")
        return a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)


class CutInSequence:
    """A sequence of computed frames into which other views are cut; the thread of time (and of sound) stays continuous underneath.

    shots = [(start, end, view)] in seconds since the picture started moving. A view comes in and goes out in `fo`
    seconds; two shots that touch make a straight cut. A view is asked `clip_tile(seconds, W, H)` when it is a video
    excerpt (`is_clip`), else its bare frame `bare(progress, W, H)`. Beyond 1920 pixels the frames of `<name>_4k` are
    read; a missing frame shows `missing` (BGR).
    """

    root = "visuals"
    rate = 30
    lead = 0.25
    missing = (60, 25, 8)

    def __init__(s, name, shots, fo=0.3):
        s.name, s.pl, s.fo = name, shots, fo
        s.n = name

    def is_clip(s, view):
        return hasattr(view, "clip_tile")

    def image(s, t, d, W, H, under=None):
        u = t - s.lead
        folder = f"{D}/{s.root}/{s.name}" + ("_4k" if W > 1920 else "")
        p = None
        for i, (a, b, e) in enumerate(s.pl):
            if a <= u < b:
                g = 1 if i and abs(s.pl[i - 1][1] - a) < 0.02 else (u - a) / s.fo
                h = 1 if i < len(s.pl) - 1 and abs(s.pl[i + 1][0] - b) < 0.02 else (b - u) / s.fo
                p = (e, min(1, g, h), a, b)
        k = p[1] if p else 0
        q = None
        if k < 1:
            i = max(0, int(u * s.rate + 0.5))
            f = f"{folder}/{i:04d}.jpg"
            while not os.path.exists(f) and i > 0:
                i -= 1
                f = f"{folder}/{i:04d}.jpg"
            q = cv2.imread(f) if os.path.exists(f) else np.full((H, W, 3), s.missing, np.uint8)
            q = q if q.shape[1] == W else cv2.resize(q, (W, H), interpolation=cv2.INTER_AREA if q.shape[1] > W else cv2.INTER_CUBIC)
        if not p:
            return q
        e, k, a, b = p
        v = e.clip_tile(u - a, W, H) if s.is_clip(e) else e.bare((u - a) / (b - a), W, H)
        return v if q is None else cv2.addWeighted(q, 1 - smootherstep(k), v, smootherstep(k), 0)


class ReversedSequence:
    """The same sequence of frames in reverse: we come back out of where it had taken us. v = speed; start = the exact view we start from.

    It starts gently and reaches `v` frames per frame; over the first k frames shown it slides out of the bare frame
    of `start` (`start.bare(1.0, W, H)`). Beyond 1920 pixels `<name>_4k` is read and must be there; a sequence not
    rendered yet shows `missing` (BGR) in the preview.
    """

    root = "visuals"
    lead = 0.25
    missing = (60, 25, 8)

    def __init__(s, name, start=None, v=1.7, k=8):
        s.name, s.start, s.vi, s.k = name, start, v, k
        s.n = name

    def image(s, t, d, W, H, under=None):
        folder = f"{D}/{s.root}/{s.name}" + ("_4k" if W > 1920 else "")
        n = len(frame_files(folder)) if os.path.isdir(folder) else 0
        assert n or W <= 1920, f"sequence missing at large size: {folder}"
        if not n:
            return np.full((H, W, 3), s.missing, np.uint8)
        u = max(0.0, t - s.lead)
        u = u * u / (u + 0.35) * s.vi * engine.FPS
        i = max(0, n - 1 - int(u + 0.5))
        a = cv2.imread(f"{folder}/{i:04d}.jpg")
        a = a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if a.shape[1] > W else cv2.INTER_CUBIC)
        if s.start and n - 1 - i < s.k:
            k = 1 - (n - 1 - i) / s.k
            a = cv2.addWeighted(a, 1 - k, s.start.bare(1.0, W, H), k, 0)
        return a
