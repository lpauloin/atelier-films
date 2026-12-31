"""Replaying frames computed beforehand (a Blender scene, a map flight): the sequence plays once and holds on its last frame.

Every style replays such folders of `visuels/`. They all do the same four things, each with choices that show on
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
"""

import functools
import glob
import os

import cv2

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
    """Frames of `<film>/<root>/<nom>/` played once from the start of the shot. The instance holds `nom`.

    Options (class attributes): root, listing, large, rounding, reduce, enlarge (see the module), lead; `fps()` is the
    rate at which the frames were computed.
    """

    root = "visuels"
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
        f = f"{D}/{s.root}/{s.nom}"
        return f + large_suffix(f, W, s.large)

    def files(s, W):
        return frame_files(s.folder(W), s.listing)

    def frame(s, t, W, H, offset=0.0, start=0, speed=1.0):
        """-> (the frame at W x H, its index, the number of frames, the position as a float), t seconds into the shot"""
        F = s.files(W)
        x = position(t, s.fps(), s.lead, offset, start, speed)
        i = index(x, len(F), s.rounding)
        return fit(cv2.imread(F[i]), W, H, s.reduce, s.enlarge), i, len(F), x

    def image(s, t, d, W, H, dessous=None):
        return s.frame(t, W, H)[0]
