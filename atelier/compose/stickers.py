"""Stickers: an image cut out with scissors, ready to be pasted with `paste.paste_sticker`.

A sticker is a pair (premultiplied float32 BGR image, float32 alpha 0-1). The paper that shows around a cut-out and
in the border of a print is the look's own colour: every function takes it as `paper` (BGR).

    cut_out(img, m, edge, paper)          a photo and its mask -> the subject with a hand-cut paper edge
    from_cutout_image(x, edge, paper)     a BGRA illustration -> the same
    as_print(a, margin, paper)            a photo -> a print with its paper margin, fully opaque
    lay_print(o, img, x, y, w, …)         a photo laid on the frame as such a print
    jerky(t, rate)                        time quantised, for motion that moves like cut-out paper
    pop_sticker(o, sticker, …)            a sticker that pops up, sways a little, and settles
"""

import math

import cv2
import numpy as np

from atelier.compose import easing, paste


def cut_out(img, m, edge=0.012, paper=(228, 240, 246)):
    """The subject of `img` under the mask m (0-255), cropped to it, with a paper edge as if cut out by hand; -> sticker.

    edge = width of the paper edge, as a fraction of the long side of the image (at least 6 pixels before the 1.6 factor).
    """
    ys, xs = np.where(m > 128)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    e = int(max(6, edge * max(img.shape[:2]) * 1.6))
    pad = e * 3
    a = cv2.copyMakeBorder(img[y0:y1, x0:x1], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=paper)
    al = cv2.copyMakeBorder(m[y0:y1, x0:x1], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    al = cv2.GaussianBlur(al, (0, 0), 1.2)
    duration = (al > 110).astype(np.uint8) * 255
    bl = cv2.dilate(duration, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    bl = cv2.GaussianBlur(bl, (0, 0), e * 0.35)
    bl = np.clip((bl.astype(np.float32) - 110) * 6, 0, 255).astype(np.uint8)  # smoothed outline, as if cut out by hand
    A = al.astype(np.float32)[..., None] / 255
    B = bl.astype(np.float32)[..., None] / 255
    rgb = a.astype(np.float32) * A + np.array(paper, np.float32) * (1 - A)
    return (rgb * B).astype(np.float32), B[..., 0]


def from_cutout_image(x, edge=0.03, paper=(228, 240, 246)):
    """A BGRA illustration (already cut out: its alpha is its shape) with a paper edge around it; -> sticker.

    edge = width of the paper edge, as a fraction of the long side of the image (at least 4 pixels).
    """
    e = int(max(4, edge * max(x.shape[:2])))
    pad = e * 3
    x = cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    al = x[..., 3]
    bl = cv2.dilate((al > 100).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    bl = np.clip((cv2.GaussianBlur(bl, (0, 0), e * 0.3).astype(np.float32) - 110) * 6, 0, 255) / 255
    A = (al.astype(np.float32) / 255)[..., None]
    return ((x[..., :3].astype(np.float32) * A + np.array(paper, np.float32) * (1 - A)) * bl[..., None]).astype(np.float32), bl


def as_print(a, margin, paper=(228, 240, 246)):
    """The image `a` as a paper print: a margin of `margin` pixels of `paper` around it, fully opaque; -> sticker."""
    c = paste.with_border(a, margin, paper)
    return c.astype(np.float32), np.ones(c.shape[:2], np.float32)


def lay_print(o, img, x, y, w, angle=0.0, margin=0.03, paper=(228, 240, 246), shadow=0.5):
    """Lays `img` on `o` like a paper print (margin, slight rotation, shadow); -> a new frame.

    x, y = centre and w = width of the photo, as fractions of the frame; margin = fraction of the width of the photo.
    """
    H, W = o.shape[:2]
    pw = int(w * W)
    ph = int(pw * img.shape[0] / img.shape[1])
    st = as_print(cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA), int(margin * pw), paper)
    return paste.paste_sticker(o, st, x, y, st[0].shape[0] / H, angle, shadow)


def jerky(t, rate=12):
    """The time t held at `rate` steps a second: motion computed from it jumps like cut-out paper moved by hand."""
    return math.floor(t * rate) / rate


def pop_sticker(o, sticker, cx, cy, height, angle, t, start, lag, grow, sway, calm, shadow, scale=1.0, rate=12):
    """A sticker that pops up at (cx, cy): it grows with a small overshoot, sways, and comes to rest; -> the frame (o itself before it appears).

    sticker  a sticker, or a function that returns it (called only once the sticker shows)
    height   its final height, fraction of the frame (multiplied by `scale`); angle = its final angle in degrees
    t        seconds into the shot; it appears at start + lag and takes `grow` seconds to reach its size
    sway     (degrees, speed, phase) of the swaying, which dies away in `calm` seconds
    shadow   darkness of its shadow; rate = steps a second of the jerky motion
    """
    tq = jerky(t, rate)
    u = (tq - start - lag) / grow
    if u <= 0:
        return o
    st = sticker() if callable(sticker) else sticker
    a = angle + sway[0] * math.sin(tq * sway[1] + sway[2]) * max(0.0, 1 - (t - start - lag) / calm)
    return paste.paste_sticker(o, st, cx, cy, height * easing.pop(u) * scale, a, shadow)
