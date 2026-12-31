"""Full-frame photos driven by the beat: hard cuts that settle, a walk pushed sideways, a sway, steps forward.

    BeatCuts          a list of photos in hard cuts on the beats; each arrives slightly too close and settles
    PushedWalk        one photo per beat, each pushes the previous one aside with a motion blur, and drifts the same way
    SwayOnBeat        the photo sways once to the left, once to the right, and comes closer in steps
    settling_steps    the camera of a photo that comes closer in steps, each step arriving too close and settling

Shots start a quarter of a second before the beat: beat 0 falls at t = 0.25 s. The look comes through the hooks of
`look_hooks.LookHooks`.
"""

import cv2
import numpy as np

from atelier.compose.recent import frozen
from atelier.core import engine
from atelier.core.engine import ease_out
from atelier.core.photos import framing
from atelier.framing import window
from atelier.views.look_hooks import LookHooks


def settling_steps(n, aspect, t, step, every=2, notches=(1.0, 1.14, 1.30), anchor=None, lead=0.25):
    """Centre and zoom, t seconds into the shot, of photo `n` coming closer in steps; -> (cx, cy, zoom).

    A step lasts `every` beats of `step` seconds; `notches` are the zooms, capped by the largest that crops no face (free with
    an anchor). Every step but the first arrives 3 % too close and settles. The centre goes from the middle of the photo
    to its subject (or to `anchor`) as the zoom grows.
    """
    cx, cy, zm = framing(n, aspect)
    if anchor:
        cx, cy = anchor
        zm = 9.0
    tb = max(0.0, t - lead)
    i = min(len(notches) - 1, int(tb / (step * every)))
    v = tb - i * step * every
    z = min(notches[i], max(1.0, zm)) * (1 + 0.03 * (1 - ease_out(v / 0.18, 2)) * (1 if i else 0))
    k = min(1.0, (z - 1) / max(0.01, notches[-1] - 1) * 1.5)
    return 0.5 + (cx - 0.5) * k, 0.5 + (cy - 0.5) * k, z


class BeatCuts(LookHooks):
    """A montage in hard cuts on the beats: each photo arrives slightly too close and settles.

    shots = [(name, beats)] or [(name, beats, anchor)]; step = seconds of a beat; anchors = {name: (cx, cy)} for the shots
    that give no anchor.
    """

    shot_kind = "loop"  # of the shot, in the keys of the memory and in the face check
    punch = 0.05  # how much too close a photo arrives
    settle = 0.16  # seconds it takes to settle
    memory = 14  # photos kept ready
    rewind = False  # when the shots are over: True = the last photo stays as it is; False = it arrives once more
    check_punch = True  # the face check also looks at the photo as it arrives, too close

    def __init__(s, shots, step=0.6, anchors=None):
        s.shots, s.step, s.anchors = list(shots), step, anchors or {}

    def image(s, t, d, W, H, under=None):
        tb = max(0.0, t - 0.25)
        x = 0.0
        for p in s.shots:
            n, T = p[0], p[1]
            if tb < x + T * s.step:
                break
            x += T * s.step
        else:
            if s.rewind:
                x -= T * s.step
        anchor = p[2] if len(p) > 2 else s.anchors.get(n)
        what = s.shot_kind.capitalize()
        a = s.remember((s.shot_kind, n, frozen(anchor), W, H), lambda: s.finish(s.crop(n, W, H, 1.0, anchor, what)), s.memory)
        if s.check_punch:
            s.check(n, window.visible_window(a.shape[1], a.shape[0], W, H, 0.5, 0.5, 1 + s.punch), what + " (punch)")
        return engine.zoomed(a, 1 + s.punch * (1 - ease_out((tb - x) / s.settle, 2)))


class PushedWalk(LookHooks):
    """A line of walkers crosses the screen: one photo per beat, each pushes the previous one aside (motion blur) and drifts gently the same way.

    ns = the photos; a new one every `every` beats of `step` seconds; direction > 0: they enter from the right.
    """

    caption_at = {}

    def __init__(s, ns, step=0.6, every=1, tr=None, fr=None, anchors=None, direction=1):
        s.ns, s.step, s.every, s.tr, s.fr, s.anchors, s.direction = list(ns), step, every, tr, fr, anchors or {}, direction

    def _im(s, i, W, H):
        n = s.ns[i]
        anchor = s.anchors.get(n)
        return s.remember(("walk", n, frozen(anchor), W, H), lambda: s.finish(s.crop(n, int(W * 1.06), H, 1.0, anchor, "Marche", window.read_size(W, H))), 14)

    def image(s, t, d, W, H, under=None):
        tb = max(0.0, t - 0.25)
        P_ = s.step * s.every
        i = min(len(s.ns) - 1, int(tb / P_))
        v = (tb - i * P_) / P_
        mg = int(W * 0.06)  # the photo is cropped 6 % wider than the frame, to drift in

        def framed(j, vv):
            a = s._im(j, W, H)
            dx = int(mg * min(1.0, max(0.0, vv)) * 0.9)
            dx = dx if s.direction > 0 else mg - dx
            return a[:, dx : dx + W]

        o = framed(i, v)
        e = ease_out((tb - i * P_) / 0.20, 2) if i > 0 and i * P_ <= tb else 1.0
        if e < 1:
            A = framed(i - 1, 1.0)
            k = int(W * e)
            fl = (1 - abs(2 * e - 1)) * W * 0.05
            A, B = engine.motion_blur(A, fl), engine.motion_blur(o, fl)
            o = np.empty_like(A)
            if s.direction > 0:
                o[:, : W - k], o[:, W - k :] = A[:, k:], B[:, :k]
            else:
                o[:, k:], o[:, :k] = A[:, : W - k], B[:, W - k :]
        return s.caption(o.copy(), t - 0.35, d - t - 0.25, **s.caption_at)


class SwayOnBeat(LookHooks):
    """The photo sways on the beats (once to the left, once to the right) and comes closer in steps.

    amp = degrees of the sway; notches = the successive zooms, spread over the shot; a sway every `every` beats of `step` seconds.
    """

    caption_at = {}

    def __init__(s, n, step=0.6, every=1, amp=4.0, notches=(1.0, 1.0), anchor=None, tr=None, fr=None, z=1.0):
        s.n, s.step, s.every, s.amp, s.notches, s.anchor, s.tr, s.fr, s.z = n, step, every, amp, notches, anchor, tr, fr, z

    def image(s, t, d, W, H, under=None):
        b = s.remember(("dance", s.n, s.anchor, s.z, W, H), lambda: s.finish(s.crop(s.n, W, H, s.z, s.anchor, "Danse")))
        tb = max(0.0, t - 0.25)
        P_ = s.step * s.every
        i = int(tb / P_)
        v = tb - i * P_
        e = ease_out(v / 0.16, 2)
        a0 = s.amp * (1 if (i - 1) % 2 == 0 else -1) if i > 0 else 0.0
        a1 = s.amp * (1 if i % 2 == 0 else -1)
        ang = a0 + (a1 - a0) * e
        zc = s.notches[min(len(s.notches) - 1, i * len(s.notches) // max(1, int(round((d - 0.5) / P_))))]
        k = zc * (1 + 0.03 * max(0.0, 1 - v / 0.22))
        h, w = b.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, k)
        M[0, 2] += W / 2 - w / 2
        M[1, 2] += H / 2 - h / 2
        o = cv2.warpAffine(b, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return s.caption(o, t - 0.35, d - t - 0.25, **s.caption_at)
