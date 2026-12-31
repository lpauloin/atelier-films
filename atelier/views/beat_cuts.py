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


def settling_steps(n, aspect, t, pas, tous=2, crans=(1.0, 1.14, 1.30), ancre=None, lead=0.25):
    """Centre and zoom, t seconds into the shot, of photo `n` coming closer in steps; -> (cx, cy, zoom).

    A step lasts `tous` beats of `pas` seconds; `crans` are the zooms, capped by the largest that crops no face (free with
    an anchor). Every step but the first arrives 3 % too close and settles. The centre goes from the middle of the photo
    to its subject (or to `ancre`) as the zoom grows.
    """
    cx, cy, zm = framing(n, aspect)
    if ancre:
        cx, cy = ancre
        zm = 9.0
    tb = max(0.0, t - lead)
    i = min(len(crans) - 1, int(tb / (pas * tous)))
    v = tb - i * pas * tous
    z = min(crans[i], max(1.0, zm)) * (1 + 0.03 * (1 - ease_out(v / 0.18, 2)) * (1 if i else 0))
    k = min(1.0, (z - 1) / max(0.01, crans[-1] - 1) * 1.5)
    return 0.5 + (cx - 0.5) * k, 0.5 + (cy - 0.5) * k, z


class BeatCuts(LookHooks):
    """A montage in hard cuts on the beats: each photo arrives slightly too close and settles.

    plans = [(name, beats)] or [(name, beats, anchor)]; pas = seconds of a beat; ancres = {name: (cx, cy)} for the plans
    that give no anchor.
    """

    name = "boucle"  # of the shot, in the keys of the memory and in the face check
    punch = 0.05  # how much too close a photo arrives
    settle = 0.16  # seconds it takes to settle
    memory = 14  # photos kept ready
    rewind = False  # when the plans are over: True = the last photo stays as it is; False = it arrives once more
    check_punch = True  # the face check also looks at the photo as it arrives, too close

    def __init__(s, plans, pas=0.6, ancres=None):
        s.plans, s.pas, s.ancres = list(plans), pas, ancres or {}

    def image(s, t, d, W, H, dessous=None):
        tb = max(0.0, t - 0.25)
        x = 0.0
        for p in s.plans:
            n, T = p[0], p[1]
            if tb < x + T * s.pas:
                break
            x += T * s.pas
        else:
            if s.rewind:
                x -= T * s.pas
        anc = p[2] if len(p) > 2 else s.ancres.get(n)
        what = s.name.capitalize()
        a = s.remember((s.name, n, frozen(anc), W, H), lambda: s.finish(s.crop(n, W, H, 1.0, anc, what)), s.memory)
        if s.check_punch:
            s.check(n, window.visible_window(a.shape[1], a.shape[0], W, H, 0.5, 0.5, 1 + s.punch), what + " (à-coup)")
        return engine.zoomed(a, 1 + s.punch * (1 - ease_out((tb - x) / s.settle, 2)))


class PushedWalk(LookHooks):
    """A line of walkers crosses the screen: one photo per beat, each pushes the previous one aside (motion blur) and drifts gently the same way.

    ns = the photos; a new one every `tous` beats of `pas` seconds; sens > 0: they enter from the right.
    """

    caption_at = {}

    def __init__(s, ns, pas=0.6, tous=1, tr=None, fr=None, ancres=None, sens=1):
        s.ns, s.pas, s.tous, s.tr, s.fr, s.ancres, s.sens = list(ns), pas, tous, tr, fr, ancres or {}, sens

    def _im(s, i, W, H):
        n = s.ns[i]
        anc = s.ancres.get(n)
        return s.remember(("marche", n, frozen(anc), W, H), lambda: s.finish(s.crop(n, int(W * 1.06), H, 1.0, anc, "Marche", window.read_size(W, H))), 14)

    def image(s, t, d, W, H, dessous=None):
        tb = max(0.0, t - 0.25)
        P_ = s.pas * s.tous
        i = min(len(s.ns) - 1, int(tb / P_))
        v = (tb - i * P_) / P_
        mg = int(W * 0.06)  # the photo is cropped 6 % wider than the frame, to drift in

        def cadre_(j, vv):
            a = s._im(j, W, H)
            dx = int(mg * min(1.0, max(0.0, vv)) * 0.9)
            dx = dx if s.sens > 0 else mg - dx
            return a[:, dx : dx + W]

        o = cadre_(i, v)
        e = ease_out((tb - i * P_) / 0.20, 2) if i > 0 and i * P_ <= tb else 1.0
        if e < 1:
            A = cadre_(i - 1, 1.0)
            k = int(W * e)
            fl = (1 - abs(2 * e - 1)) * W * 0.05
            A, B = engine.motion_blur(A, fl), engine.motion_blur(o, fl)
            o = np.empty_like(A)
            if s.sens > 0:
                o[:, : W - k], o[:, W - k :] = A[:, k:], B[:, :k]
            else:
                o[:, k:], o[:, :k] = A[:, : W - k], B[:, W - k :]
        return s.caption(o.copy(), t - 0.35, d - t - 0.25, **s.caption_at)


class SwayOnBeat(LookHooks):
    """The photo sways on the beats (once to the left, once to the right) and comes closer in steps.

    amp = degrees of the sway; crans = the successive zooms, spread over the shot; a sway every `tous` beats of `pas` seconds.
    """

    caption_at = {}

    def __init__(s, n, pas=0.6, tous=1, amp=4.0, crans=(1.0, 1.0), ancre=None, tr=None, fr=None, z=1.0):
        s.n, s.pas, s.tous, s.amp, s.crans, s.ancre, s.tr, s.fr, s.z = n, pas, tous, amp, crans, ancre, tr, fr, z

    def image(s, t, d, W, H, dessous=None):
        b = s.remember(("danse", s.n, s.ancre, s.z, W, H), lambda: s.finish(s.crop(s.n, W, H, s.z, s.ancre, "Danse")))
        tb = max(0.0, t - 0.25)
        P_ = s.pas * s.tous
        i = int(tb / P_)
        v = tb - i * P_
        e = ease_out(v / 0.16, 2)
        a0 = s.amp * (1 if (i - 1) % 2 == 0 else -1) if i > 0 else 0.0
        a1 = s.amp * (1 if i % 2 == 0 else -1)
        ang = a0 + (a1 - a0) * e
        zc = s.crans[min(len(s.crans) - 1, i * len(s.crans) // max(1, int(round((d - 0.5) / P_))))]
        k = zc * (1 + 0.03 * max(0.0, 1 - v / 0.22))
        h, w = b.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, k)
        M[0, 2] += W / 2 - w / 2
        M[1, 2] += H / 2 - h / 2
        o = cv2.warpAffine(b, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return s.caption(o, t - 0.35, d - t - 0.25, **s.caption_at)
