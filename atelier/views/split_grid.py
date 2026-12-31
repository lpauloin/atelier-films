"""The screen divided into panels that arrive on the beats: strips that lift, panels that squeeze in, tiles that pop.

    LiftingStrips     one photo hidden by coloured vertical strips; each strip lifts on a beat, from left to right
    SqueezedPanels    the first photo is full frame, the next ones enter from the right and squeeze it: never an empty screen
    PoppingGrid       tiles arrive one per beat on a darkened backdrop, the last one in the middle; then they all beat time

Shots start a quarter of a second before the beat (`montage` enters early): beat 0 falls at t = 0.25 s. The look comes
through the hooks of `look_hooks.LookHooks` (read, check, crop, finish, caption, remember, backdrop).
"""

import cv2
import numpy as np

from atelier.compose.recent import frozen
from atelier.core import engine
from atelier.core.engine import ease_out
from atelier.core.photos import framing, paste
from atelier.framing import window
from atelier.views.look_hooks import LookHooks

WHITE = (250, 250, 250)
SPIRAL = {9: [0, 2, 6, 8, 1, 3, 5, 7, 4], 6: [0, 2, 4, 5, 3, 1], 4: [0, 3, 1, 2], 8: [0, 3, 4, 7, 1, 2, 5, 6]}  # corners first, the middle last


class LiftingStrips(LookHooks):
    """A group arrives in vertical strips: the screen is first striped in the colours of the look, each strip lifts to reveal a person.

    cuts = x positions (fractions of the screen) between two people; step = seconds of a beat, every = beats between two
    strips, departure = beats before the first; then the whole photo moves slowly forward and the caption comes.
    """

    colours = ((38, 26, 200), (214, 236, 246), (146, 132, 8))  # of the strips, in turn (BGR)
    line = WHITE  # between two strips
    caption_at = dict(x=0.5, y=0.74, T=0.085, centre=True)

    def __init__(s, n, cuts, step=0.6, every=0.5, tr=None, fr=None, anchor=None, z=1.0, departure=1.0):
        s.n, s.cuts, s.step, s.every, s.tr, s.fr, s.anchor, s.z, s.departure = n, list(cuts), step, every, tr, fr, anchor, z, departure

    def picture(s, W, H):
        return s.remember(("bands", s.n, frozen(s.anchor), s.z, W, H), lambda: s.finish(s.crop(s.n, W, H, s.z, s.anchor, "Bands")))

    def image(s, t, d, W, H, under=None):
        im = s.picture(W, H)
        tb = t - 0.25
        X = [0] + [int(c * W) for c in s.cuts] + [W]
        o = im.copy()
        C = s.colours
        g = max(1, int(H * 0.004))
        end = s.departure * s.step + (len(X) - 1) * s.step * s.every
        for i in range(len(X) - 1):
            e = ease_out((tb - s.departure * s.step - i * s.step * s.every) / 0.26, 3)
            if e >= 1:
                continue
            hh = int(H * (1 - e))
            x0, x1 = X[i], X[i + 1]
            if hh > 0:
                if i % 2:
                    o[H - hh :, x0:x1] = C[i % 3]
                else:
                    o[:hh, x0:x1] = C[i % 3]
                if i < len(X) - 2:
                    o[:, max(0, x1 - g) : x1] = s.line
        if tb > end:
            o = engine.zoomed(o, 1 + 0.035 * min(1.0, (tb - end) / max(0.5, d - end)))
        return s.caption(o, tb - end - 0.1, d - t - 0.25, **s.caption_at)


class SqueezedPanels(LookHooks):
    """The screen splits on the beats: the first photo is full frame, the second enters from the right and squeezes it, then the third.

    ns = the photos; step, every = a panel every `every` beats of `step` seconds; anchors = {name: (cx, cy)}, zs = {name: zoom};
    `weights` (set by a subclass) = the shares of the width, when the panels must not be equal.
    """

    ground = WHITE  # shows between two panels
    weights = None
    caption_at = {}

    def __init__(s, ns, step=0.6, every=2, anchors=None, zs=None, tr=None, fr=None):
        s.ns, s.step, s.every, s.anchors, s.zs, s.tr, s.fr = list(ns), step, every, anchors or {}, zs or {}, tr, fr

    def _prep(s, W, H):
        def maker():
            R = []
            for j, n in enumerate(s.ns):
                a = s.read(n, window.read_size(W, H))
                h, w = a.shape[:2]
                cx, cy, zm = framing(n, w / h)
                if n in s.anchors:
                    cx, cy = s.anchors[n]
                wm = W / max(1, j) if j else W  # maximum width of this panel
                S = max(wm / w, H / h) * s.zs.get(n, 1.0)
                b = cv2.resize(a, (max(int(wm), round(w * S)), max(H, round(h * S))), interpolation=cv2.INTER_AREA if S < 1 else cv2.INTER_LINEAR)
                y0 = int(min(max(0, cy * b.shape[0] - H / 2), b.shape[0] - H))
                b = s.finish(b[y0 : y0 + H])
                wf = W / len(s.ns)
                bx = min(max(0, cx * b.shape[1] - wf / 2), b.shape[1] - wf)
                s.check(n, (bx / b.shape[1], y0 / (h * S), (bx + wf) / b.shape[1], (y0 + H) / (h * S)), "Divided")
                R.append((b, cx))
            return R

        return s.remember(("divided", tuple(s.ns), frozen(s.anchors), frozen(s.zs), W, H), maker)

    def image(s, t, d, W, H, under=None):
        R = s._prep(W, H)
        tb = max(0.0, t - 0.25)
        n = len(R)
        g = max(2, int(H * 0.009))
        share = s.weights or [1.0] * n
        e = [share[0]] + [share[j] * ease_out((tb - j * s.step * s.every) / 0.24, 3) for j in range(1, n)]
        tot = sum(e)
        o = np.full((H, W, 3), s.ground, np.uint8)
        x = 0.0
        for j, (b, cx) in enumerate(R):
            w = W * e[j] / tot
            x0, x1 = int(round(x)), int(round(x + w))
            x += w
            if j:
                x0 += g
            pw = x1 - x0
            if pw < 2:
                continue
            bx = int(min(max(0, cx * b.shape[1] - pw / 2), b.shape[1] - pw))
            o[:, x0:x1] = b[:, bx : bx + pw]
        return s.caption(o, t - 0.35, d - t - 0.25, **s.caption_at)


class PoppingGrid(LookHooks):
    """The screen fills up: the tiles arrive one per beat (or half beat) on a darkened background photo, the last one in the middle; then they all beat time.

    ns = the photos, by rows of `cols`; background = the photo behind; anchors, zs = {name: anchor}, {name: zoom}. When the shot
    has a word (`tr`), the look draws one more tile, placed in the middle: `word_tile(cw, ch)`.
    """

    border = WHITE
    orders = SPIRAL  # {number of tiles: the order in which they arrive}

    def __init__(s, ns, background, cols=3, step=0.6, every=0.5, anchors=None, zs=None, tr=None, fr=None):
        s.ns, s.background, s.cols, s.step, s.every, s.anchors, s.zs, s.tr, s.fr = list(ns), background, cols, step, every, anchors or {}, zs or {}, tr, fr

    def word_tile(s, cw, ch):
        """the tile that carries the word of the shot, cw x ch"""
        return np.zeros((ch, cw, 3), np.uint8)

    def _prep(s, W, H):
        def maker():
            n = len(s.ns) + (1 if s.tr else 0)
            rows = n // s.cols
            g = max(3, int(H * 0.010))
            cw, ch = (W - g * (s.cols + 1)) // s.cols, (H - g * (rows + 1)) // rows
            C = [s.finish(s.crop(x, cw, ch, s.zs.get(x, 1.0), s.anchors.get(x), "Grid", window.read_size(W, H))) for x in s.ns]
            if s.tr:
                C.insert(n // 2, s.word_tile(cw, ch))
            return C, cw, ch, g, rows, cv2.convertScaleAbs(s.backdrop(s.background, W, H, 0.42, 5))

        return s.remember(("grid", tuple(s.ns), s.background, s.cols, frozen(s.anchors), frozen(s.zs), s.tr, s.fr, W, H), maker)

    def image(s, t, d, W, H, under=None):
        C, cw, ch, g, rows, background = s._prep(W, H)
        tb = t - 0.25
        n = len(C)
        order = s.orders.get(n, list(range(n)))
        o = background.copy()
        end = n * s.step * s.every
        for rank, i in enumerate(order):
            ti = tb - rank * s.step * s.every
            if ti < 0:
                continue
            e = ease_out(ti / 0.20, 3)
            pulse = 0.0
            if tb > end:
                v = ((tb - end) % s.step) / s.step
                pulse = 0.05 * max(0.0, 1 - v * 3.5) * (1 if (int((tb - end) / s.step) + i) % 2 == 0 else 0.3)
            k = (0.55 + 0.45 * e) * (1 + pulse)
            r, c = divmod(i, s.cols)
            cx = g + c * (cw + g) + cw / 2
            cy = g + r * (ch + g) + ch / 2
            w2, h2 = int(cw * k) // 2 * 2, int(ch * k) // 2 * 2
            a = C[i] if (w2, h2) == (cw, ch) else cv2.resize(C[i], (w2, h2), interpolation=cv2.INTER_LINEAR)
            b = max(2, int(H * 0.005))
            a = cv2.copyMakeBorder(a, b, b, b, b, cv2.BORDER_CONSTANT, value=s.border)
            f = max(0.0, 1 - ti / 0.18)
            if f > 0:
                a = cv2.addWeighted(a, 1 - 0.7 * f, np.full_like(a, 255), 0.7 * f, 0)
            paste(o, a, np.full(a.shape[:2], 255, np.uint8), int(cx - a.shape[1] / 2), int(cy - a.shape[0] / 2))
        return o
