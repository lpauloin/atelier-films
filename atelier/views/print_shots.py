"""Shots built on paper prints: the snapshot that becomes a print, the print beside its caption, the album, the photo-booth strip.

    fitted_print      a photo as a bordered print that fits in a given height and width
    Snapshot          freeze frame: the photo full frame, a flash, and it becomes a whole print laid askew
    SidePrint         an upright photo shown whole as a print on one side, its caption on the other
    AlbumSpread       prints laid down one by one in two rows, around a caption
    BoothStrip        photo-booth strip: upright frames in a white strip laid askew, each revealed on a beat, in a flash

Shots start a quarter of a second before the beat: beat 0 falls at t = 0.25 s. The look comes through the hooks of
`look_hooks.LookHooks` (crop, finish, caption, backdrop, print_of, remember).
"""

import cv2
import numpy as np

from atelier.compose import paste
from atelier.compose.recent import frozen
from atelier.core import engine
from atelier.core.engine import ease_out
from atelier.framing import window
from atelier.views.look_hooks import LookHooks

WHITE = (250, 250, 250)


def fitted_print(a, hp, wmax, finish=None, border=0.020, colour=(248, 250, 250)):
    """The photo `a` whole, reduced to fit hp pixels high and wmax wide, graded by `finish`, inside a plain border (`border` = fraction of hp, at least 4 pixels)."""
    k = min(hp / a.shape[0], wmax / a.shape[1])
    a = cv2.resize(a, (max(2, round(a.shape[1] * k)), max(2, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
    return paste.with_border(finish(a) if finish else a, max(4, int(hp * border)), colour)


class Snapshot(LookHooks):
    """Freeze frame: the photo full frame, pushing in; on beat `click` a flash, and it becomes a whole print laid askew on a table.

    step = seconds of a beat; anchor, z = framing of the full-frame photo; ang = tilt of the print, in degrees. With
    click = 0 the shot opens on the print. The look gives `table(u, W, H)`, the ground the print lies on, and
    `whole_print(W, H)`, the print.
    """

    push = 0.05  # how far the full-frame photo moves in before the click
    scale = (1.22, 0.22, 0.02)  # the print arrives at 1.22, settles by 0.22, then grows by 2 % over the shot
    centre = 0.445  # height of the centre of the print, fraction of the frame
    shadow = ((0.008, 0.016), 0.014, 0.55)  # offset and blur (fractions of the height), darkness
    flash = (0.9, 0.22)  # strength, seconds
    flash_without_click = True  # with click = 0, does the print still arrive in a flash?
    flash_over_caption = False  # is the caption caught in the flash?
    caption_wait = 0.25  # seconds between the click and the caption
    caption_at = dict(x=0.5, y=0.842, T=0.060, centre=True)

    def __init__(s, n, tr=None, fr=None, step=0.6, click=2, anchor=None, z=1.0, ang=-2.5):
        s.n, s.tr, s.fr, s.step, s.click, s.anchor, s.z, s.ang = n, tr, fr, step, click, anchor, z, ang

    def table(s, u, W, H):
        return engine.zoomed(s.backdrop(s.n, W, H, 0.50, 7), 1.02 + 0.04 * u)

    def whole_print(s, W, H):
        a = s.print_of(s.n, int(H * 0.76))
        h, w = a.shape[:2]
        if w > W * 0.90:
            a = cv2.resize(a, (int(W * 0.90), int(h * W * 0.90 / w)), interpolation=cv2.INTER_AREA)
        return a

    def image(s, t, d, W, H, under=None):
        tb = t - 0.25
        tc = s.click * s.step
        u = min(1.0, t / max(d, 0.1))
        if tb < tc and tc > 0:
            return s.finish(s.crop(s.n, W, H, s.z * (1.0 + s.push * max(0.0, tb) / tc), s.anchor, "Refrain"))
        e = ease_out((tb - tc) / 0.30, 3)
        a = s.whole_print(W, H)
        h, w = a.shape[:2]
        o = s.table(u, W, H)
        k = (s.scale[0] - s.scale[1] * e) * (1 + s.scale[2] * u)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), s.ang * e, k)
        M[0, 2] += W / 2 - w / 2
        M[1, 2] += H * s.centre - h / 2
        (dx, dy), blur, dark = s.shadow
        paste.paste_print(o, a, M, (H * dx, H * dy), H * blur, dark)
        strength, seconds = s.flash
        f = min(1.0, max(0.0, 1 - (tb - tc) / seconds)) if tc > 0 or s.flash_without_click else 0.0

        def lit(o):
            return cv2.addWeighted(o, 1 - strength * f, np.full_like(o, 255), strength * f, 0) if f > 0 else o

        if s.flash_over_caption:
            return lit(s.caption(o, tb - tc - s.caption_wait, d - t - 0.25, **s.caption_at))
        return s.caption(lit(o), tb - tc - s.caption_wait, d - t - 0.25, **s.caption_at)


class SidePrint(LookHooks):
    """A fine upright portrait shown whole: the print on one side, on its own blurred backdrop, the caption on the other side.

    side = side of the print ("r" right, "l" left); height = height of the print (fraction of the frame). Without a caption
    the print stays in the middle.
    """

    def __init__(s, n, tr=None, fr=None, side="r", height=0.90):
        s.n, s.tr, s.fr, s.side, s.height = n, tr, fr, side, height

    def image(s, t, d, W, H, under=None):
        u = min(1.0, t / max(d, 0.1))
        o = engine.zoomed(s.backdrop(s.n, W, H, 0.62, 6), 1.03 + 0.06 * u)
        a = s.print_of(s.n, int(H * s.height))
        h, w = a.shape[:2]
        sg = 1 if s.side == "r" else -1
        cx = W * (0.5 + sg * (0.17 if (s.tr or s.fr) else 0.0))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), sg * 1.5, 0.94 + 0.05 * u)
        M[0, 2] += cx - w / 2
        M[1, 2] += H / 2 - h / 2
        paste.paste_print(o, a, M, (H * 0.008, H * 0.016), H * 0.014, 0.55)
        return s.caption(o, t - 0.9, d - t - 0.25, x=0.5 - sg * 0.26, y=0.40, T=0.085, centre=True)


class AlbumSpread(LookHooks):
    """Tender ending: the photos are laid down one by one like prints, in two rows, around the caption; slow.

    ns = the photos; one every `every` beats of `step` seconds; background = the photo of the backdrop (the last by default).
    """

    caption_at = dict(x=0.5, y=0.425, T=0.085, centre=True)

    def __init__(s, ns, tr=None, fr=None, step=0.6, every=1, background=None, subtitle=None):
        s.ns, s.tr, s.fr, s.step, s.every, s.background, s.subtitle = list(ns), tr, fr, step, every, background or ns[-1], subtitle

    def image(s, t, d, W, H, under=None):
        tb = t - 0.25
        u = min(1.0, t / max(d, 0.1))
        n = len(s.ns)
        o = engine.zoomed(s.backdrop(s.background, W, H, 0.46, 8), 1.02 + 0.05 * u)
        cols = (n + 1) // 2
        hp = int(min(H * 0.34, W * 0.96 / cols * 0.72))
        for i, x in enumerate(s.ns):
            e = ease_out((tb - i * s.step * s.every) / 0.6, 3)
            if e <= 0:
                continue
            r, c = (0, i) if i < cols else (1, i - cols)
            nb = cols if r == 0 else n - cols
            a = s.remember(("album", x, hp), lambda: s.print_of(x, hp), 14)  # noqa: B023 (called at once)
            h, w = a.shape[:2]
            if w > W * 0.97 / cols:
                a = cv2.resize(a, (int(W * 0.97 / cols), int(h * W * 0.97 / cols / w)), interpolation=cv2.INTER_AREA)
                h, w = a.shape[:2]
            px = W * (0.5 + (c - (nb - 1) / 2) * (0.96 / cols))
            py = H * (0.205 if r == 0 else 0.795)
            ang = ((i * 37) % 9 - 4) * 0.9 + (1 - e) * 8 * (1 if i % 2 else -1)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, (1 + 0.35 * (1 - e)) * (1 + 0.015 * u))
            M[0, 2] += px - w / 2
            M[1, 2] += py - h / 2
            paste.paste_print(o, a, M, (H * 0.006, H * 0.012), H * 0.010, 0.5 * e, min(1.0, e * 1.5))
        s.caption(o, tb - n * s.step * s.every - 0.2, d - t - 0.25, **s.caption_at)
        return o


class BoothStrip(LookHooks):
    """Photo-booth strip: upright frames in a white strip laid askew on a blurred backdrop; each frame is revealed on a beat, in a flash.

    ns = the photos (four, usually); one every `every` beats of `step` seconds; background = the photo of the backdrop (the
    first by default); anchors, zs = {name: anchor}, {name: zoom}; ang = tilt of the strip, in degrees.
    """

    paper = WHITE
    unexposed = (226, 230, 232)  # a frame not revealed yet
    caption_at = dict(x=0.5, y=0.815, T=0.062, centre=True)

    def __init__(s, ns, step=0.6, every=1, background=None, anchors=None, zs=None, tr=None, fr=None, ang=-3.0):
        s.ns, s.step, s.every, s.background, s.anchors, s.zs, s.tr, s.fr, s.ang = (
            list(ns),
            step,
            every,
            background or ns[0],
            anchors or {},
            zs or {},
            tr,
            fr,
            ang,
        )

    def _prep(s, W, H):
        def maker():
            n = len(s.ns)
            fh = int(H * 0.60)
            fw = int(min(fh * 0.78, W * 0.86 / n))
            b = max(4, int(H * 0.020))
            return [s.finish(s.crop(x, fw, fh, s.zs.get(x, 1.0), s.anchors.get(x), "Booth", window.read_size(W, H))) for x in s.ns], fw, fh, b

        return s.remember(("booth", tuple(s.ns), frozen(s.anchors), frozen(s.zs), W, H), maker)

    def image(s, t, d, W, H, under=None):
        F, fw, fh, b = s._prep(W, H)
        tb = t - 0.25
        n = len(F)
        u = min(1.0, t / max(d, 0.1))
        bw, bh = n * fw + (n + 1) * b, fh + 2 * b + int(H * 0.03)
        band = np.full((bh, bw, 3), s.paper, np.uint8)
        for i, a in enumerate(F):
            ti = tb - i * s.step * s.every
            x0 = b + i * (fw + b)
            if ti < 0:
                band[b : b + fh, x0 : x0 + fw] = s.unexposed
            else:
                f = max(0.0, 1 - ti / 0.25)
                band[b : b + fh, x0 : x0 + fw] = cv2.addWeighted(a, 1 - f, np.full_like(a, 255), f, 0) if f > 0 else a
        o = engine.zoomed(s.backdrop(s.background, W, H, 0.50, 7), 1.02 + 0.05 * u)
        e = ease_out(t / 0.35, 3)
        M = cv2.getRotationMatrix2D((bw / 2, bh / 2), s.ang, 1 + 0.02 * u)
        M[0, 2] += W / 2 - bw / 2
        M[1, 2] += H * 0.43 - bh / 2 + (1 - e) * H
        paste.paste_print(o, band, M, (H * 0.008, H * 0.016), H * 0.014, 0.55)
        return s.caption(o, tb - n * s.step * s.every + 0.2, d - t - 0.25, **s.caption_at)
