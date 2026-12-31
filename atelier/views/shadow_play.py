"""Shadow theatre: cut-out subjects as rod puppets in front of a lit screen; shadows dancing on a wall, then the photo as a fresco.

RodPuppets     the subjects of the photos, cut out (work/masques), become puppets on rods that rise and dance in front of
               a cloth screen lit by a lamp, between two pleated curtains and under a scalloped valance
WallShadows    the people of a photo first dance as shadows on a wall, by firelight; then the lamp rises and the whole
               photo appears at the same place, painted on the wall like a fresco with flaking plaster

dim_wall(a, k)                     a photo of a wall, less saturated, darker and warmer: something to cast shadows on
people_mask(n, w, h)               the cut-out of photo n (work/masques/<n>.png) as a float mask, or None
fresco(a, m, W, H, haut, tone)     the whole photo at screen size with the flaking edge of a painted plaster
"""

import math
import os

import cv2
import numpy as np

from atelier.core import effects
from atelier.core.engine import D, write_text, smooth, ease_out
from atelier.textures import engraving, noise


class RodPuppets:
    """Shadow theatre: the subjects of the photos ns, cut out, become rod puppets that dance in front of the screen lit by the lamp.

    pas = seconds between two entrances (and the beat of the dance); haut = height of the puppets (fraction of the frame);
    gardes = {photo: (x0, x1)} keeps only part of the width of a cut-out; tr, fr = title and subtitle written on the screen.
    """

    cloth = (190, 228, 248)  # BGR: the screen,
    curtain = (34, 30, 150)  # the curtains,
    valance = (30, 28, 128)  # the valance,
    braid = (60, 180, 225)  # its braid and tassels,
    leather = (28, 36, 58)  # the edging of the figures,
    rod = (30, 40, 60)  # the rods,
    ink = (40, 50, 90)  # and the words
    fonts = ("lum", "ital")

    def __init__(s, ns, pas=0.5, tr=None, fr=None, haut=0.66, gardes=None):
        s.ns, s.pas, s.tr, s.fr, s.haut, s.gardes = ns, pas, tr, fr, haut, gardes or {}
        s._c = {}

    def upper(s, text):
        """the title in capitals"""
        return text.upper()

    def subject(s, n, L):
        """the cut-out subject of photo n: (image, mask)"""
        return effects.subject(n, L)

    def base(s, W, H):
        return None

    def stage(s, W, H):
        """the lit screen with its curtains and its valance, float BGR"""
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        dd = np.hypot((x - W / 2) / W, (y - H * 0.48) / H)
        ecran = np.zeros((H, W, 3), np.float32)
        ecran[:] = s.cloth
        ecran *= np.clip(1.16 - dd * 1.5, 0.22, 1.1)[..., None]
        g = np.random.default_rng(9)
        ecran += (cv2.resize(g.random((H // 3, W // 3), dtype=np.float32), (W, H)) - 0.5)[..., None] * 9
        lr = int(W * 0.085)
        xs = np.arange(lr, dtype=np.float32)
        plis = (0.55 + 0.45 * np.cos(xs / lr * math.pi * 5.0)) * (0.55 + 0.45 * xs / lr)
        rideau = np.array(s.curtain, np.float32)[None, None, :] * (0.45 + 0.75 * plis)[None, :, None] * np.ones((H, 1, 1), np.float32)
        ecran[:, :lr] = rideau  # pleated curtains, on each side
        ecran[:, W - lr :] = rideau[:, ::-1]
        hv = int(H * 0.10)
        for k in range(13):  # scalloped valance, at the top
            cx = int(W * (k + 0.5) / 13)
            cv2.ellipse(ecran, (cx, hv // 2), (int(W / 26) + 2, hv), 0, 0, 180, s.valance, -1, cv2.LINE_AA)
            cv2.ellipse(ecran, (cx, hv // 2), (int(W / 26) + 2, hv), 0, 0, 180, s.braid, max(2, H // 300), cv2.LINE_AA)
            cv2.circle(ecran, (cx, hv // 2 + hv + max(3, H // 120)), max(3, H // 110), s.braid, -1, cv2.LINE_AA)
        cv2.rectangle(ecran, (0, 0), (W, hv // 2), s.valance, -1)
        return ecran

    def puppet(s, nn, W, H):
        """the cut-out of photo nn as a puppet: (image, mask), its bottom cut straight, edged like painted leather"""
        a, m = s.subject(nn, int(H * 1.6))
        if nn in s.gardes:  # keep only part of the width (a person seen from behind, for example, is left out)
            g0, g1 = s.gardes[nn]
            a, m = a[:, int(a.shape[1] * g0) : int(a.shape[1] * g1)], m[:, int(m.shape[1] * g0) : int(m.shape[1] * g1)]
        lig = (m > 128).sum(1)
        bon = np.where(lig >= lig.max() * 0.55)[0]
        bas = int(bon.max()) if len(bon) else m.shape[0]
        a, m = a[:bas], m[:bas].copy()
        for yy in range(int(bas * 0.58), bas):  # in the lower part of the bust, everything between the two edges is kept (table, hands): no more notches
            xs = np.where(m[yy] > 128)[0]
            if len(xs):
                m[yy, xs.min() : xs.max()] = 255  # bottom cut straight where the silhouette is still solid: the ragged edge disappears behind the frame
        m = cv2.GaussianBlur(cv2.erode(m, np.ones((7, 7), np.uint8)), (0, 0), 0.9)
        lis = cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), (0, 0), 0.8)
        # an edging around the figure, like the painted leather of the puppets
        a = (a * (m[..., None] / 255.0) + np.array(s.leather, np.float32) * (1 - m[..., None] / 255.0)).astype(np.uint8)
        m = lis
        k = min(H * s.haut / a.shape[0], W * 0.92 / len(s.ns) / a.shape[1])
        a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (a.shape[1], a.shape[0]))
        p = int(max(a.shape[:2]) * 0.18)
        a = cv2.copyMakeBorder(a, p, 0, p, p, cv2.BORDER_CONSTANT)
        m = cv2.copyMakeBorder(m, p, 0, p, p, cv2.BORDER_CONSTANT)
        return a, m

    def _prep(s, W, H):
        if (W, H) not in s._c:
            s._c = {(W, H): (s.stage(W, H), [s.puppet(nn, W, H) for nn in s.ns])}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        ecran, F = s._prep(W, H)
        o = ecran * (1.0 + 0.035 * math.sin(t * 9.0) + 0.02 * math.sin(t * 23.0))
        n = len(F)
        for i, (a, m) in enumerate(F):
            e = ease_out((t - i * s.pas) / 0.5, 3)
            if e <= 0:
                continue
            ph = t / (2 * s.pas) * 2 * math.pi + i * 2.1
            ang = 9.0 * math.sin(ph) * (1 if n == 1 else 0.8)
            saut = abs(math.sin(t / s.pas * math.pi)) * H * 0.045
            h, w = a.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h), ang, 1.0)
            aw = cv2.warpAffine(a, M, (w, h))
            mw = cv2.warpAffine(m, M, (w, h))
            x0 = int(W * (i + 0.5) / n - w / 2)
            y0 = int(H * 1.02 - (h + H * 0.12) * e - saut)
            bx = int(W * (i + 0.5) / n)
            for sx in (-0.10, 0.10):
                cv2.line(o, (bx + int(w * sx * 0.5), H), (bx + int(w * sx * 1.6) + int(ang * 3), int(y0 + h * 0.80)), s.rod, max(4, H // 140), cv2.LINE_AA)
            ya, yb, xa, xb = max(0, y0), min(H, y0 + h), max(0, x0), min(W, x0 + w)
            if yb <= ya or xb <= xa:
                continue
            ms = mw[ya - y0 : yb - y0, xa - x0 : xb - x0].astype(np.float32)[..., None] / 255
            sh = cv2.GaussianBlur(mw, (0, 0), H / 50)[ya - y0 : yb - y0, xa - x0 : xb - x0].astype(np.float32)[..., None] / 255
            reg = o[ya:yb, xa:xb]
            reg *= 1 - 0.30 * sh * (1 - ms)
            reg[:] = reg * (1 - ms) + aw[ya - y0 : yb - y0, xa - x0 : xb - x0] * ms
        o = np.clip(o, 0, 255).astype(np.uint8)
        if s.tr:
            o = write_text(o, s.upper(s.tr), 0.5, 0.20, 0.070, s.fonts[0], coul=s.ink, t=t - 0.3, sortie=d - t, inter=0.12, pas=0.03)
        if s.fr:
            o = write_text(o, s.fr, 0.5, 0.265, 0.052, s.fonts[1], coul=s.ink, t=t - 0.7, sortie=d - t, pas=0.015)
        return o


def dim_wall(a, k=0.80):
    """The photo of a wall `a`, a fifth less saturated, darkened to k and warmed: float BGR."""
    a = a.astype(np.float32)
    g = a.mean(2, keepdims=True)
    return (g + (a - g) * 0.8) * k * np.array((0.86, 0.96, 1.06), np.float32)


def people_mask(n, w, h):
    """The cut-out of photo n (work/masques/<n>.png) at w x h, float 0..1; None when the photo has none."""
    pm = f"{D}/work/masques/{n}.png"
    return cv2.resize(cv2.imread(pm, 0), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 if os.path.exists(pm) else None


def fresco(a, n, W, H, haut, tone=None):
    """The whole photo `a` (name n) at screen size, with the flaking edge of a painted plaster, and its mask of the people if there is one.

    haut = the largest share of the height it may take; tone(image) = a correction applied once it is reduced.
    -> (image, alpha, mask or None, (x0, y0, w, h))
    """
    h0, w0 = a.shape[:2]
    k = min(H * haut / h0, W * 0.90 / w0)
    w, h = int(w0 * k), int(h0 * k)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    if tone:
        a = tone(a)
    m = people_mask(n, w, h)
    al = np.ones((h, w), np.float32)
    al[0, :] = al[-1, :] = al[:, 0] = al[:, -1] = 0
    dist = cv2.distanceTransform((al > 0).astype(np.uint8), cv2.DIST_L2, 5) / (H * 0.034)
    al = np.clip((dist + (noise.cells(w, h, max(2, H // 12), 31) + 0.35 * noise.cells(w, h, max(2, H // 45), 32)) * 2.0 - 0.50) / 0.05, 0, 1)
    al = cv2.GaussianBlur(al, (0, 0), 0.8)
    return a, al, m, ((W - w) // 2, int((H - h) * 0.46), w, h)


class WallShadows:
    """Shadow theatre on a wall: the people of the photo n first dance as shadows, by firelight (their cut-out is used only as a silhouette);
    then the lamp rises and the whole photo appears at the same place, painted on the wall like a fresco with flaking plaster.

    paroi = the photo of the wall; pas = the beat of the dance; ombre = share of the shot spent as shadows (0: the fresco alone);
    haut = height of the fresco; tourne = degrees of slow rotation; cote = side of the fire (1 or -1).
    A look gives `wall(n, W, H)` (see `dim_wall`), `painting(n, W, H, haut)` (see `fresco`) and `label(o, t, re)`.
    """

    plaster = (186, 212, 228)  # BGR: the rim of light plaster around the painting

    def __init__(s, n, paroi=None, pas=0.6, tr=None, fr=None, ombre=0.48, haut=0.92, tourne=0.0, cote=1):
        s.n, s.paroi, s.pas, s.tr, s.fr, s.ombre, s.haut, s.tourne, s.cote = n, paroi, pas, tr, fr, ombre, haut, tourne, cote

    def wall(s, n, W, H):
        raise NotImplementedError

    def painting(s, n, W, H, haut):
        raise NotImplementedError

    def label(s, o, t, re):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        a, al, m, (x0, y0, w, h) = s.painting(s.n, W, H, s.haut)
        mur = s.wall(s.paroi, W, H)
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        ph = (u < s.ombre) and m is not None
        feu = 1 + 0.06 * math.sin(t * 13.0) + 0.04 * math.sin(t * 29.0 + 1) + 0.03 * math.sin(t * 7.3)
        if ph:
            cx, cy = W * (0.5 - 0.32 * s.cote), H * 1.08  # the fire is at the bottom, out of frame
            L = np.clip(1.25 - np.hypot((x - cx) / W, (y - cy) / H) * 1.05, 0.25, 1.3) * feu
            o = mur * L[..., None] * np.array((0.82, 1.0, 1.16), np.float32) * 1.25
            k = min(1.0, (s.ombre - u) / 0.06)  # just before the lamp, the shadow comes to rest where the photo will be
            b = abs(math.sin(t / s.pas * math.pi))
            sc = 1 + 0.12 * smooth(k) * (1 + 0.05 * b)
            cis = 0.10 * smooth(k) * math.sin(t / s.pas * math.pi * 0.5) * s.cote
            px, py = x0 + w / 2, y0 + h
            M = np.float32([[sc, -cis * sc, px - sc * (w / 2) + cis * sc * h + W * 0.05 * s.cote * smooth(k)], [0, sc, py - sc * h - H * 0.03 * b * smooth(k)]])
            sh = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
            sh = cv2.GaussianBlur(sh, (0, 0), H / 320 * (1 + 2.5 * smooth(k)))
            sh2 = cv2.GaussianBlur(sh, (0, 0), H / 28)  # penumbra
            o = o * (1 - 0.86 * np.clip(sh * 1.1, 0, 1)[..., None]) * (1 - 0.18 * sh2[..., None])
            o = o * min(1.0, t / 0.5)
        else:
            e = smooth((u - s.ombre) / 0.08) if s.ombre > 0 else smooth(t / 0.6)
            L = np.clip(1.22 - np.hypot((x - W / 2) / W * 1.15, (y - H * 0.46) / H) * 1.25, 0.30, 1.15) * (1 + (feu - 1) * 0.35)
            o = mur * L[..., None] * 1.15
            ang = s.tourne * (1 - smooth(u))
            z = 1 + 0.035 * u
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, z)
            M[0, 2] += x0
            M[1, 2] += y0
            aw = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
            kw = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_LINEAR)
            lis = np.clip(cv2.GaussianBlur(kw, (0, 0), H / 260) * 1.6 - kw, 0, 1)[..., None]  # rim of light plaster around the painting
            om = cv2.GaussianBlur(engraving.shifted(kw, H * 0.006, H * 0.008), (0, 0), H / 120)[..., None]
            o = o * (1 - 0.22 * om * (1 - kw[..., None]))
            o = o + (np.array(s.plaster, np.float32) - o) * 0.80 * lis * e
            vg = np.clip(1.10 - np.hypot((x - W / 2) / W * 1.0, (y - H * 0.46) / H) * 0.45, 0.80, 1.06)[..., None]
            o = o * (1 - kw[..., None] * e) + aw * vg * kw[..., None] * e
            if s.ombre > 0:
                fl = max(0.0, 1 - abs(u - s.ombre - 0.03) / 0.05)
                o = o + (255 - o) * 0.45 * fl
        o = np.clip(o, 0, 255).astype(np.uint8)
        return s.label(o, t, (s.ombre * d - t - 0.15) if s.ombre > 0 else d - t)
