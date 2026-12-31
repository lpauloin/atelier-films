"""The seamless journey: giant photos stand in the terrain; the camera flies from one to the next, into it and out again.

A library for montages and scene scripts (not a tool to run). Everything is in kilometres, in the frame of the
current region (atelier/terrain/region.py), z pointing up. A camera is a key
[frame, x, y, z, target x, target y, target z, focal length in mm for a 36 mm wide sensor].

A panel (a photo standing in the landscape): dict(c=[x, y, z] centre, az=azimuth the photo faces (degrees,
0 = north, 90 = east), l=width in km, titre=title, alt=altitude text, pied=[x, y, z] the trail point it shows).

- `flight_keys(a, b, n)` makes the camera keys of a flight between two panels, for blender/terrain/real_terrain.py;
- `curve(keys, frame)` is the same interpolation as in real_terrain.py: the camera at a given frame;
- `eye`, `point`, `panel_map` project the terrain and the panels into the image;
- the view `Flight(scene)` shows the rendered flight (visuels/suites/<scene>, scenario work/scenes/<scene>.json)
  and lays the real photos over it, pixel for pixel, with the same camera.

The elevation of the region (data/<region>/haut.npy and cadre.json, made by `atelier elevation`) is read the first
time an altitude is asked for, not at import.

French names (`Trajet`, `sol`, `courbe`, `oeil`, `chemin`…) are kept as aliases for existing montages.
"""

import functools
import json
import math

import numpy as np

from atelier.terrain import region

F0 = 26.0  # focal length of the flights, in mm for a 36 mm wide sensor: a moderate wide angle


def heading(az):
    """Return the horizontal unit vector pointing to azimuth `az` (degrees, 0 = north, 90 = east)."""
    a = math.radians(az)
    return np.array([math.sin(a), math.cos(a), 0.0])


dirv = heading


def full_frame_position(p, f=F0):
    """Return the place from which the panel p fills the screen exactly, for a focal length f."""
    return np.array(p["c"], float) + heading(p["az"]) * p["l"] * f / 36


plein = full_frame_position


def _relief():
    """Return (altitudes in km, step, x of the west edge, y of the north edge) of the current region; loaded once."""
    return region.load().elevation_km()


def ground(x, y):
    """Return the ground altitude in km at the point (x, y) in km, in the current region."""
    return region.load().ground(x, y)


sol = ground


def curve(K, t, mono=True):
    """Return the value at time t of the curve through the keys K = [[time, values…], …] (the same as in real_terrain.py).

    `mono`: between two keys the curve never overshoots their values (no bounce); otherwise mean slopes, more supple.
    Before the first key and after the last one, the value stays put."""
    K = np.array(K, float)
    x, y = K[:, 0], K[:, 1:]
    if t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0) if mono else (d[:-1] + d[1:]) / 2
    i = int(np.searchsorted(x, t)) - 1
    hh = x[i + 1] - x[i]
    u = (t - x[i]) / hh
    return (2 * u**3 - 3 * u * u + 1) * y[i] + (u**3 - 2 * u * u + u) * hh * m[i] + (3 * u * u - 2 * u**3) * y[i + 1] + (u**3 - u * u) * hh * m[i + 1]


courbe = curve


def flight_keys(a, b, n, haut=1.0, cote=0.0, recul=1.7, loin=3.4):
    """Return the camera keys of a flight of n frames: panel a full screen -> pull back -> fly over -> panel b full screen.

    haut: extra height of the middle of the flight; cote: sideways shift of the middle (km); recul, loin: how far the
    camera pulls back from a and approaches b from, in panel widths."""
    ca, cb = np.array(a["c"], float), np.array(b["c"], float)
    na, nb = heading(a["az"]), heading(b["az"])
    qa, qb = full_frame_position(a), full_frame_position(b)
    u = np.array([0, 0, 1.0])
    k1 = qa + na * recul * a["l"] + u * 0.35
    k3 = cb + nb * loin * b["l"] + u * 0.45
    la = np.cross(cb - ca, u)
    la /= np.linalg.norm(la) + 1e-9
    mi = (k1 + k3) / 2 + la * cote
    mi[2] = max(k1[2], k3[2], ca[2] + 0.8) + haut * 0.5
    pts = [(0, qa, ca), (0.26, k1, ca + u * 0.05), (0.52, mi, ca * 0.15 + cb * 0.85), (0.78, k3, cb), (1, qb, cb)]
    pts = [(f, *(np.r_[q[:2], max(q[2], ground(*q[:2]) + 0.22)] if 0 < f < 1 else q,), c) for f, q, c in pts]  # never closer than 220 m to the ground
    return [[round(f * n), *map(float, q), *map(float, c), F0] for f, q, c in pts]


chemin = flight_keys


def hidden_frames(p, K, n0, n1):
    """Return the frames from n0 to n1 (one out of three) where a ridge hides the panel p from the camera of keys K."""
    r = []
    for t in range(n0, n1, 3):
        q = curve(K, t)[:3]
        c = np.array(p["c"])
        s = np.linspace(0.02, 0.97, 90)
        if any((q + (c - q) * k)[2] < ground(*(q + (c - q) * k)[:2]) for k in s):
            r.append(t)
    return r


voir = hidden_frames


def eye(q):
    """Camera q = [x, y, z, target x, y, z, focal length] -> (position, forward, right, up, focal length / 36)."""
    q = np.asarray(q, float)
    f = q[3:6] - q[:3]
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return q[:3], f, r, np.cross(r, f), q[6] / 36


oeil = eye


def point(q, p, W, H):
    """Return where the point p falls in the W x H image of camera q: (x, y, distance ahead); (0, 0, -1) if it is behind."""
    o, f, r, u, k = eye(q)
    d = np.asarray(p, float) - o
    z = d @ f
    return (W / 2 + W * k * (d @ r) / z, H / 2 - W * k * (d @ u) / z, z) if z > 1e-4 else (0, 0, -1)


def panel_map(q, p, W, H):
    """For every pixel of the W x H image of camera q: where it falls on the panel p (u, v from 0 to 1), and whether the panel is ahead.

    Exact ray/plane intersection. Return (U, V, ahead)."""
    o, f, r, u, k = eye(q)
    n = heading(p["az"])
    c = np.asarray(p["c"], float)
    dr = np.cross([0, 0, 1.0], n)
    l = p["l"]
    ht = l * 9 / 16
    X = ((np.arange(W) + 0.5) / W - 0.5) / k
    Y = -((np.arange(H) + 0.5) / H - 0.5) * (H / W) / k
    num = (c - o) @ n
    den = f @ n + X[None] * (r @ n) + Y[:, None] * (u @ n)
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    t = num / den
    pt = lambda e, q0: (q0 @ e) + t * (f @ e + X[None] * (r @ e) + Y[:, None] * (u @ e))
    q0 = o - c
    U = pt(dr, q0) / l + 0.5
    V = 0.5 - pt(np.array([0, 0, 1.0]), q0) / ht
    return np.float32(U), np.float32(V), t > 0


carte = panel_map


@functools.lru_cache(16)
def _exactes(nom):
    """Return {frame number x 100: file} of the exact frames of a flight: visuels/exactes/<flight>/<frame x 100>.jpg."""
    import glob, os
    from atelier import project

    return {int(os.path.basename(f)[:-4]): f for f in glob.glob(project.D + f"/visuels/exactes/{nom}/*.jpg")}


def between(a, b, f):
    """Return the image at fraction f between two rendered frames: pixels are MOVED (optical flow), never blended.

    A blend doubles everything as soon as the camera moves fast, and one frame out of three stays sharp: it flickers."""
    import cv2

    f = float(f)
    if f > 0.96:
        return b
    if f > 0.5:
        a, b, f = b, a, 1 - f  # start from the nearer frame
    h, w = a.shape[:2]
    g = lambda x: cv2.cvtColor(cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    D.setFinestScale(1)
    ga, gb = g(a), g(b)
    v = D.calc(ga, gb, None)
    u = v.copy()
    Y, X = np.mgrid[0 : h // 2, 0 : w // 2].astype(np.float32)
    for _ in range(3):
        u = cv2.remap(
            v, X - f * u[..., 0], Y - f * u[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )  # the motion, seen from the frame we are making
    u = cv2.resize(cv2.GaussianBlur(u, (0, 0), 1.5), (w, h), interpolation=cv2.INTER_LINEAR) * 2
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    xa, ya = X - f * u[..., 0], Y - f * u[..., 1]
    o = cv2.remap(a, xa, ya, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    hors = np.maximum(np.maximum(-xa, xa - w + 1), np.maximum(-ya, ya - h + 1))
    if hors.max() > 0:  # at the edges, what is missing comes from the other frame
        m = np.clip((hors + 6) / 6, 0, 1)[..., None]
        q = cv2.remap(b, X + (1 - f) * u[..., 0], Y + (1 - f) * u[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        o = np.clip(o * (1 - m) + q * m, 0, 255).astype(np.uint8)
    return o


entre = between


class Flight:
    """View: the flight `scene` (visuels/suites/<scene>) with the photo we leave and the photo we enter.

    The montage gives it its neighbours through `lier`. Method and attribute names are those the engine calls
    (`base`, `lier`, `image`) or that montages override (`fond`, `scenario`, `dessiner`): they stay as they are."""

    def __init__(s, scene, texte=None):
        s.nom, s.texte = scene, texte

    def base(s, W, H):
        """No base photo: the background is a rendered frame."""
        return None

    def lier(s, avant, moi, apres):
        """Receive the previous and the next shot from the montage: their photos stand in the landscape."""
        s.av, s.moi, s.ap = avant, moi, apres

    def scenario(s):
        """Return the scenario of the flight: camera, panels ("etapes"), trail to draw."""
        from atelier import project

        return _scene(project.D + f"/work/scenes/{s.nom}.json")

    def fond(s, x, W, H):
        """Return the rendered frame of the flight at second x: the exact frame if there is one, else the 30 fps image sequence, in-between frames moved by optical flow."""
        import cv2

        ex = _exactes(s.nom).get(round(x * 3000))  # fast flight: the frame rendered for this very instant of the film, if any
        if ex:
            a = cv2.imread(ex)
            return a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if a.shape[1] > W else cv2.INTER_CUBIC)
        from atelier.themes.bare import _suite

        F = _suite(s.nom)
        y = min(len(F) - 1.0, x * 30)
        i = int(y)
        f = y - i
        a = cv2.imread(F[i])
        a = a if f < 0.04 or i + 1 >= len(F) else between(a, cv2.imread(F[i + 1]), f)
        return a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if a.shape[1] > W else cv2.INTER_CUBIC)

    def image(s, t, d, W, H, dessous=None):
        """Return the image of the shot at second t out of d: the flight, the trail, the neighbouring photos and their titles."""
        S = s.scenario()
        n0, n1 = S.get("plage", [0, S["camera"][-1][0]])
        u = _rythme(s.nom, min(1.0, max(0.0, t - 0.25) / (d - 0.5)))
        o = s.dessiner(s.fond(u * (n1 - n0) / 30, W, H), n0 + u * (n1 - n0), W, H, S)
        return s.texte(o, u * (n1 - n0) / 30) if s.texte else o  # "plage": the frames of the scenario covered by the image sequence

    def dessiner(s, o, n, W, H, S):
        """Lay over the rendered frame o, at frame n of scenario S: the trail, then the panels from the farthest to the nearest."""
        import cv2

        q = curve(S["camera"], n, S.get("monotone"))
        N = S["camera"][-1][0]
        L = []
        for i, p in enumerate(S["etapes"]):
            if p is None:
                continue
            if S.get("repli"):  # the photo we leave folds back into its pin, the next one unfolds from its own: nothing blocks the way
                ss = lambda x: (lambda u: u * u * u * (u * (6 * u - 15) + 10))(min(1.0, max(0.0, x)))
                k = 1 - ss((n - 0.15 * N) / (0.13 * N)) if i == 0 else ss((n - S.get("montre", 0.40 * N)) / (0.13 * N))
                if k < 0.02:
                    continue
                p = dict(p, l=p["l"] * k, c=[float(a + (b - a) * k) for a, b in zip(p["pied"], p["c"])])
            v = getattr(s, "av" if i == 0 else "ap", None)
            L.append((np.linalg.norm(np.array(p["c"]) - q[:3]), i, p, v))
        if S.get("chemin"):  # the trail (or the road) over the terrain, under the photos
            from atelier.terrain import trail as ch

            c = S["chemin"]
            i0 = min(len(c["s"]) - 1, max(0, int(n) - int(S.get("plage", [0])[0] if c.get("plage") else 0)))
            i1 = min(len(c["s"]) - 1, i0 + 1)
            s_ = c["s"][i0] + (c["s"][i1] - c["s"][i0]) * (n - int(n))
            al = min(1.0, max(0.0, (n - c.get("des", -99)) / 12))
            if c.get("suite") is not None and n > c["suite"]:
                o = ch.dessiner(o, q, 0.0, c.get("etapes2", ("Annapurna Base Camp",)), devant=min(1.0, (n - c["suite"]) / 60))
            o = ch.dessiner(
                o,
                q,
                s_,
                c.get("etapes", ()),
                c["reg"],
                al,
                min(1.0, max(0.0, (n - c.get("trace", -999)) / 60)),
                c.get("aller", False),
                c.get("trou"),
                _interdit(q, S, L, W, H),
            )
        for di, i, p, v in sorted(L, key=lambda x: -x[0]):
            I = _figee(v, i == 0, W, H) if v is not None else np.full((H, W, 3), (60, 140, 220) if i else (160, 90, 60), np.uint8)
            o2 = draw_panel(o, I, q, p, W, H)
            al = min(1.0, max(0.0, (n - S.get("montre", -1e9)) / 24)) if i and not S.get("repli") else 1.0
            o = o2 if al >= 1 else cv2.addWeighted(o2, al, o, 1 - al, 0)
            if p.get("titre") and i:
                n0 = S.get("enseigne", (0.50 if S.get("repli") else 0.30) * N)
                o = draw_sign(o, q, p, W, H, min(1.0, max(0.0, (n - n0) / 14)))
        return o


Trajet = Flight


@functools.lru_cache(16)
def _table(nom):
    """Return the pacing table of a flight: time runs slower when a photo is near, so we enter and leave gently (steady to the eye, not in kilometres)."""
    from atelier import project

    S = _scene(project.D + f"/work/scenes/{nom}.json")
    K = S["camera"]
    n0, n1 = S.get("plage", [0, K[-1][0]])
    n = np.linspace(n0, n1, 600)
    p = np.ones(600)
    for i, k in enumerate(n):
        if k < 0:
            continue
        q = curve(K, k, S.get("monotone"))
        for j, e in enumerate(S["etapes"]):
            if e and (j == 0) == (k < (n0 + n1) / 2):
                g = e["l"] * q[6] / 36 / np.linalg.norm(np.array(e["c"]) - q[:3])
                p[i] = max(p[i], 1 + 1.5 * min(1.0, max(0.0, (g - 0.16) / 0.34)) * min(1.0, max(0.0, (1.0 - g) / 0.12 + 0.35)))
    p = np.convolve(np.pad(p, 12, mode="edge"), np.ones(25) / 25, "valid")
    c = np.r_[0, np.cumsum((p[1:] + p[:-1]) / 2)]
    return c / c[-1], np.linspace(0, 1, 600), c[-1] / 599


def _rythme(nom, u):
    c, n, _ = _table(nom)
    return float(np.interp(u, c, n))


@functools.lru_cache(16)
def _scene(f):
    return json.load(open(f))


def _interdit(q, S, L, W, H):
    """Return the boxes taken by the big photos and their titles: no stage name may go under them."""
    B = []
    for di, i, p, v in L:
        X, Y, z = point(q, p["c"], W, H)
        l = p["l"] * q[6] / 36 / di * W / 2
        h = l * 9 / 16
        if z > 0 and l > 4:
            B.append(
                [
                    X - max(l, W * 0.13 if p.get("titre") and i else 0),
                    Y - h - (H * 0.13 if i else 0),
                    X + max(l, W * 0.13 if p.get("titre") and i else 0),
                    Y + h,
                ]
            )
    return B


_F = {}


def _figee(p, fin, W, H):
    """Return the neighbouring photo, frozen on the exact image where we leave it or come back to it."""
    from atelier.core.transitions import cle

    k = (cle(p.vue), p.t0, fin, W)
    if k not in _F:
        if len(_F) > 6:
            _F.clear()
        d = p.t1 - p.t0 + 0.5
        _F[k] = p.vue.image(d - 0.25 if fin else 0.25, d, W, H).copy()
    return _F[k]


def draw_panel(o, I, q, p, W, H):
    """Return the image o with the photo I laid on the panel p, seen by camera q: light edging, distance haze, no border when full screen."""
    import cv2

    U, V, dev = panel_map(q, p, W, H)
    b = 0.012
    g = b * 16 / 9
    ma = dev & (U > -b) & (U < 1 + b) & (V > -g) & (V < 1 + g)
    if not ma.any():
        return o
    di = float(np.linalg.norm(np.array(p["c"]) - q[:3]))
    plein_ = p["l"] * q[6] / 36
    pr = min(1.0, max(0.0, (di / plein_ - 1) / 0.06))
    ho = max(-U[0, 0], -V[0, 0], U[0, -1] - 1, V[-1, 0] - 1, U[-1, -1] - 1, V[-1, -1] - 1, -U[-1, 0], -V[0, -1])
    pr = max(pr, min(1.0, max(0.0, (float(ho) - 0.01) / 0.06)))
    larg = plein_ / di * W
    ec = min(0.12, 1.2 / larg)  # pr: 0 = full screen (no border, no haze)
    y0, y1 = np.nonzero(ma.any(1))[0][[0, -1]]
    x0, x1 = np.nonzero(ma.any(0))[0][[0, -1]]
    m = int(W * 0.02)
    y0, y1, x0, x1 = max(0, y0 - m), min(H, y1 + m), max(0, x0 - m), min(W, x1 + m)
    U, V, dev = U[y0:y1, x0:x1], V[y0:y1, x0:x1], dev[y0:y1, x0:x1]
    r = o[y0:y1, x0:x1].astype(np.float32)
    J = I
    k = 1.0
    while larg * 2 < J.shape[1] and J.shape[1] > 160:
        J = cv2.resize(J, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    f = cv2.remap(J, U * J.shape[1] - 0.5, V * J.shape[0] - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    ei = np.minimum(np.minimum(U, 1 - U), np.minimum(V, 1 - V) * 9 / 16)
    int_ = np.clip(ei / ec + 0.5, 0, 1)
    ext = np.clip((ei + b) / ec + 0.5, 0, 1) * dev
    int_ = 1 - (1 - int_) * pr
    f = f * int_[..., None] + np.float32((232, 238, 242)) * (1 - int_[..., None])
    v = 1 - math.exp(-max(0.0, di - plein_) / 34)
    f = f * (1 - v) + np.float32((205, 185, 170)) * v
    a = (ext if pr > 0 else np.ones_like(ext))[..., None]
    o = o.copy()
    o[y0:y1, x0:x1] = np.clip(r * (1 - a) + f * a, 0, 255).astype(np.uint8)
    return o


panneau = draw_panel


def draw_sign(o, q, p, W, H, al):
    """Return the image o with the name and altitude above the panel p and a stem down to the trail; it fades as we enter the photo."""
    import cv2
    from atelier.themes.bare import poser, _mot, DIN

    di = float(np.linalg.norm(np.array(p["c"]) - q[:3]))
    r = p["l"] * q[6] / 36 / di
    al *= min(1.0, max(0.0, (0.62 - r) / 0.14))
    X, Y, z = point(q, np.array(p["c"]) + [0, 0, p["l"] * 0.30], W, H)
    if al <= 0.01 or z <= 0:
        return o
    b = point(q, np.array(p["c"]) - [0, 0, p["l"] * 0.29], W, H)
    s = point(q, p["pied"], W, H)
    if s[2] > 0:
        c = o.copy()
        cv2.line(c, (int(b[0]), int(b[1])), (int(s[0]), int(s[1])), (240, 244, 246), max(1, round(W / 640)), cv2.LINE_AA)
        cv2.circle(c, (int(s[0]), int(s[1])), max(2, round(W / 260)), (60, 80, 255), -1, cv2.LINE_AA)
        o = cv2.addWeighted(c, al, o, 1 - al, 0)
    al *= min(1.0, max(0.0, (Y / H - 0.10) / 0.03))  # no room above the photo: the name waits, it never goes over it
    if al <= 0.01:
        return o
    T = 0.075
    h = round(T * H)
    w = lambda x: _mot(x, DIN, h).shape[1] / W
    tot = w(p["titre"]) + (w(p["alt"]) + 0.010 if p.get("alt") else 0)
    x0 = min(0.97 - tot, max(0.03, X / W - tot / 2))
    y = min(0.80, max(0.03, Y / H - 0.095))
    o = poser(o.copy(), p["titre"], x0, y, T, (255, 255, 255), al)
    return poser(o, p["alt"], x0 + w(p["titre"]) + 0.010, y, T, (96, 208, 255), al) if p.get("alt") else o


enseigne = draw_sign
