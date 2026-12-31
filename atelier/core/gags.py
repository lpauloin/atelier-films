"""Funny moments, always with whole photo prints, never with cut-out people.

Jumps(photos, sommet, bas, haut)   prints of people jumping bounce higher and higher in the landscape of the previous
                                   photo, burst through the mist, catch sight of the summit, fall back and land askew.
                                   Timed on six and a half seconds: a gag is short.
Bridge(fond, dossier)              a suspension bridge computed in Blender (blender/architecture/suspension_bridge.py) in front of a
                                   real photo of a valley; the photos jump onto it and make it sway.

Former French names, still valid: Sauts (Jumps), Pont (Bridge), tirage (photo_print), pose (place_print), nuees (mist).
"""

import functools, math, cv2, numpy as np
from atelier.compose import paste
from atelier.core import photos
from atelier.text.glyphs import shadowed as poser  # sharp text with a soft shadow (its name in the montages)

# two easing curves from 0 to 1 (x is clamped): e is the smoother one (zero speed and zero acceleration at both ends), lin the plain smooth step
e = lambda x: (lambda u: u * u * u * (u * (6 * u - 15) + 10))(min(1.0, max(0.0, x)))
lin = lambda x: (lambda u: u * u * (3 - 2 * u))(min(1.0, max(0.0, x)))


@functools.lru_cache(16)
def photo_print(n, h):
    """The whole print of photo n, h pixels high, with its white edging; -> image.

    (The French note also promised a little texture and an alpha: only the image is returned.)
    """
    a = photos.photo(n, 1600)
    w = round(h * a.shape[1] / a.shape[0])
    return paste.with_border(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA), max(3, round(h * 0.022)), (236, 241, 244))


tirage = photo_print


def place_print(o, I, cx, cy, ang, z=1.0, ombre=0.45, flou=0.0):
    """Print I centered on (cx, cy), in pixels, turned by ang degrees; z: scale; ombre: strength of its shadow; flou: vertical motion blur, in pixels."""
    return paste.place_print(o, I, cx, cy, ang, z, ombre, flou)


pose = place_print


@functools.lru_cache(4)
def mist(k, W, H):
    """Sheet of mist (0-1) that can be repeated vertically."""
    r = np.random.default_rng(40 + k)
    o = np.zeros((H * 2, W), np.float32)
    for n, a in ((3, 1.0), (6, 0.6), (13, 0.34), (30, 0.16), (70, 0.07)):
        g = r.random((n * 2, n + 3)).astype(np.float32)
        g = np.r_[g, g[:3]]
        q = cv2.resize(g, (W, int(H * 2 * (n * 2 + 3) / (n * 2))), interpolation=cv2.INTER_CUBIC)
        o += a * q[: H * 2]
    b = H // 5
    u = np.linspace(0, 1, b, dtype=np.float32)[:, None]
    o[-b:] = o[-b:] * (1 - u) + o[:b][::1] * u
    o = np.roll(o[: H * 2], 0, 0)
    o = (o - o.min()) / (o.max() - o.min())
    return o


nuees = mist


class Jumps:
    """The jumping prints (see the module documentation).

    ns: the photos, three prints; sommet: the photo of the summit; bas, haut: the altitudes, in meters, that the altimeter counts from and to.
    """

    nom_cle = "Sauts"

    def __init__(s, ns, sommet, bas=4130, haut=8091):
        s.ns, s.sommet, s.b, s.h = ns, sommet, bas, haut

    def base(s, W, H):
        return None

    def lier(s, a, m, b):
        """Called by the montage: a = the shot before, m = this one, b = the shot after."""
        s.av, s.ap = a, b

    def temps(s, t, d):
        return max(0.0, min(1.0, (t - 0.25) / (d - 0.5))) * 6.5  # everything is timed on six and a half seconds: a gag is short

    def camera(s, x):
        return e((x - 1.72) / 1.35) - e((x - 3.98) / 0.82)

    def image(s, t, d, W, H, dessous=None):
        from atelier.terrain.flight import _figee

        x = s.temps(t, d)
        c = s.camera(x)
        v = abs(s.camera(x + 0.03) - s.camera(x - 0.03)) / 0.06
        G = _figee(s.av, True, W, H)
        shake = math.exp(-max(0, x - 4.72) * 7) * math.sin((x - 4.72) * 46) * 0.012 if x > 4.72 else 0.0
        haze = G[: max(4, H // 40)].reshape(-1, 3).mean(0).astype(np.float32)
        haze = haze * 0.7 + np.float32((226, 220, 214)) * 0.3
        y = int(c * 5 * H + shake * H)
        o = np.empty((H, W, 3), np.float32)
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        if y < H:
            o[max(0, y) :] = G[max(0, -y) : H - y][: H - max(0, y)] if y >= 0 else np.r_[G[-y:], G[-1:].repeat(-y, 0)]
            o[: max(0, y)] = haze
        else:
            o[:] = haze
        if 0 < y < H:
            k = np.clip((np.arange(H) - y) / (H * 0.55), 0, 1)[:, None, None]
            k = k * k * (3 - 2 * k)
            o = o * k + haze * (1 - k)
        m = lin((c - 0.30) / 0.64)  # the mist opens: the real summit
        if m > 0:
            a = photos.photo(s.sommet, int(W * 1.3))
            S = W / a.shape[1] * (1.06 + 0.03 * (x - 3) / 1.5)
            dy = -(1 - c) * 0.55 * H - 0.06 * H
            A = cv2.warpAffine(
                a, np.float32([[S, 0, (W - S * a.shape[1]) / 2], [0, S, dy]]), (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
            ).astype(np.float32)
            n = mist(0, W, H)[int(x * 9) % H :][:H]
            opening = np.clip((m * 1.9 - 0.55 + (0.62 - yy) * 0.9 - (n - 0.5) * 1.1) / 0.5, 0, 1)
            opening = (opening * opening * (3 - 2 * opening))[..., None]
            o = o * (1 - opening) + A * opening
        de = math.exp(-(((c - 0.38) / 0.24) ** 2))  # mist rushing by: speed
        if de > 0.03:
            for k, (vi, f) in enumerate(((5.5, 0.55), (9.0, 0.5))):
                n = np.roll(mist(k + 1, W, H), int(c * vi * H), 0)[:H]
                q = (np.clip((n - 0.50) / 0.26, 0, 1) * f * de)[..., None]
                o = o * (1 - q) + np.float32((250, 248, 246)) * (0.93 + 0.07 * k) * q
        o = np.clip(o, 0, 255).astype(np.uint8)
        h0 = int(H * 0.60)
        for i, n in enumerate(s.ns):
            I = photo_print(n, h0)
            X = (0.22, 0.5, 0.78)[i] * W
            sg = (-1, 1, -1)[i]
            t0 = 0.12 + 0.15 * i
            ground = 0.955 * H - h0 / 2 - (0.02 * H if i == 1 else 0)
            u = x - t0
            z = 0.0
            ang = 0.0
            if u < 0:
                continue
            if u < 0.30:
                z = 1.15 * (1 - (u / 0.30) ** 2)
                ang = sg * 9 * (1 - u / 0.30)  # it falls from the sky
            elif u < 0.70:
                q = (u - 0.30) / 0.40
                z = 0.13 * 4 * q * (1 - q)
                ang = -sg * 6 * math.sin(math.pi * q)
            elif u < 1.28:
                q = (u - 0.70) / 0.58
                z = 0.33 * 4 * q * (1 - q)
                ang = sg * 10 * math.sin(math.pi * q)
            start = 1.62 + 0.05 * i
            f = e((x - start) / 1.05)
            r = e((x - 3.92 - 0.05 * i) / 0.80) if i < 2 else 0.0  # the great flight up, then the fall
            cx, cy = X, ground - z * H
            if f > 0:
                hx, hy = (0.17, 0.5, 0.83)[i] * W, (0.60, 0.72, 0.60)[i] * H + math.sin(x * 1.7 + i * 2) * 0.018 * H
                k = math.sin(math.pi * min(1, (x - start) / 0.9)) * 0.22 * H
                cx, cy = X + (hx - X) * f, ground + (hy - ground) * f - k
                ang = sg * (4 + 5 * math.sin(x * 1.1 + i)) * f
            if r > 0:
                g = math.sin(math.pi * min(1, r))
                cx, cy = cx + (X + sg * 0.015 * W - cx) * r, cy + (ground + 0.035 * H - cy) * r - g * 0.16 * H
                ang = ang * (1 - r) + (-sg * 24 * g) + (7, -9, 12)[i] * r
            if i == 2 and x > 3.98:  # the third one stays up there on its own, then arrives late
                q = (x - 4.98) / 0.26
                w = (x - 3.98) / 0.5
                cy = cy + 0.035 * H * math.sin(w * 9) * min(1, w) - 1.5 * H * max(0.0, (x - 4.14) / 0.30) ** 2
                ang += 5 * math.sin(w * 13) * min(1, w)  # the other two rush down, this one leaves through the top
                if x > 4.5 and x < 4.98:
                    continue
                if x >= 4.98:
                    b_ = min(1.0, q)
                    cx = X
                    cy = ground + 0.035 * H - 1.35 * H * (1 - b_ * b_)
                    ang = 40 * (1 - b_) + 16
            if z < 0.5 and c < 0.02:
                a_ = np.zeros((H // 4, W // 4), np.float32)
                cv2.ellipse(
                    a_,
                    (int(cx / 4), int(0.965 * H / 4)),
                    (int(I.shape[1] / 8 * (1 + z)), max(1, int(H * 0.012 / 4 * (1 + z)))),
                    0,
                    0,
                    360,
                    0.5 / (1 + 5 * z),
                    -1,
                )
                o = (o * (1 - cv2.resize(cv2.GaussianBlur(a_, (0, 0), W / 700), (W, H))[..., None])).astype(np.uint8)
            o = place_print(o, I, cx, cy + shake * H, ang, 1.0, flou=v * H * 0.012 if r > 0 or f < 1 else 0)
        if 1.68 < x < 5.1:  # the altimeter
            al = e((x - 1.70) / 0.2) * (1 - e((x - 4.85) / 0.2))
            N = int(round(s.b + (s.h - s.b) * c))
            at_top = e((c - 0.985) / 0.012)
            tx = f"{N // 1000} {N % 1000:03d} m"
            o = poser(o, tx, 0.5, 0.055, 0.15, tuple(float(p * (1 - at_top) + q * at_top) for p, q in zip((255, 255, 255), (96, 208, 255))), al, "c")
        if x > 5.34:  # the watch (the next shot) falls straight onto the lens
            B = _figee(s.ap, False, W, H)
            q = e((x - 5.34) / 0.95)
            z = 0.05 + 0.95 * q
            b = int(H * 0.014)
            I = paste.with_border(B, b, (236, 241, 244))
            o = place_print(o, I, W * (0.5 + 0.02 * (1 - q)), H * (0.5 - 0.62 * (1 - q) ** 2), 200 * (1 - q) ** 1.6, z)
        return o


Sauts = Jumps


class Bridge:
    """The suspension bridge (suspension_bridge.py, transparent frames in work/3d/P_pont) in front of a real photo of a valley.

    The photo we leave jumps onto it, the last one of the line jumps onto the screen. fond: the photo of the valley; dossier: the folder of the frames.
    """

    nom_cle = "Pont"

    def __init__(s, fond, dossier="work/3d/P_pont"):
        s.fond, s.do = fond, dossier

    def base(s, W, H):
        return None

    def lier(s, a, m, b):
        """Called by the montage: a = the shot before, m = this one, b = the shot after."""
        s.av, s.ap = a, b

    def image(s, t, d, W, H, dessous=None):
        from atelier import project
        from atelier.terrain.flight import _figee, _scene
        from atelier.core.transitions import place_quad as quad

        S = _scene(project.D + "/work/scenes/P_pont.json")
        n = max(0.0, min(1.0, (t - 0.25) / (d - 0.5))) * S["N"]
        a = photos.photo(s.fond, int(W * 1.5))
        u = n / S["N"]
        z = W / a.shape[1] * 1.13
        bx, by = z * a.shape[1] - W, z * a.shape[0] - H
        o = cv2.warpAffine(a, np.float32([[z, 0, -bx * (0.15 + 0.7 * u)], [0, z, -by * 0.62]]), (W, H), flags=cv2.INTER_AREA)
        o = cv2.GaussianBlur(o, (0, 0), W / 1100).astype(np.float32)  # the valley, a touch blurrier than the bridge
        i = min(S["N"], int(n // 2) * 2)
        lit = lambda k: cv2.imread(f"{project.D}/{s.do}/i{min(S['N'], k):04d}.png", -1)
        P = lit(i).astype(np.float32)
        w = (n - i) / 2
        if w > 0.05 and i + 2 <= S["N"] and not s.do.startswith("work/t"):
            P = s.entre(i, w, lit)
        P = P if P.shape[1] == W else cv2.resize(P, (W, H), interpolation=cv2.INTER_AREA if P.shape[1] > W else cv2.INTER_CUBIC)
        A = np.clip(P[..., 3:] / 255, 0, 1)
        o = np.clip(o * (1 - A) + P[..., :3] * A, 0, 255).astype(np.uint8)
        pl = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        nA, nB = S["entree"], S["sortie"]
        c = lambda k: np.float32(S[k]) * (W, H)

        def shrunk(I, C):  # shrunk before it is laid down: no aliasing when it is small
            l = float(np.linalg.norm(C[1] - C[0]))
            while I.shape[1] > 1.6 * l and I.shape[1] > 200:
                I = cv2.resize(I, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
            return I

        if n <= nA:
            q = e(n / nA)
            C = pl * (1 - q) + c("coinsA") * q
            C[:, 1] -= math.sin(math.pi * q) * H * 0.10
            o = quad(o, shrunk(_figee(s.av, True, W, H), C), C.astype(np.float32), ombre=0.35 * min(1, q * 4))
        if n > nB:
            q = e((n - nB) / (S["N"] - nB - 4))
            th = -14 * math.sin(math.pi * q) * math.pi / 180
            C = c("coinsB") * (1 - q) + pl * q
            m = C.mean(0)
            C = (C - m) @ np.float32([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]]) + m
            o = quad(o, shrunk(_figee(s.ap, False, W, H), C), C.astype(np.float32), ombre=0.35 * min(1, (1 - q) * 4))
        return o

    def entre(s, i, w, lit):
        """In-between frame: motion computed between two rendered frames (i and i + 2), w of the way; lit(k) reads frame k."""
        if getattr(s, "_k", None) != i:
            a, b = lit(i), lit(i + 2)
            g = lambda x: cv2.cvtColor((x[..., :3] * (x[..., 3:] / 255.0) + 128 * (1 - x[..., 3:] / 255.0)).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            D = cv2.DISOpticalFlow_create(1)
            s._k, s._a, s._b, s._f, s._g = i, a.astype(np.float32), b.astype(np.float32), D.calc(g(a), g(b), None), D.calc(g(b), g(a), None)
        h, l = s._f.shape[:2]
        x, y = np.meshgrid(np.arange(l, dtype=np.float32), np.arange(h, dtype=np.float32))
        pm = lambda q: np.dstack([q[..., :3] * q[..., 3:] / 255, q[..., 3]])
        A = cv2.remap(pm(s._a), x - s._f[..., 0] * w, y - s._f[..., 1] * w, 1)
        B = cv2.remap(pm(s._b), x - s._g[..., 0] * (1 - w), y - s._g[..., 1] * (1 - w), 1)
        R = A * (1 - w) + B * w
        al = np.maximum(R[..., 3:], 1e-3)
        return np.dstack([np.clip(R[..., :3] * 255 / al, 0, 255), R[..., 3]])


Pont = Bridge
