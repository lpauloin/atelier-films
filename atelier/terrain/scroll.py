"""The full-screen photo is in fact laid on a prayer wheel: we pull back, it rolls up; we dive into another one, which unrolls.

A library for montages (not a tool to run): the view `Scroll(scene)` and the transition `Align()`.

The scenario of a scene (work/scenes/<name>.json, computed by blender/architecture/temple_realistic.py) holds:
  "camera"    one key per frame [frame, x, y, z, target x, y, z, focal length]
  "feuilles"  [entry, exit]; each one {"axe": [x, y], "z": centre, "R": radius, "l": width, "phi": [angle per frame]} or null
  "sur"       [frame, duration]: the last image of the next flight covers the end
The rendered frames are in visuels/suites/<name> (see `atelier sequences`).

French names (`Rouleau`, `Cale`, `feuille`, `poser`) are kept as aliases for existing montages.
"""

import math

import numpy as np

from atelier.terrain.flight import Flight, _figee, _scene, eye

Trajet, oeil = Flight, eye  # former names
MATCHING_POINTS = 80  # below this, the alignment of the photo on the 3D view is not reliable


def ss(x):
    """Ease smoothly from 0 to 1 as x goes from 0 to 1 (no jolt at either end), clamped outside."""
    u = min(1.0, max(0.0, x))
    return u * u * u * (u * (6 * u - 15) + 10)


def sheet(q, p, phi, c, W, H):
    """For every pixel of camera q: where it falls on a sheet tangent to the wheel p at angle phi -> (U, V, valid).

    c = 0: the sheet is flat; c = 1: it is rolled on the radius R."""
    o, f, r, u, k = eye(q)
    R = p["R"]
    rho = R / max(c, 2e-4)
    e = np.array([math.cos(phi), math.sin(phi)])
    T = np.array(p["axe"]) + R * e
    A = T - rho * e
    X = ((np.arange(W) + 0.5) / W - 0.5)[None] / k
    Y = (-((np.arange(H) + 0.5) / H - 0.5) * H / W)[:, None] / k
    dx = f[0] + X * r[0] + Y * u[0]
    dy = f[1] + X * r[1] + Y * u[1]
    dz = f[2] + X * r[2] + Y * u[2]
    v = T - o[:2]
    n_ = dx * e[0] + dy * e[1]
    ox, oy = o[0] - A[0], o[1] - A[1]
    a = dx * dx + dy * dy
    b = ox * dx + oy * dy
    cc = (-v @ e) * (2 * rho + (-v @ e)) + (v @ np.array([-e[1], e[0]])) ** 2
    D = b * b - a * cc
    ok = D > 0
    t = cc / np.where(
        np.abs(-b + np.sqrt(np.maximum(D, 0))) < 1e-12, 1e-12, -b + np.sqrt(np.maximum(D, 0))
    )  # first hit; a form that stays stable even when the sheet is almost flat
    px = o[0] + t * dx - T[0]
    py = o[1] + t * dy - T[1]
    s = px * -e[1] + py * e[0]
    g = px * e[0] + py * e[1]
    ang = np.arctan2(s, rho + g)
    U = ang * rho / p["l"] + 0.5
    V = 0.5 - (o[2] + t * dz - p["z"]) / (p["l"] * 9 / 16)
    return np.float32(U), np.float32(V), ok & (t > 0) & (n_ < 0) & (np.abs(ang) < 1.5)


feuille = sheet


def lay(o, I, U, V, ok, larg, al, bord):
    """Return the image o with the photo I laid at the coordinates (U, V): light border, resolution matched to the distance.

    larg: width of the photo on screen (fraction of the image); al: opacity; bord: strength of the border (0-1)."""
    import cv2

    H, W = o.shape[:2]
    b = 0.010
    ei = np.minimum(np.minimum(U, 1 - U), np.minimum(V, 1 - V) * 9 / 16)
    ei = np.where(ok, ei, -1).astype(np.float32)
    ma = ei > -b * 1.5
    if not ma.any() or al <= 0:
        return o
    J = I
    px = larg * W
    while px * 2 < J.shape[1] and J.shape[1] > 160:
        J = cv2.resize(J, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    f = cv2.remap(J, U * J.shape[1] - 0.5, V * J.shape[0] - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    ec = 1.2 / px
    i_ = 1 - (1 - np.clip(ei / ec + 0.5, 0, 1)) * bord
    f = f * i_[..., None] + np.float32((214, 226, 234)) * (1 - i_[..., None])
    a = np.clip((ei + b * bord) / ec + 0.5 + (1 - bord), 0, 1) * ok * al
    return np.clip(o * (1 - a[..., None]) + f * a[..., None], 0, 255).astype(np.uint8)


poser = lay


class Scroll(Flight):
    """View: the flight `scene` around the prayer wheels, the previous photo rolled on one, the next photo on the other."""

    def scenario(s):
        """Return the scenario of the scene: camera frame by frame, sheets, final cover."""
        from atelier import project

        return _scene(project.D + f"/work/scenes/{s.nom}.json")

    def image(s, t, d, W, H, dessous=None):
        """Return the image of the shot at second t out of d: the rendered frame, then the neighbouring photos rolled on their wheel."""
        S = s.scenario()
        N = len(S["camera"]) - 1
        n = float(round(min(1.0, max(0.0, (t - 0.25) / (d - 0.5))) * N))
        o = s.fond(n / 30, W, H)  # one frame of the film = one rendered frame, nothing in between
        i = min(N - 1, int(n))
        fr = n - i
        K = S["camera"]
        q = np.array(K[i][1:]) * (1 - fr) + np.array(K[i + 1][1:]) * fr
        for j, p in enumerate(S["feuilles"]):
            if not p:
                continue
            phi = p["phi"][i] * (1 - fr) + p["phi"][i + 1] * fr
            e = np.array([math.cos(phi), math.sin(phi)])
            T = np.r_[np.array(p["axe"]) + p["R"] * e, p["z"]]
            o_, f, r, u, k = eye(q)
            di = (T - o_) @ f
            loin = np.linalg.norm(T - o_)
            if di <= 0 or (n > N / 2) != bool(j):
                continue
            g = p["l"] * k / loin
            al = ss((g - 0.34) / 0.20)
            v = s.av if j == 0 else s.ap
            if al <= 0 or v is None:
                continue
            c = 1 - ss((g - 0.52) / 0.42)
            U, V, ok = sheet(q, p, phi, c, W, H)
            o = lay(o, _figee(v, j == 0, W, H), U, V, ok, g, al, ss((0.985 - g) / 0.05))
        if S.get("sur") and s.ap is not None:
            import cv2

            a = ss((n - S["sur"][0]) / S["sur"][1])
            if a > 0:
                B = s.ap.vue.image(0.25, s.ap.t1 - s.ap.t0 + 0.5, W, H)
                o = cv2.addWeighted(B, a, o, 1 - a, 0)
        return o


Rouleau = Scroll


class Align:
    """Transition: the same mountain as a photo and in 3D; one slides exactly onto the other, with no double image."""

    def __init__(s):
        s.m = {}

    def __call__(s, pa, pb, A, B, t, e, W, H):
        """Return the image of the transition at progress e (0 to 1) between the images A and B of the shots pa and pb."""
        import cv2

        if W not in s.m:  # always aligned at 1280: in 4K the enlarged 3D view no longer has enough matching points
            I = None
            p_ = lambda x: cv2.resize(x, (1280, 720), interpolation=cv2.INTER_AREA)
            I = p_(_figee(pa, True, W, H))
            J = p_(_figee(pb, False, W, H))
            o = cv2.SIFT_create(5000)
            g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
            ka, da = o.detectAndCompute(g(I), None)
            kb, db = o.detectAndCompute(g(J), None)
            m = [a for a, b in cv2.BFMatcher().knnMatch(da, db, k=2) if a.distance < 0.75 * b.distance]
            M, k = cv2.findHomography(np.float32([ka[a.queryIdx].pt for a in m]), np.float32([kb[a.trainIdx].pt for a in m]), cv2.RANSAC, 4)
            if M is None or k.sum() <= MATCHING_POINTS:
                raise SystemExit(
                    f"Align transition: the photo and the 3D view do not have enough matching points ({0 if k is None else int(k.sum())}, more than {MATCHING_POINTS} are needed); choose a 3D view closer to the photo"
                )
            Z = np.diag([W / 1280, H / 720, 1.0])
            s.m[W] = Z @ M @ np.linalg.inv(Z)
        M = s.m[W]
        x = ss(e)
        C = np.float32([[0, 0], [W, 0], [W, H], [0, H]]).reshape(-1, 1, 2)
        D = cv2.perspectiveTransform(C, M)
        P = cv2.getPerspectiveTransform(C, np.float32(C * (1 - x) + D * x))
        Q = P @ np.linalg.inv(M)
        un = np.full((H, W), 255, np.uint8)
        a = cv2.warpPerspective(A, P, (W, H), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        b = cv2.warpPerspective(B, Q, (W, H), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        f = W / 60
        mou = lambda R: np.clip(
            cv2.distanceTransform(
                cv2.copyMakeBorder(cv2.warpPerspective(un, R, (W, H), flags=cv2.INTER_NEAREST), 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 3
            )[1:-1, 1:-1]
            / f,
            0,
            1,
        )
        ma, mb = mou(P), mou(Q)
        w = ss((e - 0.25) / 0.5)
        wa = (1 - w) * (0.001 + ma)
        wb = w * (0.001 + mb)
        wa += (1 - mb) * ma * (w < 1) * 0
        return np.clip((a * wa[..., None] + b * wb[..., None]) / (wa + wb)[..., None], 0, 255).astype(np.uint8)


Cale = Align
