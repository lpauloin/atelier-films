"""Transitions made by the camera itself: whip pans, a zoom through the image, a spin, a glare of sun, a rush to a point, a glide between two framings.

    whip(A, B, e, vertical, sign)              whip pan along an axis of the frame, the two images side by side
    whip_along(A, B, e, angle, length)         whip pan in any direction, the blur computed along the move
    zoom_through(A, B, e)                      the camera goes through A, which dissolves into B
    push_in(A, B, e, x, y, X, Y, …)            the camera rushes to a point of A and comes out on B around another point
    match_landmarks(A, B, e, pA, pB)           the camera advances until two landmarks of A lie on the same two of B
    sun_glare(A, B, e), spin(A, B, e)          a dissolve under a warm glare; a turn of the wheel
    reframe(a, b, A, B, t, e, W, H)            the SAME photo framed differently on both sides: one framing glides to the other

`reframe` measures the two shots once and is given to a shot as it is (`P(view, beats, camera_moves.reframe, 1.0)`); the
others take their settings through `wipes.bind`.
"""

import math

import cv2
import numpy as np

from atelier.compose.easing import step_between
from atelier.core import engine
from atelier.core.engine import smooth, ease_out


def whip(A, B, e, vertical=False, sign=1):
    """Whip of the camera with motion blur: A leaves and B follows it in, sideways or (vertical=True) up and down; sign = -1: the other way."""
    H, W = A.shape[:2]
    x = 0.5 - 0.5 * math.cos(math.pi * e)
    x = x**1.15
    v = math.sin(math.pi * e)
    n = H if vertical else W
    k = int(round(x * n))
    A, B = engine.motion_blur(A, v * n * 0.05, vertical), engine.motion_blur(B, v * n * 0.05, vertical)
    o = np.empty_like(A)
    if vertical:
        if sign > 0:
            o[: H - k], o[H - k :] = A[k:], B[:k]
        else:
            o[k:], o[:k] = A[: H - k], B[H - k :]
    else:
        if sign > 0:
            o[:, : W - k], o[:, W - k :] = A[:, k:], B[:, :k]
        else:
            o[:, k:], o[:, :k] = A[:, : W - k], B[:, W - k :]
    return o


def zoom_through(A, B, e):
    """The camera goes through A, which dissolves into B arriving from slightly too close."""
    x = smooth(e)
    return cv2.addWeighted(
        engine.zoomed(A, 1 + 0.55 * x**1.6), 1 - smooth((e - 0.25) / 0.5), engine.zoomed(B, 1.18 - 0.18 * ease_out(e, 3)), smooth((e - 0.25) / 0.5), 0
    )


def sun_glare(A, B, e, colour=(90, 175, 255)):
    """A dissolve under a warm, soft glare that crosses the frame."""
    o = cv2.addWeighted(A, 1 - smooth(e), B, smooth(e), 0)
    return engine.glow(o, 0.15 + 0.7 * e, 0.25, 0.75 * math.sin(math.pi * e), colour, 1.0)


def spin(A, B, e, turn=150, push=1.6):
    """Spin of the wheel: A leaves turning and zooming in, B arrives finishing the turn; blurred at the cut.

    turn = degrees turned by each image at the cut (half of it, eased); push = extra zoom at the cut.
    """
    H, W = A.shape[:2]
    x = smooth(e)
    if e < 0.5:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), -turn * (x * 2) ** 2 * 0.5, 1 + push * x * 2 * x * 2)
        o = cv2.warpAffine(A, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        y = (1 - x) * 2
        M = cv2.getRotationMatrix2D((W / 2, H / 2), turn * y**2 * 0.5, 1 + push * y * y)
        o = cv2.warpAffine(B, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f = 1 - abs(2 * e - 1)
    return cv2.GaussianBlur(o, (0, 0), 1 + f * H / 90) if f > 0.05 else o


def _placed(o, cx, cy, z, X, Y, W, H, flags=cv2.INTER_LINEAR):
    """The image o scaled by z, its point (cx, cy) brought to (X, Y); the edge pixels are repeated outside."""
    return cv2.warpAffine(o, np.float32([[z, 0, X - cx * z], [0, z, Y - cy * z]]), (W, H), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def whip_along(A, B, e, angle=0.0, length=1.15):
    """Whip of the camera in any direction: A leaves and B arrives in the same sweep, blurred along the move.

    angle, in degrees: 0 = the camera goes to the right, 90 = down, 180 = left, -90 = up. length = the travel, in sizes of
    the frame. The blur is the mean of the frame at several instants of the move; the gap between two of them is filled
    along the direction, so that no streak shows.
    """
    H, W = A.shape[:2]
    c, s_ = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    travel = (abs(c) * W + abs(s_) * H) * length

    def pos(x):
        return travel * smooth(smooth(x))

    p, v = pos(e), abs(pos(min(1, e + 0.03)) - pos(max(0, e - 0.03))) / 0.06 * 0.045
    h, w = (H, W) if v < 12 else (H // 2, W // 2)
    q = w / W
    o = np.zeros((h, w, 3), np.float32)
    n = 1 if v < 6 else int(min(24, 5 + v / 40))
    Aq, Bq = (cv2.resize(x_, (w, h), interpolation=cv2.INTER_AREA) if q != 1 else x_ for x_ in (A, B))
    for k in range(n):
        x_ = p + (k / max(1, n - 1) - 0.5) * v if n > 1 else p
        i = cv2.warpAffine(Aq, np.float32([[1, 0, -c * x_ * q], [0, 1, -s_ * x_ * q]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        tx, ty = c * (travel - x_) * q, s_ * (travel - x_) * q
        cv2.warpAffine(Bq, np.float32([[1, 0, tx], [0, 1, ty]]), (w, h), dst=i, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        o += i
    o = o / n
    gap = v * q / max(1, n - 1)
    if n > 1 and gap > 1.2:  # the interval between two instants is filled along the move: no streaks
        l = int(math.ceil(gap)) | 1
        K = np.zeros((l + 2, l + 2), np.float32)
        m_ = (l + 1) / 2
        p0 = (int(round((m_ - c * l / 2) * 16)), int(round((m_ - s_ * l / 2) * 16)))
        p1 = (int(round((m_ + c * l / 2) * 16)), int(round((m_ + s_ * l / 2) * 16)))
        cv2.line(K, p0, p1, 1.0, 1, cv2.LINE_8, 4)
        K /= K.sum()
        o = cv2.filter2D(o, -1, K, borderType=cv2.BORDER_REFLECT_101)
    o = np.clip(o, 0, 255).astype(np.uint8)
    return cv2.resize(o, (W, H), interpolation=cv2.INTER_LINEAR) if q != 1 else o


def push_in(A, B, e, x=0.5, y=0.5, X=0.5, Y=0.5, direction=1, strength=1.0):
    """The camera rushes to the point (x, y) of A and comes out on B around its point (X, Y): one single rush, with a star-shaped blur.

    Points are fractions of the frame. B opens from the point, so that two faces are never seen one over the other, and
    each image always covers the screen: no stretched edge. direction = -1: the camera pulls back instead. strength scales
    the depth of the rush.
    """
    H, W = A.shape[:2]

    def g(u):
        return float(smooth(min(1.0, max(0.0, u))))

    l = math.log(2.6) * strength

    def pos(u):
        return l * g(u)

    v = abs(pos(e + 0.035) - pos(e - 0.035)) * 0.8
    n = int(np.clip(4 + v * 90, 1, 22)) if v > 0.004 else 1
    q = 1.0 if v < 0.03 else 0.5
    w, h = int(W * q), int(H * q)
    Aq, Bq = (cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA) if q != 1 else o for o in (A, B))
    gp = g(e / 0.72) if direction > 0 else g((e - 0.28) / 0.72)
    cx, cy = (x + (X - x) * gp) * w, (y + (Y - y) * gp) * h  # the image seen large is already almost in its place: no stretched edge

    def blurred(I, z0, ax, ay):
        z0 = max(z0, math.log(max(cx / ax, (w - cx) / (w - ax), cy / ay, (h - cy) / (h - ay), 1.0)) + (v / 2 if n > 1 else 0))  # always covers the screen
        o = np.zeros((h, w, 3), np.float32)
        for k in range(n):
            z = math.exp(z0 + (k / max(1, n - 1) - 0.5) * v * (n > 1))
            o += cv2.warpAffine(I, np.float32([[z, 0, cx - ax * z], [0, z, cy - ay * z]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return o / n

    p_ = pos(e) * direction
    k = np.clip((e - 0.30) / 0.40, 0, 1)
    ka, kb = (1.0, 0.15) if direction > 0 else (0.15, 1.0)  # the image seen from further than its frame hardly pulls back
    a = blurred(Aq, p_ * ka, x * w, y * h) if k < 1 else None
    b_ = blurred(Bq, (p_ - l * direction) * kb, X * w, Y * h) if k > 0 else None
    if a is None:
        o = b_
    elif b_ is None:
        o = a
    else:
        Yq, Xq = np.mgrid[0 : h // 4, 0 : w // 4].astype(np.float32)
        r = np.hypot(Xq * 4 - cx, Yq * 4 - cy) / w
        r = r if direction > 0 else 1.1 - r
        m = step_between(np.float32(k * 1.6) - r, 0, 0.5)
        m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        o = a * (1 - m) + b_ * m
    o = np.clip(o, 0, 255).astype(np.uint8)
    return cv2.resize(o, (W, H), interpolation=cv2.INTER_LINEAR) if q != 1 else o


def match_landmarks(A, B, e, pA, pB, crossfade=(0.34, 0.95)):
    """A and B show the same landscape from the same angle: the camera advances until two landmarks lie on each other, then only the matter changes.

    pA = [(x, y), (x, y)]: two landmarks in A, pB the same two in B, in fractions of the frame. crossfade = the part of
    the transition during which A dissolves into B.
    """
    H, W = A.shape[:2]
    a0, a1, b0, b1 = (np.float64([x * W, y * H]) for x, y in (*pA, *pB))
    z1 = np.hypot(*(b1 - b0)) / np.hypot(*(a1 - a0))
    u = float(smooth(min(1.0, e / 0.62)))
    z = math.exp(math.log(z1) * u)
    P = a0 * (1 - u) + b0 * u
    o = _placed(A, a0[0], a0[1], z, P[0], P[1], W, H, cv2.INTER_CUBIC)
    k = float(step_between(np.float32(e), *crossfade))
    return o if k <= 0 else cv2.addWeighted(o, 1 - k, B, k, 0)


_REFRAMED = {}


def reframe(a, b, A, B, t, e, W, H):
    """A and B show the same photo, framed differently: the gap is measured once, then the frame glides from one to the other without a double image.

    A transition to give to a shot as it is: it is called with the two shots (a, b), their frames (A, B), the time and
    the progress e. The first frames it sees are matched by their details (a move, a zoom, a turn, and what is left of
    perspective when one is a 3D render seen at an angle); both take the same light at every instant, so the edge of
    the frame never shows.
    """
    k = (id(a), id(b), W)
    if k not in _REFRAMED:
        p = [cv2.createCLAHE(5.0, (8, 8)).apply(cv2.cvtColor(cv2.resize(q, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)) for q in (A, B)]
        o = cv2.SIFT_create(2500)
        (ka, da), (kb, db) = (o.detectAndCompute(q, None) for q in p)
        found = da is not None and db is not None and len(da) > 1 and len(db) > 1
        m = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance] if found else []
        pa, pb = np.float32([ka[x.queryIdx].pt for x in m]), np.float32([kb[x.trainIdx].pt for x in m])
        M = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=3.0)[0] if len(m) >= 3 else None
        if M is None:  # nothing in common was found: the two framings are taken as one, and the glide is a plain dissolve
            M = np.float64([[1, 0, 0], [0, 1, 0]])
        g = W / 960
        M = np.vstack([M, [0, 0, 1]])
        R = np.eye(3)
        w, h = 960, 540
        Hh, ok = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0) if len(m) >= 4 else (None, None)
        if Hh is not None and ok.sum() >= 30:  # a slight rest of perspective: kept apart, absorbed during the glide
            co = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            R_ = np.linalg.inv(M) @ Hh
            c2 = cv2.perspectiveTransform(co[None], R_)[0]
            if np.abs(c2 - co).max() < 60:
                R = R_ / R_[2, 2]
        e_ = np.diag([g, g, 1.0])
        M, R = e_ @ M @ np.linalg.inv(e_), e_ @ R @ np.linalg.inv(e_)
        Hc = M @ R
        q = [cv2.resize(x_, (W // 4, H // 4), interpolation=cv2.INTER_AREA).astype(np.float32) for x_ in (A, B)]
        e_ = np.diag([0.25, 0.25, 1.0])
        Aq = cv2.warpPerspective(q[0], e_ @ Hc @ np.linalg.inv(e_), (W // 4, H // 4))
        z = cv2.warpPerspective(np.ones(q[0].shape[:2], np.float32), e_ @ Hc @ np.linalg.inv(e_), (W // 4, H // 4))
        z = cv2.erode((z > 0.99).astype(np.float32), np.ones((9, 9)), borderValue=0)[..., None]

        def fl(x_):
            return cv2.GaussianBlur(x_, (0, 0), W / 4 / 22)

        gz = np.maximum(fl(z), 1e-4)
        gz = gz if gz.ndim == 3 else gz[..., None]
        G = np.log((fl(q[1] * z) / gz + 5) / (fl(Aq * z) / gz + 5))
        ys, xs = np.nonzero(z[..., 0])
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        G = cv2.copyMakeBorder(G[y0 : y1 + 1, x0 : x1 + 1], y0, G.shape[0] - 1 - y1, x0, G.shape[1] - 1 - x1, cv2.BORDER_REPLICATE)
        _REFRAMED[k] = (M, R, cv2.resize(np.clip(G, -1.6, 1.6), (W, H), interpolation=cv2.INTER_LINEAR))
    M, R, G = _REFRAMED[k]
    u = float(smooth(e))
    s = math.log(math.hypot(M[0, 0], M[1, 0]))
    r = math.atan2(M[1, 0], M[0, 0])
    q = math.exp(s * u)
    c, d = math.cos(r * u) * q, math.sin(r * u) * q
    P = np.float64([W / 2, H / 2, 1])
    D = (M @ P)[:2] * u + P[:2] * (1 - u)
    T = np.float64([[c, -d, D[0] - c * P[0] + d * P[1]], [d, c, D[1] - d * P[0] - c * P[1]], [0, 0, 1]])
    co = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    Ru = np.float64(cv2.getPerspectiveTransform(co, (co + (cv2.perspectiveTransform(co[None], R)[0] - co) * u).astype(np.float32)))
    Na = T @ Ru
    Nb = Na @ np.linalg.inv(M @ R)

    def placed(x_, N, f_):
        return cv2.warpPerspective(x_, N, (W, H), flags=f_, borderMode=cv2.BORDER_REPLICATE)

    X, Y = (placed(z, N, cv2.INTER_CUBIC).astype(np.float32) for z, N in ((A, Na), (B, Nb)))
    G = placed(G, Nb, cv2.INTER_LINEAR)
    X = (X + 5) * np.exp(G * u) - 5
    Y = (Y + 5) * np.exp(-G * (1 - u)) - 5  # both take the same light at every instant
    z = np.zeros((H, W), np.float32)
    f = W // 90
    z[f : H - f, f : W - f] = 1
    z = cv2.GaussianBlur(z, (0, 0), f / 3)
    vb, va = (cv2.warpPerspective(z, N, (W, H), flags=cv2.INTER_LINEAR)[..., None] for N in (Nb, Na))
    end = float(np.clip((e - 0.8) / 0.2, 0, 1))
    start = float(np.clip(1 - e / 0.2, 0, 1))
    vb = vb + (1 - vb) * end
    va = va + (1 - va) * start
    p = (Y * u * vb + X * (1 - u) * va + (X + Y) * 5e-4) / (u * vb + (1 - u) * va + 1e-3)
    return np.clip(p, 0, 255).astype(np.uint8)
