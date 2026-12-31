"""A route map drawn on tinted paper with soft relief: the camera follows the dotted line from stop to stop.

The map of a trip told stop by stop: shaded relief made from a few mountains, rivers, cities, names written straight
on the paper, small ink sketches, and at each stop a print pinned beside its dot. The camera starts from the whole
map, then glides through the views given (`map_camera.glide`), closer where the stops are close together.

Everything that belongs to a look comes from the theme that subclasses `FriendsMap`:

    glyphs(text, font, size)        the mask (uint8) of a name
    print_of(photo, height)         the bordered print pinned at a stop
    label(o, tr, fr, t, left, …)    the plate with the title of the map, laid last (None: no plate)
    remember(key, make, size)       the memory of the theme, where the background and the names are kept
    the colours RED, TEAL, CREAM, BROWN, WHITE and the tints of the relief

Shared map code used: `map_camera.glide` and `clamp_centre`, `projection.View.matrix`, `shading.tint`,
`map_labels.halo` and `beside`, `markers.dot`. The projection (a plain stretch of the frame `bounds` over twice the
screen, in single precision), the relief (Gaussian mountains shaded against the 99.5th percentile of the slopes) and the
dotted line (a whole number of dashes per leg) are this map's own: the shared ones do not give the same pixels.
"""

import math

import cv2
import numpy as np

from atelier.compose import paste
from atelier.core import engine
from atelier.core.engine import smooth, ease_out
from atelier.maps import map_camera, map_labels, markers, shading
from atelier.maps.projection import View

_MEMORY = {}


def remember(key, make, size=10):
    """make() computed once per key, the `size` most recently used results being kept."""
    if key in _MEMORY:
        _MEMORY[key] = _MEMORY.pop(key)
        return _MEMORY[key]
    v = make()
    _MEMORY[key] = v
    while len(_MEMORY) > size:
        _MEMORY.pop(next(iter(_MEMORY)))
    return v


def write_name(o, text, x, y, T, side="d", a=1.0, colour=(40, 52, 78), font="bask", halo=(214, 236, 246), glyphs=None, remember=remember):
    """A name written straight on the map `o`: dark letters `colour` on a light `halo`, T pixels high, opacity a.

    (x, y) in pixels is the point named; cote: d (name to its right), g (to its left), h (above, centred), b (below, centred).
    glyphs(text, font, size) gives the mask of the letters.
    """
    if a <= 0:
        return
    H, W = o.shape[:2]
    g = glyphs(text, font, int(T))
    p = int(T * 0.22) + 2

    def make():
        gg = cv2.copyMakeBorder(g, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        return gg, map_labels.halo(gg, 2 * int(T * 0.13) + 3, T * 0.05, ellipse=True)

    gg, hl = remember(("name", text, int(T), font), make, 60)
    h, w = gg.shape
    X = int(map_labels.beside(x, w, side, T * 0.35))
    Y = int(y - h / 2) if side in "dg" else int(y - T * 0.3 - h) if side == "h" else int(y + T * 0.3)
    xa, xb, ya, yb = max(0, X), min(W, X + w), max(0, Y), min(H, Y + h)
    if xb <= xa or yb <= ya:
        return
    r = o[ya:yb, xa:xb].astype(np.float32)
    k1 = hl[ya - Y : yb - Y, xa - X : xb - X].astype(np.float32)[..., None] / 255 * 0.92 * a
    k2 = gg[ya - Y : yb - Y, xa - X : xb - X].astype(np.float32)[..., None] / 255 * a
    r = r * (1 - k1) + np.array(halo, np.float32) * k1
    r = r * (1 - k2) + np.array(colour, np.float32) * k2
    o[ya:yb, xa:xb] = np.clip(r, 0, 255).astype(np.uint8)


def sketch(o, kind, x, y, u, ink=(40, 52, 78), red=(38, 26, 200), cream=(214, 236, 246), teal=(146, 132, 8)):
    """A small ink drawing on the map, its foot at (x, y), u pixels high: "cheminees" (three rock chimneys with their caps) or "balloon" (a striped hot-air balloon)."""
    e = max(1, int(u * 0.06))
    P = lambda pts: np.int32([[x + a * u, y + b * u] for a, b in pts])  # noqa: E731
    if kind == "chimneys":
        for dx, k in ((-0.75, 0.75), (0.7, 0.62), (0.0, 1.0)):
            c = P([(dx - 0.30 * k, 0), (dx - 0.10 * k, -1.25 * k), (dx + 0.10 * k, -1.25 * k), (dx + 0.30 * k, 0)])
            cv2.fillPoly(o, [c], (206, 226, 240), cv2.LINE_AA)
            cv2.polylines(o, [c], True, ink, e, cv2.LINE_AA)
            h = P([(dx - 0.22 * k, -1.20 * k), (dx, -1.62 * k), (dx + 0.22 * k, -1.20 * k)])
            cv2.fillPoly(o, [h], (96, 120, 150), cv2.LINE_AA)
            cv2.polylines(o, [h], True, ink, e, cv2.LINE_AA)
            cv2.rectangle(o, tuple(P([(dx - 0.05 * k, -0.30 * k)])[0]), tuple(P([(dx + 0.05 * k, -0.02 * k)])[0]), ink, -1)
    elif kind == "balloon":
        c = (int(x), int(y - u * 0.9))
        ax = (int(u * 0.55), int(u * 0.68))
        cv2.ellipse(o, c, ax, 0, 0, 360, red, -1, cv2.LINE_AA)
        cv2.ellipse(o, c, (int(u * 0.34), ax[1]), 0, 0, 360, cream, -1, cv2.LINE_AA)
        cv2.ellipse(o, c, (int(u * 0.13), ax[1]), 0, 0, 360, teal, -1, cv2.LINE_AA)
        cv2.ellipse(o, c, ax, 0, 0, 360, ink, e, cv2.LINE_AA)
        cv2.line(o, (int(x - u * 0.28), int(y - u * 0.32)), (int(x - u * 0.10), int(y)), ink, e, cv2.LINE_AA)
        cv2.line(o, (int(x + u * 0.28), int(y - u * 0.32)), (int(x + u * 0.10), int(y)), ink, e, cv2.LINE_AA)
        cv2.rectangle(o, (int(x - u * 0.12), int(y)), (int(x + u * 0.12), int(y + u * 0.2)), ink, -1)


def paper_relief(W, H, frame, mounts, project, tints):
    """The background, 2W x 2H: paper tinted by altitude (`tints` = [(height, BGR)]) and shaded, the mountains being Gaussian bumps.

    frame = (lat0, lat1, lon0, lon1); mounts = [(name, (lat, lon), height, width in degrees)]; project(lat, lon) -> pixels.
    """
    w, h = 2 * W, 2 * H
    la0, la1, lo0, lo1 = frame
    deg = h / (la1 - la0)
    rng = np.random.default_rng(4)
    br = sum(
        cv2.resize(rng.random((h // k + 2, w // k + 2), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * a
        for k, a in ((int(deg * 0.20), 0.5), (int(deg * 0.07), 0.3), (int(deg * 0.025) + 2, 0.2))
    )
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    z = 0.035 * br
    for _, (la, lo), ht, lg in mounts:
        c = project(la, lo)
        z = z + ht * np.exp(-(((x - c[0]) / (lg * deg * 0.80)) ** 2 + ((y - c[1]) / (lg * deg)) ** 2)) * (0.75 + 0.5 * br)
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=5)
    gg = gx + gy
    om = np.clip(1 - gg / float(np.percentile(np.abs(gg), 99.5)) * 0.30, 0.74, 1.16)  # the light is set against the steepest slopes of THIS map
    o = shading.tint(z, [n[0] for n in tints], [n[1] for n in tints])
    o *= om[..., None]
    g = (cv2.resize(rng.random((h // 2, w // 2), dtype=np.float32), (w, h)) - 0.5) * 10
    return np.clip(o + g[..., None], 0, 255).astype(np.uint8)


class FriendsMap:
    """Route map on paper: the camera starts from the whole map, slowly follows the dotted line and moves closer where the stops are close together.

    stages   [(name, (lat, lon), side of the name, zoom, print or None, (dx, dy) of the print in screen heights)]
    mounts    [(name or None, (lat, lon), height, width in degrees)]
    rivers  [(name or None, [(lat, lon), …])]
    labels [(text, (lat, lon), size, colour)]: large names written under everything
    views     [(stop, (lat, lon), zoom)]: the fixed views the camera glides through as the line reaches each stop (zoom 1 = the
             whole map); one view: the camera settles there; none: it stays on the whole map
    decor    [(kind, (lat, lon), size, stop)]: a sketch (see `sketch`) that appears when the line reaches `stop` (0: at once)
    cities   [(name, (lat, lon), side)]: cities off the route
    bounds   (lat0, lat1, lon0, lon1): the frame of the whole map
    tr, fr   the title of the map, given to `label`; step = seconds per beat; intro, fin = beats before the line starts and after it ends
    """

    RED, TEAL, CREAM, BROWN, WHITE = (38, 26, 200), (146, 132, 8), (214, 236, 246), (40, 52, 78), (250, 250, 250)
    TINTS = [(0.0, (204, 229, 240)), (0.08, (198, 225, 237)), (0.35, (176, 208, 226)), (0.7, (156, 190, 212)), (1.0, (180, 206, 224)), (1.3, (240, 246, 250))]
    RIVER = ((160, 130, 80), (220, 190, 140), (140, 96, 30))  # bank, water, name
    CITY = ((120, 140, 160), (96, 116, 140))  # dot, name
    TURNS = (3, -4, 2, -2, 4)  # degrees, the prints one after the other
    fonts = ("bask", "ital")  # stops, everything else
    remember = staticmethod(remember)
    glyphs = None
    print_of = None
    label = None

    def __init__(
        s,
        stages,
        mounts=(),
        rivers=(),
        labels=(),
        views=(),
        decor=(),
        cities=(),
        bounds=(38.00, 38.86, 33.62, 35.52),
        tr=None,
        fr=None,
        step=0.6,
        intro=3,
        end=3,
    ):
        s.views = views
        s.decor = decor
        s.cities = cities
        s.e, s.mounts, s.rivers, s.labels, s.bounds, s.tr, s.fr, s.step, s.intro, s.end = stages, mounts, rivers, labels, bounds, tr, fr, step, intro, end

    def T(s, la, lo, W, H):
        """(lat, lon) -> pixels of the background (2W x 2H), single precision"""
        la0, la1, lo0, lo1 = s.bounds
        return np.array([(lo - lo0) / (lo1 - lo0) * 2 * W, (la1 - la) / (la1 - la0) * 2 * H], np.float32)

    def _key(s, W, H):
        """what the background depends on: the frame and the mountains (not their names)"""
        return ("map", W, H, tuple(s.bounds), tuple((tuple(p), ht, lg) for _, p, ht, lg in s.mounts))

    def _prep(s, W, H):
        return s.remember(s._key(W, H), lambda: paper_relief(W, H, s.bounds, s.mounts, lambda la, lo: s.T(la, lo, W, H), s.TINTS), 12)

    def _arrival(s, j, n, t0, t1):
        """moment when the line reaches stage j"""
        a, b = 0.0, 1.0
        for _ in range(24):
            m = (a + b) / 2
            if engine._ease_in_out(m) * (n - 1) < j - 0.02:
                a = m
            else:
                b = m
        return t0 + (t1 - t0) * b

    def _name(s, o, text, x, y, T, side="d", a=1.0, colour=None, font=None):
        write_name(o, text, x, y, T, side, a, colour or s.BROWN, font or s.fonts[0], s.CREAM, s.glyphs, s.remember)

    def _camera(s, p, W, H):
        """centre (pixels of the background) and zoom of the views, when the line is at stop p"""
        K = [(k[0], s.T(k[1][0], k[1][1], W, H), k[2]) for k in s.views]
        if not K:
            return np.array([W, H], np.float32), 1.0  # no view given: the whole map
        if len(K) == 1:
            return K[0][1], K[0][2]
        return map_camera.glide(K, p, smooth)

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        base = s._prep(W, H)
        tb = max(0.0, t - 0.25)
        n = len(s.e)
        t0 = s.intro * s.step
        t1 = max(t0 + 1.0, d - 0.5 - s.end * s.step)
        p = min(1.0, max(0.0, (tb - t0) / (t1 - t0)))
        p = engine._ease_in_out(p) * (n - 1)  # progress of the line, in stages
        P_ = np.array([s.T(e[1][0], e[1][1], W, H) for e in s.e])

        def pos(q):
            q = min(n - 1 - 1e-6, max(0.0, q))
            i = int(q)
            return P_[i] + (P_[i + 1] - P_[i]) * (q - i)

        c, zz = s._camera(p, W, H)
        ke = smooth((tb - t0 * 0.45) / (t0 * 0.9))  # the shot opens on the whole map
        overview = np.array([W, H], np.float32)
        c = overview + (c - overview) * ke
        z = math.exp(math.log(zz) * ke)
        c[0], c[1] = map_camera.clamp_centre(c[0], c[1], z / 2, 2 * W, 2 * H, W, H)
        M = View(c, z / 2, W, H).matrix()
        V = lambda q: np.asarray(q, np.float32) * (z / 2) + (W / 2 - c[0] * z / 2, H / 2 - c[1] * z / 2)  # noqa: E731
        o = cv2.warpAffine(base, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for _, pts in s.rivers:
            Pf = np.int32([V(s.T(a, b, W, H)) for a, b in pts])
            cv2.polylines(o, [Pf], False, s.RIVER[0], max(3, int(H * 0.0075)), cv2.LINE_AA)
            cv2.polylines(o, [Pf], False, s.RIVER[1], max(2, int(H * 0.0042)), cv2.LINE_AA)
        for text, (la, lo), T, colour in s.labels:
            q = V(s.T(la, lo, W, H))
            s._name(o, text, q[0], q[1], H * T * (0.75 + 0.25 * z / 3), "h", 0.85, colour, s.fonts[1])
        for mount_name, (la, lo), _, _ in s.mounts:
            if mount_name:
                q = V(s.T(la, lo, W, H))
                cv2.drawMarker(o, (int(q[0]), int(q[1])), s.BROWN, cv2.MARKER_TRIANGLE_UP, int(H * 0.022), max(2, H // 300), cv2.LINE_AA)
                s._name(o, mount_name, q[0], q[1] + H * 0.012, H * 0.036, "b", 1.0, s.BROWN, s.fonts[1])
        for river_name, pts in s.rivers:
            if river_name:
                q = V(s.T(*pts[len(pts) // 2], W, H))
                s._name(o, river_name, q[0], q[1] - H * 0.008, H * 0.034, "h", 1.0, s.RIVER[2], s.fonts[1])
        for city_name, (la, lo), side in s.cities:
            q = V(s.T(la, lo, W, H))
            markers.dot(o, q, max(2, int(H * 0.005)), s.CITY[0])
            s._name(o, city_name, q[0], q[1], H * 0.034, side, 0.9, s.CITY[1], s.fonts[1])
        for kind, (la, lo), ta, et in s.decor:
            ee = ease_out((tb - (s._arrival(et, n, t0, t1) if et > 0 else 0.0) + 0.5) / 0.4, 3)
            if ee > 0:
                q = V(s.T(la, lo, W, H))
                sketch(o, kind, q[0], q[1], H * 0.055 * ta * (z / 3.0) ** 0.5 * (0.4 + 0.6 * ee), s.BROWN, s.RED, s.CREAM, s.TEAL)
        i = int(min(n - 1 - 1e-6, p))
        L = [V(x) for x in P_[: i + 1]] + [V(pos(p))]
        for a, b in zip(L[:-1], L[1:]):  # dotted red line: a whole number of dashes per leg
            lg = float(np.hypot(*(b - a)))
            k = max(1, int(lg / (H * 0.022)))
            for j in range(k):
                u0, u1 = j / k, (j + 0.62) / k
                cv2.line(o, tuple(np.int32(a + (b - a) * u0)), tuple(np.int32(a + (b - a) * u1)), s.RED, max(3, int(H * 0.0075)), cv2.LINE_AA)
        for j, e in enumerate(s.e):  # pinned prints (under the names)
            if len(e) > 4 and e[4] and p >= j - 0.02:
                ee = ease_out((tb - s._arrival(j, n, t0, t1)) / 0.45, 3)
                a = s.remember(("album", e[4], int(H * 0.21)), lambda: s.print_of(e[4], int(H * 0.21)), 14)
                h, w = a.shape[:2]
                q = V(P_[j]) + np.array(e[5], np.float32) * H
                Mt = cv2.getRotationMatrix2D((w / 2, h / 2), s.TURNS[j % 5] + (1 - ee) * 10, 0.5 + 0.5 * ee)
                Mt[0, 2] += q[0] - w / 2
                Mt[1, 2] += q[1] - h / 2
                pt = V(P_[j])
                cv2.line(o, (int(pt[0]), int(pt[1])), (int(q[0]), int(q[1])), s.BROWN, max(1, H // 400), cv2.LINE_AA)
                paste.paste_print(o, a, Mt, (H * 0.005, H * 0.009), H * 0.008, 0.45 * ee, min(1.0, ee * 1.5))
        for j, e in enumerate(s.e):
            q = V(P_[j])
            at = p >= j - 0.02
            r = int(H * (0.011 if at else 0.007))
            cv2.circle(o, (int(q[0]), int(q[1])), r, s.WHITE, -1, cv2.LINE_AA)
            cv2.circle(o, (int(q[0]), int(q[1])), r, s.RED if at else s.BROWN, max(2, int(H * 0.004)), cv2.LINE_AA)
            if at:
                s._name(o, e[0], q[0], q[1], H * 0.046, e[2], min(1.0, max(0.0, tb - s._arrival(j, n, t0, t1) + 0.1) / 0.3))
        return s.label(o, s.tr, s.fr, tb - 0.2, t0 * 1.6 - tb, x=0.045, y=0.07, T=0.070) if s.label else o
