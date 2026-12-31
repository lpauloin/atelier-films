"""The trail drawn over the flights, exactly where it lies in the terrain, and the camera that follows it.

A library for montages and scene scripts (not a tool to run). Gold = already walked, white dots = still to walk,
bright dot = where we are, names of the stages passed. Mist never hides the trail; a ridge does (the trail then
shows through faintly). Everything is in kilometres, in the frame of the current region
(atelier/terrain/region.py).

- `trace(which)`: the path — points, distance along it in km, stages. `which`: False = the way out on foot,
  True = the way back on foot, "route" or "route2" (any data folder whose name starts with "route") = a road;
- `draw(image, camera, s, stages, which)`: the path laid over a rendered frame;
- `follow(a, b, sa, sb, N)`: the keys of a camera that follows the walker, from one photo to the next;
- `road_ground`, `visible`, `project`, `shaded_preview`: altitude, occlusion by the terrain, projection, preview
  without Blender.

Reads, on demand and only once:
  data/<region>/trace.json, haut.npy, cadre.json     the trail and the elevation (made by `atelier elevation`)
  data/route*/route.json, haut.npy, cadre.json       the road and its elevation (`atelier road`, `atelier satellite`)
  data/route*/large.json                             the road widened to the scale of the bus (`atelier road_wide`)
  data/route/osrm_retour.json                        the itinerary of the way back (OSRM, © OpenStreetMap contributors)

Specific to the Nepal film: the "route2" path (trail Ghandruk -> Birethanti, then the road to Kathmandu), and the
displayed name of the base camp.

French names (`dessiner`, `suivre`, `solr`, `projeter`…) are kept as aliases for existing montages.
"""

import functools
import json
import os

import cv2
import numpy as np

from atelier import paths
from atelier.terrain import region
from atelier.terrain.flight import eye, ground

sol = ground  # former name, still imported from here by some scripts
oeil = eye

TRAIL_STEP = 0.04  # km between two points of the trail
ROAD_STEP = 0.1  # km between two points of a road
ABOVE_GROUND = 0.018  # km: the trail floats 18 m above the terrain, or the 20 m elevation model swallows it in places
ABOVE_ROAD = 0.05  # km: the same for the road, over a 50 m elevation model
ABOVE_ROADWAY = 0.010  # km: the line above the widened road
STAGE_NEAR_TRAIL = 0.5  # km: a stage farther than this from the path of the day is left out

# the way back of the Nepal film ("route2"): we leave the trail at Birethanti for the road
RETURN_START = ("Ghandruk", 2022)  # first stage of the path, and its altitude in metres
RETURN_END_OF_TRAIL = "Birethanti"
RETURN_ITINERARY = ("route", "osrm_retour.json")  # OSRM answer: Birethanti -> Kathmandu
DISPLAYED_NAMES = {"Annapurna Base Camp": "CAMP DE BASE"}  # text drawn in the film

GOLD = (70, 185, 255)  # the walked trail (blue, green, red)
LIGHT_GOLD = (150, 228, 255)  # its core, lighter
OR, CLAIR = GOLD, LIGHT_GOLD


def __getattr__(name):
    """`D`, the former name of the data folder of the massif: the folder of the current region."""
    if name == "D":
        return region.load().folder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_road(which):
    """Return True if `which` names a road (a data folder whose name starts with "route") and not the trail."""
    return str(which)[:5] == "route"


def _folder(name):
    return f"{paths.DATA}/{name}/"


def _read(path, tool=None, what=None):
    if not os.path.exists(path):
        raise region.missing(path, tool, what)
    return json.load(open(path))


def _smooth(P, columns, n, sigma):
    """the given columns of P filtered by a Gaussian of `sigma` points, over 2n+1 points"""
    g = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    g /= g.sum()
    return np.stack([np.convolve(np.pad(P[:, i], n, mode="edge"), g, "valid") for i in columns], 1)


def trace(retour=False, brut=False):
    """Return the path: (points (n, 3) in km, distance along the path of each point in km, {stage: (distance, altitude)}).

    `retour`: False = the way out on foot (one point every 40 m), True = the way back on foot, "route…" = a road (one
    point every 100 m). `brut`: the real course of the road, not its version widened for the bus (road_wide)."""
    return _trace(region.current(), paths.DATA, retour, bool(brut))


@functools.lru_cache(16)
def _trace(massif, data, which, raw):
    if is_road(which) and not raw and os.path.exists(_folder(which) + "large.json"):  # the widened road, at the scale of the bus
        _, q, L = _trace(massif, data, which, True)
        P = np.array(json.load(open(_folder(which) + "large.json"))["pts"])
        P[:, 2] += ABOVE_ROADWAY
        return P, q, L
    if which == "route2":
        return _nepal_way_back(massif, data)
    if is_road(which):
        T = _read(_folder(which) + "route.json", "route", "the course of the road")
        P = np.array(T["pts"]) / 1000
        q = np.arange(len(P)) * ROAD_STEP
        P = _smooth(P, range(3), 30, 2.5)
        P[:, 2] = [road_ground(x, y, which) + ABOVE_ROAD for x, y in P[:, :2]]
        return P, q, {k: tuple(v) for k, v in T["lieux"].items()}
    R = region.load(massif)
    T = _read(R.folder + "trace.json", f"elevation --region {R.name}", "the trail")
    days = R.days_of(which)
    P = np.array([p for j in T["jours"] if j["j"] in days for p in j["trace"]], float) / 1000
    P = P[np.r_[True, np.hypot(*np.diff(P[:, :2], axis=0).T) > 1e-4]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
    q = np.arange(0, s[-1], TRAIL_STEP)
    P = np.stack([np.interp(q, s, P[:, i]) for i in range(3)], 1)
    P[:, :2] = _smooth(P, (0, 1), 6, 2.0)
    P[:, 2] = [R.ground(x, y) + ABOVE_GROUND for x, y in P[:, :2]]
    L = {}
    for n, (x, y, z) in T["lieux"].items():
        d = np.hypot(P[:, 0] - x / 1000, P[:, 1] - y / 1000)
        i = int(d.argmin())
        if d[i] < STAGE_NEAR_TRAIL:
            L[n] = (q[i], z)
    return P, q, L


def _nepal_way_back(massif, data):
    """the way back of the Nepal film: the end of the trail (Ghandruk -> Birethanti), then the real road to Kathmandu"""
    Rr = region.load("route2")
    P1, S1, L1 = _trace(Rr.same_frame_as or massif, data, True, False)
    a = np.array(_read(_folder(RETURN_ITINERARY[0]) + RETURN_ITINERARY[1], what="OSRM itinerary of the way back")["routes"][0]["geometry"]["coordinates"])
    road = np.stack(Rr.km(a[:, 1], a[:, 0]), 1)
    i, j = int(np.searchsorted(S1, L1[RETURN_START[0]][0])), int(np.searchsorted(S1, L1[RETURN_END_OF_TRAIL][0]))
    Q = np.r_[P1[i:j, :2], road]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    k = np.r_[True, np.diff(s) > 1e-6]
    Q, s = Q[k], s[k]
    q = np.arange(0, s[-1], ROAD_STEP)
    P = np.stack([np.interp(q, s, Q[:, i]) for i in (0, 1)], 1)
    P = _smooth(P, (0, 1), 10, 2.5)
    P = np.c_[P, [road_ground(*v) + ABOVE_ROAD for v in P]]
    L = {RETURN_START[0]: (0.0, RETURN_START[1])}
    for n, (la, lo) in Rr.stages.items():
        x, y = Rr.km(np.array([la]), np.array([lo]))
        L[n] = (float(q[int(np.hypot(P[:, 0] - x[0], P[:, 1] - y[0]).argmin())]), 0)
    return P, q, L


def road_ground(x, y, reg="route"):
    """Return the altitude in km of the elevation of the road `reg` at the point (x, y) in km, interpolated."""
    h, p, x0, y1 = _h(reg)
    return float(cv2.remap(h, np.float32([[(x - x0) / p]]), np.float32([[(y1 - y) / p]]), 1)[0, 0])


solr = road_ground


def _h(reg=None):
    """Return (altitudes in km, step, x of the west edge, y of the north edge): the elevation of the road `reg`, or of the massif (one sample out of two)."""
    if not is_road(reg):
        return region.load().elevation_km(2)
    d = _folder(reg) if os.path.exists(_folder(reg) + "haut.npy") else _folder("route")  # a road without its own elevation uses that of "route"
    return region.elevation_km(d, 1, "satellite, then atelier road_wide")


def visible(o, P, n=110, marge=0.012, reg=None):
    """For each point of P: can it be seen from o, with no terrain in between? `marge`: tolerance in km (the path floats a little above the ground)."""
    h, p, x0, y1 = _h(reg)
    marge = 0.06 if is_road(reg) else marge
    k = np.linspace(0.015, 0.985, n)[:, None, None]
    Q = o + (P - o)[None] * k
    i = np.clip(((y1 - Q[..., 1]) / p).astype(int), 0, h.shape[0] - 1)
    j = np.clip(((Q[..., 0] - x0) / p).astype(int), 0, h.shape[1] - 1)
    return (Q[..., 2] + marge + 0.03 * k[..., 0] ** 8 > h[i, j]).all(0)


def project(q, P, W, H):
    """Project the points P (n, 3) into the W x H image of camera q -> (positions (n, 2) in pixels, distance ahead of the camera)."""
    o, f, r, u, k = eye(q)
    d = P - o
    z = d @ f
    zz = np.maximum(z, 1e-3)
    return np.stack([W / 2 + W * k * (d @ r) / zz, H / 2 - W * k * (d @ u) / zz], 1), z


projeter = project


def draw(o, q, s, etapes=(), retour=False, al=1.0, devant=1.0, aller=False, trou=None, evite=None):
    """Return the image o with the path drawn as seen by camera q.

    s: where we are (km along the path); etapes: stage names to show; retour: which path (see `trace`); al: opacity;
    devant: share of the path still to walk that is already dotted (0-1); aller: also show the way out, in gold,
    during the way back; trou: (km behind, km ahead) left empty for the bus; evite: boxes where no name may go."""
    if al <= 0.01:
        return o
    H, W = o.shape[:2]
    ech = W / 1280
    P, S, L = trace(retour)
    XY, z = project(q, P, W, H)
    v = visible(np.asarray(q[:3], float), P, reg=retour) & (z > 0.05)
    de = (z > 0.05) & (np.abs(XY[:, 0] - W / 2) < W) & (np.abs(XY[:, 1] - H / 2) < H)
    pr = np.clip((2.2 if is_road(retour) else 6.0) / np.maximum(z, 0.3), 0.42, 1.05 if is_road(retour) else 1.9)  # thicker when close
    fait = np.zeros((H, W), np.float32)
    reste = fait.copy()
    sh = 3
    pt = lambda i: tuple(int(round(c * 8)) for c in XY[i])

    def fil(m, xy, zz, vv, dd, pp, a, b):
        for i in range(a, b):
            if dd[i] and dd[i + 1]:
                cv2.line(
                    m,
                    tuple(int(round(c * 8)) for c in xy[i]),
                    tuple(int(round(c * 8)) for c in xy[i + 1]),
                    1.0 if vv[i] else 0.20,
                    max(1, int(round(4.6 * ech * pp[i]))),
                    cv2.LINE_AA,
                    sh,
                )

    k = int(np.searchsorted(S, s))
    k = min(k, len(S) - 1)
    k0 = max(0, int(np.searchsorted(S, s - trou[0]))) if trou else k
    fil(fait, XY, z, v, de, pr, 0, k0)
    if aller:
        P2, S2, _ = trace(False)
        X2, z2 = project(q, P2, W, H)
        fil(
            fait,
            X2,
            z2,
            visible(np.asarray(q[:3], float), P2),
            (z2 > 0.05) & (np.abs(X2[:, 0] - W / 2) < W) & (np.abs(X2[:, 1] - H / 2) < H),
            np.clip((2.2 if is_road(retour) else 6.0) / np.maximum(z2, 0.3), 0.45, 1.05 if is_road(retour) else 1.9) * 0.7,
            0,
            len(S2) - 1,
        )
    fin = k + int((len(S) - 1 - k) * devant)
    av = None
    pas = 13 * ech  # dots evenly spaced on screen
    for i in range(int(np.searchsorted(S, s + trou[1])) if trou else k + 1, fin):  # trou: the room left for the bus
        if not de[i]:
            continue
        if av is None or np.hypot(*(XY[i] - av)) >= pas * max(0.7, pr[i] ** 0.7):
            cv2.circle(reste, pt(i), int(2.7 * ech * pr[i] ** 0.8 * 8), 1.0 if v[i] else 0.16, -1, cv2.LINE_AA, sh)
            av = XY[i]
    f = o.astype(np.float32)
    m = np.clip(fait + reste, 0, 1)
    om = cv2.GaussianBlur(m, (0, 0), 3.2 * ech)[..., None]
    f *= 1 - np.clip(om * 1.1, 0, 0.62) * al
    lu = cv2.GaussianBlur(fait, (0, 0), 7 * ech)[..., None]
    f += lu * np.float32((20, 95, 190)) * 0.75 * al
    f = f * (1 - fait[..., None] * al) + np.float32(GOLD) * fait[..., None] * al
    co = cv2.erode(fait, None, iterations=max(1, int(1.2 * ech)))[..., None]
    f = f * (1 - co * 0.6 * al) + np.float32(LIGHT_GOLD) * co * 0.6 * al
    f = f * (1 - reste[..., None] * al) + np.float32((250, 252, 255)) * reste[..., None] * al
    if not trou and 0 < k < len(S) - 1 and de[k] and s > 0.02:  # the walker
        a = np.interp(s, S, XY[:, 0]), np.interp(s, S, XY[:, 1])
        c = np.zeros((H, W), np.float32)
        r = 8.5 * ech * min(1.5, pr[k])
        pp = tuple(int(round(x * 8)) for x in a)
        cv2.circle(c, pp, int(r * 1.55 * 8), 1.0, -1, cv2.LINE_AA, sh)
        f *= 1 - cv2.GaussianBlur(c, (0, 0), 5 * ech)[..., None] * 0.4 * al
        f = f * (1 - c[..., None] * al) + np.float32((255, 255, 255)) * c[..., None] * al
        c[:] = 0
        cv2.circle(c, pp, int(r * 8), 1.0, -1, cv2.LINE_AA, sh)
        f = f * (1 - c[..., None] * al) + np.float32((30, 70, 235)) * c[..., None] * al
    o = np.clip(f, 0, 255).astype(np.uint8)
    B = list(evite or [])
    if not trou and 0 < k < len(S) - 1 and de[k]:
        a = XY[k]
        B.append([a[0] - 16 * ech, a[1] - 16 * ech, a[0] + 16 * ech, a[1] + 16 * ech])  # no name over the walker
    from atelier.themes.bare import poser, _mot, DIN

    for n in sorted(etapes, key=lambda n: -abs(L[n][0] - s) if n in L else 0)[::-1]:
        if n not in L:
            continue
        if trou and abs(L[n][0] - s) < 1.6:
            continue  # never a label over the bus
        i = int(np.searchsorted(S, L[n][0]))
        i = min(i, len(S) - 1)
        x, y = XY[i]
        if not de[i] or not v[i] or not (0.03 * W < x < 0.97 * W and 0.16 * H < y < 0.97 * H):
            continue
        T = 0.050
        h = round(T * H)
        nom = DISPLAYED_NAMES.get(n, n).upper()
        w = _mot(nom, DIN, h).shape[1]
        ht = H * 0.085
        x0 = min(max(x - w / 2, 0.02 * W), 0.98 * W - w)
        b = [x0 - 8 * ech, y - ht - h * 1.1, x0 + w + 8 * ech, y - ht + h * 0.2]
        if any(b[0] < c[2] and c[0] < b[2] and b[1] < c[3] and c[1] < b[3] for c in B) or b[1] < 0:
            continue
        B.append(b)
        c = o.copy()
        cv2.line(c, (int(x), int(y)), (int(x), int(y - ht + h * 0.25)), (245, 248, 250), max(1, round(1.6 * ech)), cv2.LINE_AA)
        cv2.circle(c, (int(x), int(y)), max(3, int(5 * ech)), (250, 252, 255), -1, cv2.LINE_AA)
        o = cv2.addWeighted(c, al, o, 1 - al, 0)
        o = poser(o, nom, x0 / W, (y - ht - h) / H, T, (255, 255, 255), al)
    return o


dessiner = draw


def follow(a, b, sa, sb, N, retour=False, haut=1.35, loin=2.6, vise=1.3, cote=0.5, lisse_=1.1, f=26.0, i0=0.20, i1=0.80):
    """Return dense camera keys (one every 3 frames): the camera leaves photo a, follows the trail over the walker's shoulder, and enters photo b.

    a, b: panels (or None); sa, sb: the walker's start and end, km along the path; N: number of frames; retour: which
    path (see `trace`); haut, loin, cote: camera height above, distance behind and sideways shift from the walker
    (km); vise: how far ahead of the walker it looks (km); lisse_: smoothing of the path (km); f: focal length;
    i0, i1: the fractions of the flight where the camera has left a and starts to enter b."""
    from atelier.terrain.flight import full_frame_position as plein, heading as dirv

    P, S, _ = trace(retour)
    g = np.exp(-0.5 * (np.arange(-80, 81) * 0.04 / lisse_) ** 2)
    g /= g.sum()
    G = np.stack([np.convolve(np.pad(P[:, i], 80, mode="edge"), g, "valid") for i in range(3)], 1)
    at = lambda s: np.array([np.interp(s, S, G[:, i]) for i in range(3)])
    e = lambda x: (lambda u: u * u * u * (u * (6 * u - 15) + 10))(min(1.0, max(0.0, x)))
    u_ = np.array([0, 0, 1.0])
    K = []
    for n in range(0, N + 1, 3) if N % 3 == 0 else [*range(0, N, 3), N]:
        x = n / N
        s = walker_position(x, sa, sb)
        w = at(s)
        w2 = at(s + vise)
        w0 = at(max(0, s - 1.6))
        t = w2 - w0
        t[2] = 0
        t /= np.linalg.norm(t) + 1e-9
        l = np.cross(t, u_)
        p = w - t * loin + u_ * haut + l * cote
        c = w2 * 0.75 + w * 0.25 + u_ * 0.10
        p[2] = max(p[2], max(ground(*(p[:2] + (w[:2] - p[:2]) * k)) for k in (0, 0.15, 0.3)) + 0.55)  # at least 550 m above the ground
        for A_, y, d_ in ((a, 1 - e(x / (i0 * 2)), x / i0), (b, e((x - 1 + i1 * 0 + (1 - i1) * 2) / ((1 - i1) * 2)), (1 - x) / (1 - i1))):
            if A_ is None or y <= 0:
                continue
            q0 = plein(A_) + dirv(A_["az"]) * 2.0 * A_["l"] * e(min(1, d_)) + u_ * 0.30 * e(min(1, d_))
            c0 = np.array(A_["c"], float)
            p = p * (1 - y) + q0 * y
            c = c * (1 - y) + c0 * y
        K.append([n, *p, *c, f])
    if a is not None:
        K[0][1:4] = plein(a)
    if b is not None:
        K[-1][1:4] = plein(b)
    return K


suivre = follow


def walker_position(x, sa, sb):
    """Return where the walker is (km) at fraction x of the flight: still at the start and at the end, easing in and out."""
    u = min(1.0, max(0.0, (x - 0.10) / 0.78))
    return sa + (sb - sa) * (u * u * (3 - 2 * u))


marche = walker_position


def shaded_preview(q, W=480, H=270, reg=None):
    """Return a quick shaded view of the terrain from camera q, without Blender."""
    h, p, x0, y1 = _h(reg)
    o, f, r, u, k = eye(q)
    X = ((np.arange(W) + 0.5) / W - 0.5)[None, :, None] / k
    Y = (-((np.arange(H) + 0.5) / H - 0.5) * H / W)[:, None, None] / k
    d = f + X * r + Y * u
    t = np.full((H, W), 0.05)
    vu = np.zeros((H, W), bool)
    for _ in range(260):
        Q = o + d * t[..., None]
        i = np.clip(((y1 - Q[..., 1]) / p).astype(int), 0, h.shape[0] - 2)
        j = np.clip(((Q[..., 0] - x0) / p).astype(int), 0, h.shape[1] - 2)
        e = Q[..., 2] - h[i, j]
        vu |= e < 0
        t = np.where(vu | (t > 45), t, t + np.maximum(e * 0.5, 0.02 + t * 0.004))
    a = h[i, j]
    dx = h[i, j + 1] - a
    dy = h[i + 1, j] - a
    s = np.clip(0.62 + (dx * 0.8 + dy * 0.5) / p * 0.5, 0.1, 1)
    c = np.where((a > 4.8)[..., None], (240, 235, 230), np.where((a > 3.2)[..., None], (70, 90, 130), (60, 105, 70))) * s[..., None]
    return np.where((vu & (t < 45))[..., None], c, (225, 190, 150)).astype(np.uint8)


ombrage = shaded_preview
