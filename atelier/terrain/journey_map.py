"""The journey as a red thread: ONE 3D map of the whole country, always the same, north up, that comes back between the stages.

    atelier journey_map SCENE [--plan work/journey.json] [--renders work/3d/SCENE] [--width 1280] [--frames 0,50,…] [--threads 6]

A film that follows a route must never lose its viewer. Between two stages it returns to the same map: the part
already travelled is a coloured line, what is still to come a row of white dots, a ringed dot moves along the true
roads to the next stage, whose name is written large; then the camera goes down to it and the photos of the stage
follow (with `maps/thread_marker.py` in their corner). Three steps:

1. `plan(stages, legs, to_km, …)` lays out the whole film of the map: one camera key per frame, leg after leg,
   and how far the dot has gone at each frame. The montage script of the film calls it once and writes its two
   results: the plan (`write_plan`) and the camera, into the scenario of a landscape scene
   (blender/terrain/landscape.py: "camera", with "north_up" not needed: the views never turn).
2. Blender renders the scene, possibly one frame out of four: the map moves slowly.
3. This tool finishes every frame: missing frames rebuilt through the true camera, the thread, the dot, the names.
   The montage then plays each leg as a range of the sequence (`views/sequence.StretchedSequence`).

Reads, in the film folder: work/scenes/SCENE.json (the scenario: "camera" and "data", the terrain folder of data/),
the plan, and the renders `iNNNN.jpg`. Writes visuals/sequences/SCENE/iNNNN.jpg. `--frames`: only these frames, as
one contact sheet work/journey_SCENE.jpg, to judge before computing everything.

    plan(stages, legs, to_km, overview, opening=True, south=None, fps=30)  -> (plan, camera keys)
        stages    [(key, name, note, latitude, longitude), …] in the order of the journey; `note` (an altitude) is
                  written in gold after the name when the stage is the one being reached
        legs      one per stage after the first, in order; each a dict:
                    "to"       the key of the stage it reaches
                    "paths"    the way there: a list of lines, each a list of [longitude, latitude] (true roads,
                               a ferry line), put end to end
                    "frames"   its length on screen
                    "arrival"  "photo": the camera comes down over the stage and a photo takes over;
                               "scene": it joins the first camera of a 3D scene, given as "view"
                                        [x, y, z, target x, target y, target z, focal] in the plane of the map;
                               "cloud": it dives to the ground at "cloud" [x, y], where a cloud hides the cut
                                        ("cloud_after": ignore that many first points of the way when looking for
                                        the place where the dot stops);
                               "overview": the last leg: the camera rises back to the whole country
                                        (give it at least 4 seconds: the rise takes that long)
                    "offset"   (shift north of the middle view in heights, share of the south rule) [(0.02, 1)]
                    "height"   the middle view higher or lower [1]
                    "halt"     {"at": km, "until": s, "resume": s}: the dot waits on the way (a night somewhere)
        to_km     function (latitude, longitude) -> (x, y) in the plane of the map (`sight.Terrain.to_km`)
        overview  the view of the whole country: (centre x, centre y, height in km, pitch in degrees, focal in mm)
        opening   the film opens on the overview while the thread draws itself, 9 seconds before the first leg
        south     (y, span, lift): near the south edge of the map (below y, over `span` km) the stage is framed
                  lower in the image, so that the camera does not look beyond the terrain
    write_plan(plan, file), read_plan(file)
    ThreadMap(plan, keys, terrain, renders, stops=None, font=None, prepare=None, ground=0.25)
        the dressing; `stops`: {stage: (latitude, longitude)} where the dot stops before the stage because a vehicle
        takes over there; `prepare(image, view, frame)`: the film's own treatment of a rendered frame before the
        thread is drawn; `ground`: mean altitude of the country in km, for the frames rebuilt through the camera
    tm.image(frame, W, H)             the finished frame
    tm.where(stage, frame, W, H)      where a stage is in the image: what a transition aims at (`wipes/map_prints.py`)
    tm.reached(stage)                 the part of its leg the dot has travelled when the map hands over (for the marker)

A leg may also carry what the dressing reads: "names" (the stages named during the leg, the first one large;
default: the one reached, the one left, then the earlier ones while there is room), "sizes" {stage: size} and
"shows" {stage: [in from, in to] or [in from, in to, out from, out to]} in seconds of the leg, negative = counted
from its end. Names never overlap: each takes, for the whole leg, the place around its stage that hides the least.

Everything is in kilometres in the plane of the terrain. The map's own colours beyond its terrain, and the tint of
its soils, belong to each film (`prepare`).
"""

import argparse
import bisect
import json
import math
import os
import sys

import cv2
import numpy as np

from atelier.terrain import route_overlay
from atelier.terrain.route_overlay import View, camera_at, smoothstep

OPENING = 269  # frames of the opening: the whole country, the thread draws itself, then the camera goes to the first stage
DONE, BRIGHT = np.float32((38, 44, 232)), np.float32((70, 92, 255))  # the thread already travelled, and its lighter heart (BGR)
AHEAD = (250, 252, 255)  # the dots still to travel
ARRIVALS = ("photo", "scene", "cloud", "overview")


def quintic(u):
    """Return a very smooth 0 -> 1 (numbers or arrays): no speed and no acceleration at either end."""
    t = np.clip(u, 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def view_from(centre, height, pitch=57.0, focal=30.0):
    """Return the camera [x, y, z, tx, ty, tz, focal] that looks at `centre` from `height` km, from the south, `pitch` degrees below the horizon."""
    return np.array([centre[0], centre[1] - height / math.tan(math.radians(pitch)), height, centre[0], centre[1], 0.0, focal], float)


def blend(a, b, u):
    """Return the camera between two views: the altitude on a logarithmic scale, the rest at the same pace."""
    o = a * (1 - u) + b * u
    o[2] = math.exp(math.log(a[2]) * (1 - u) + math.log(b[2]) * u)
    return o


def plan(stages, legs, to_km, overview, opening=True, south=None, fps=30, pitch=57.0, focal=30.0, span=(40.0, 190.0), floor=30.0, low=(26.0, 20.0, 7.0)):
    """Return (plan, camera keys) of the whole film of the map: see the module docstring.

    `span`: lowest and highest middle view, km; `floor`: lowest departure view; `low`: height over a stage when a
    photo takes over, a scene, a cloud.
    """
    km = lambda la, lo: np.array(to_km(la, lo), float)
    place = {k: km(la, lo) for k, _, _, la, lo in stages}
    order = [e[0] for e in stages]
    whole = view_from(overview[:2], overview[2], overview[3], overview[4])

    def lowered(c, h):
        if south is None:
            return np.array([c[0], c[1]])
        y, width, lift = south
        return np.array([c[0], c[1] + h * max(0.0, min(1.0, (y - c[1]) / width)) * lift])

    K, S, info, pts, done = [], [], [], [], 0.0
    for j, leg in enumerate(legs):
        k, n, arrival = leg["to"], leg["frames"], leg["arrival"]
        if arrival not in ARRIVALS:
            raise SystemExit(f"leg to {k}: unknown arrival {arrival!r} (one of {', '.join(ARRIVALS)})")
        A, B = place[order[j]], place[k]
        X = np.concatenate([np.stack([km(a[1], a[0]) for a in path]) for path in leg["paths"]])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]
        pts.append(X)
        length = float(d[-1])
        lo, hi = np.minimum(X.min(0), np.minimum(A, B)), np.maximum(X.max(0), np.maximum(A, B))
        e = hi - lo
        hm = float(np.clip(max(e[0] * 1.05, e[1] * 1.55) + 14, *span))
        ha = max(floor, hm * 0.72)
        shift, share = leg.get("offset", (0.02, 1.0))
        c = (lo + hi) / 2 + np.array([0, hm * shift])
        M = view_from(c * (1 - share) + lowered(c, hm) * share, hm * leg.get("height", 1.0), pitch, focal)
        vA = view_from(lowered(A, ha), ha, pitch, focal)
        vB = view_from(B, low[0] if arrival == "photo" else low[1], pitch, focal)
        reach = length
        if arrival == "scene":
            vB = np.array(leg["view"], float)
        if arrival == "cloud":
            b = np.array(leg["cloud"], float)
            vB = view_from(b, low[2], pitch, focal)  # the cloud hides the passage down to the road
            m = np.hypot(X[:, 0] - b[0], X[:, 1] - b[1])
            m[: leg.get("cloud_after", 0)] = 9e9
            reach = float(d[m.argmin()])
        cams, gone = [], []
        f = np.arange(n) / float(fps)
        D = n / float(fps)
        first = j == 0 and opening
        if first:  # the whole journey at a glance, then the first stage
            for i in range(OPENING):
                cams.append(blend(whole * 1.0, vA, float(quintic(((i - 44) / 30.0 - 4.9) / 2.6))))
                gone.append(0.0)
        if arrival == "overview":
            for t in f:
                cams.append(blend(vA, whole * 1.0, float(quintic((t - 0.5) / 3.4))))
                gone.append(length * float(quintic((t - 0.9) / 2.6)))
        else:
            start, end = (0.9 if j else 0.15), D - (1.25 if arrival != "photo" else 0.95)
            down = 1.9 if arrival != "photo" else 1.5
            halt = leg.get("halt")
            for t in f:
                u = float(quintic((t - 0.25 * (j > 0)) / (0.50 * D)))
                w = float(quintic((t - (D - down)) / down))
                cams.append(blend(blend(vA, M, u), vB, w))
                rise = lambda a, b: float(smoothstep(t, a, b))
                gone.append(halt["at"] * rise(start, halt["until"]) + (reach - halt["at"]) * rise(halt["resume"], end) if halt else reach * rise(start, end))
        i0 = len(K)
        for c in cams:
            K.append([len(K), *[round(float(v), 5) for v in c]])
        S += [done + a for a in gone]
        q = {
            "to": k,
            "from": order[j],
            "first": i0,
            "frames": len(cams),
            "s0": done,
            "s1": done + length,
            "opening": OPENING if first else 0,
            "arrival": arrival,
        }
        q.update({x: leg[x] for x in ("names", "sizes", "shows") if x in leg})
        info.append(q)
        done += length
    K = np.array(K, float)
    g = np.exp(-0.5 * (np.arange(-15, 16) / 5.0) ** 2)
    g /= g.sum()
    for q in info:  # each leg smoothed, never across two legs: photos come between them
        a, b = q["first"], q["first"] + q["frames"]
        Z = K[a:b, 1:].copy()
        Z[:, 2] = np.log(Z[:, 2])
        Y = np.stack([np.convolve(np.pad(Z[:, i], 15, mode="edge"), g, "valid") for i in range(7)], 1)
        w = np.clip(np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / 15, 0, 1)[:, None]
        Z = Z * (1 - w) + Y * w
        Z[:, 2] = np.exp(Z[:, 2])
        K[a:b, 1:] = Z
    whole_plan = {
        "stages": [list(e) for e in stages],
        "legs": info,
        "s": [round(float(s), 4) for s in S],
        "pts": [[round(float(x), 4), round(float(y), 4)] for X in pts for x, y in X],
    }
    return whole_plan, [[int(k[0]), *map(float, k[1:])] for k in K]


def write_plan(whole_plan, file):
    with open(file, "w") as f:
        json.dump(whole_plan, f)


def read_plan(file):
    with open(file) as f:
        return json.load(f)


class ThreadMap:
    """The dressing of the rendered map: see the module docstring."""

    def __init__(self, whole_plan, keys, terrain, renders, stops=None, font=None, prepare=None, ground=0.25):
        self.plan, self.K, self.T, self.renders = whole_plan, np.asarray(keys, float), terrain, renders
        self.stages = {e[0]: e for e in whole_plan["stages"]}
        self.order = [e[0] for e in whole_plan["stages"]]
        self.legs = whole_plan["legs"]
        self.n = len(whole_plan["s"])
        self.font, self.prepare, self.ground = font, prepare, ground
        # the length of the whole thread as the plan counts it (the last frame of an overview has travelled it all)
        self.total = whole_plan["s"][-1] if self.legs[-1]["arrival"] == "overview" else self.legs[-1]["s1"]
        self.P, self.t = self._trace()
        self._progress(stops or {})
        self._names = {}

    # ---------- the thread

    def _trace(self):
        """Return (points x, y, z every 200 m, slightly smoothed and lifted 20 m; distance along them)."""
        g = np.array(self.plan["pts"], float)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(g, axis=0).T))]
        m = np.r_[True, np.diff(d) > 1e-7]
        g, d = g[m], d[m]
        t = np.arange(0, d[-1], 0.2)
        P = np.stack([np.interp(t, d, g[:, i]) for i in (0, 1)], 1)
        w = np.exp(-0.5 * (np.arange(-10, 11) / 3.0) ** 2)
        w /= w.sum()
        P = np.stack([np.convolve(np.pad(P[:, i], 10, mode="reflect", reflect_type="odd"), w, "valid") for i in (0, 1)], 1)
        return np.c_[P, self.T.altitude(P[:, 0], P[:, 1]) + 0.02], t

    def _progress(self, stops):
        """Set `s`: the distance along the thread at each frame. The plan counts each leg apart; their ends touch within a few metres."""
        k = self.t[-1] / self.total
        self.scale = k
        self.s = np.array(self.plan["s"], float) * k
        for q in self.legs:  # the dot stops where the vehicle of the next scene takes over
            if q["to"] not in stops:
                continue
            x, y = self.T.to_km(*stops[q["to"]])
            a, b = q["s0"] * k, q["s1"] * k
            m = np.flatnonzero((self.t >= a) & (self.t <= b))
            c = self.t[m[np.hypot(self.P[m, 0] - float(x), self.P[m, 1] - float(y)).argmin()]]
            i = slice(q["first"], q["first"] + q["frames"])
            self.s[i] = a + (self.s[i] - a) * (c - a) / (b - a)

    def leg(self, n):
        """Return the leg that frame n belongs to."""
        return self.legs[max(0, bisect.bisect_right([q["first"] for q in self.legs], n) - 1)]

    def position(self, stage):
        """Return the place of a stage on the map: [x, y, altitude + 20 m]."""
        _, _, _, la, lo = self.stages[stage]
        x, y = self.T.to_km(la, lo)
        return np.array([float(x), float(y), float(np.ravel(self.T.altitude(float(x), float(y)))[0]) + 0.02])

    def where(self, stage, n, W, H):
        """Return (x, y): where `stage` is in frame n, in pixels of a W x H image."""
        p, _ = View(camera_at(self.K, n), W, H).project(self.position(stage)[None])
        return float(p[0][0]), float(p[0][1])

    def reached(self, stage):
        """Return the part (0 to 1) of the leg to `stage` already travelled at its last frame: the marker of the photos goes on from there."""
        q = next((q for q in self.legs if q["to"] == stage), None)
        if q is None:
            return 1.0
        return float(np.clip((self.s[q["first"] + q["frames"] - 1] / self.scale - q["s0"]) / (q["s1"] - q["s0"]), 0, 1))

    # ---------- the rendered frames

    def raw(self, n, W, H):
        """Return frame n as rendered, or rebuilt between its rendered neighbours of the same leg."""
        q = self.leg(n)
        first, last = q["first"], q["first"] + q["frames"] - 1
        there = lambda k: os.path.exists(route_overlay.frame_file(self.renders, k))
        if not there(n) and not any(there(k) for k in range(n, min(n + 8, last) + 1)):
            n = next((k for k in range(n, first - 1, -1) if there(k)), n)
        if not there(n) and not any(there(k) for k in range(max(first, n - 8), n + 1)):
            n = next((k for k in range(n, last + 1) if there(k)), n)
        if there(n):
            return route_overlay.rendered(self.renders, n, W, H)
        a, b = route_overlay.neighbours(self.renders, n, 8, first, last)
        if a is None or b is None:
            return route_overlay.between(self.renders, n, W, H)
        V = [View(camera_at(self.K, k), W, H) for k in (n, a, b)]
        if max((v.f + v.u * 0.5 * H / W / v.k)[2] for v in V) > -0.06:  # the horizon is in the image: the ground is no longer a plane
            return route_overlay.between(self.renders, n, W, H)
        # between two rendered frames: each is carried over by the true camera (seen from so high the ground is nearly
        # a plane), then what little the relief adds is followed by eye; at the edges, the one that sees the place
        v = V[0]
        d = v.rays()
        P = v.o + d * ((self.ground - v.o[2]) / d[..., 2])[..., None]
        R, M = [], []
        for k, c in ((a, V[1]), (b, V[2])):
            p, _ = c.project(P.reshape(-1, 3))
            p = np.float32(p.reshape(H, W, 2) - 0.5)
            R.append(cv2.remap(route_overlay.rendered(self.renders, k, W, H), p[..., 0], p[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
            e = np.minimum(np.minimum(p[..., 0], W - 1 - p[..., 0]), np.minimum(p[..., 1], H - 1 - p[..., 1]))
            M.append(np.clip(e / 14.0 + 0.5, 0, 1))
        u = (n - a) / (b - a)
        g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in R]
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        F = cv2.GaussianBlur(flow.calc(g[0], g[1], None), (0, 0), 3)
        sure = cv2.GaussianBlur(np.minimum(*M), (0, 0), 6)[..., None]
        F = np.clip(F, -9, 9) * sure
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        A = cv2.remap(R[0], gx - F[..., 0] * u, gy - F[..., 1] * u, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        B = cv2.remap(R[1], gx + F[..., 0] * (1 - u), gy + F[..., 1] * (1 - u), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        wa, wb = ((1 - u) * M[0] + 1e-3)[..., None], (u * M[1] + 1e-3)[..., None]
        return np.clip((A * wa + B * wb) / (wa + wb), 0, 255).astype(np.uint8)

    # ---------- the names

    def names(self, q, W, H):
        """Return the names written during leg q, each with its place for the whole leg: [(stage, name, note, dx, stem, size, rank)]."""
        if q["to"] in self._names:
            return self._names[q["to"]]
        a, b = q["first"] + q["opening"], q["first"] + q["frames"]
        whole = q["arrival"] == "overview"
        j = self.order.index(q["to"])
        wanted = q.get("names") or ([*self.order[1:-1], self.order[0]] if whole else [q["to"], q["from"], *self.order[:j][::-1]])
        sizes = q.get("sizes", {})
        seen, out = set(), []
        frames = [int(x) for x in (np.linspace(a + 0.30 * (b - a), a + 0.80 * (b - a), 4) if not whole else np.linspace(a + 0.62 * (b - a), b - 1, 3))]
        boxes = [[] for _ in frames]
        views = [View(camera_at(self.K, n), W, H) for n in frames]
        thread = [v.project(self.P[::5, :3])[0] for v in views]
        font = self.font or route_overlay.settings.FONTS["demi"][:2]
        for rank, k in enumerate(wanted):
            name, note = self.stages[k][1:3]
            if name in seen:
                continue
            seen.add(name)
            size = sizes.get(k, 1.18 if rank == 0 and not whole else 0.86 if rank == 1 or whole else 0.66)
            h = 0.046 * H * size
            note = note if rank == 0 and not whole else ""
            width = lambda text: (lambda w: w[0].shape[1] - 2 * w[2])(route_overlay.word(text, int(round(h)), font))
            L = sum(width(text) for text in (name, note) if text) + (h * 0.45 if note else 0)
            best = None
            for dx, stem in (
                (0, 0.085),
                (0, -0.07),
                (0.5 * L / W + 0.035, 0.03),
                (-0.5 * L / W - 0.035, 0.03),
                (0.5 * L / W + 0.03, -0.045),
                (-0.5 * L / W - 0.03, -0.045),
                (0.5 * L / W + 0.05, 0.09),
                (-0.5 * L / W - 0.05, 0.09),
                (0, 0.15),
                (0, -0.13),
            ):
                cost, placed = 0.0, []
                for m, v in enumerate(views):
                    p, z = v.project(self.position(k)[None])
                    (x, y), z = p[0], z[0]
                    if z <= 0 or not (0.02 * W < x < 0.98 * W and 0.03 * H < y < 0.97 * H):
                        cost += 3 if rank == 0 else 1.2
                        placed.append(None)
                        continue
                    x0 = x + dx * W - L / 2
                    y0 = y - stem * H - (h if stem > 0 else 0)
                    box = (x0 - 0.012 * W, y0 - 0.012 * H, x0 + L + 0.012 * W, y0 + h + 0.012 * H)
                    placed.append(box)
                    cost += 4 * max(0, (0.03 * W - x0) / W, (x0 + L - 0.97 * W) / W) * 10 + 4 * max(0, (0.05 * H - y0) / H, (y0 + h - 0.95 * H) / H) * 10
                    for o in boxes[m]:
                        if o and box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3]:
                            cost += 6
                    T = thread[m]
                    cost += 0.06 * min(20, int(((T[:, 0] > box[0]) & (T[:, 0] < box[2]) & (T[:, 1] > box[1]) & (T[:, 1] < box[3])).sum()))
                if best is None or cost < best[0] - 0.02:
                    best = (cost, dx, stem, placed)
            if rank > 1 and best[0] > 2.4:
                continue
            for m, box in enumerate(best[3]):
                boxes[m].append(box)
            out.append((k, name, note, best[1], best[2], size, rank))
        self._names[q["to"]] = out
        return out

    # ---------- the drawing

    def thread(self, o, n, v, alpha, scale, q, head=None):
        """Return the frame with the thread: travelled part as a line, the rest as dots, the dot where we are.

        `head`: during the opening, how far the thread has drawn itself (as dots only, no dot "we are here")."""
        W, H = v.W, v.H
        P, t = self.P, self.t
        k0 = self.s[n]
        X, z = v.project(P)
        k1 = q["s1"] * (self.s[-1] / self.total)
        ok = (z > 0.02) & (np.abs(X[:, 0] - W / 2) < W * 0.8) & (np.abs(X[:, 1] - H / 2) < H * 0.9)
        f = o.astype(np.float32)
        done = np.zeros((H, W), np.float32)
        near, far = done.copy(), done.copy()

        def line(m, i0, i1, width, value=1.0):
            j = None
            for i in range(i0, i1 + 1):
                if i < i1 and ok[i]:
                    j = i if j is None else j
                    continue
                if j is not None and i - j > 1:
                    cv2.polylines(m, [np.int32(np.round(X[j:i] * 8)).reshape(-1, 1, 2)], False, value, max(1, int(round(width * scale))), cv2.LINE_AA, 3)
                j = None

        def dots(m, i0, i1, spacing, r):
            # a dot every 0.1 km x 2^j of road, always at the same places; every other dot fades little by little as they crowd
            if i1 - i0 < 3:
                return
            px = np.hypot(*np.gradient(X, axis=0).T) / np.gradient(t)
            px = np.convolve(np.pad(px, 60, mode="edge"), np.ones(121) / 121, "valid")
            for i in range(i0, i1):
                if not ok[i]:
                    continue
                c = math.log2(max(1e-6, spacing * scale / max(px[i], 1e-6) / 0.2))
                j = max(0, math.floor(c))
                every = 2**j
                if i % every:
                    continue
                a = 1.0 if i % (2 * every) == 0 else 1 - float(smoothstep(c - j, 0.55, 1.0)) if c > 0 else 1.0
                if a > 0.12:
                    cv2.circle(m, (int(X[i][0] * 8), int(X[i][1] * 8)), int(r * scale * 8 * (0.55 + 0.45 * a)), float(a), -1, cv2.LINE_AA, 3)

        a, b = int(np.searchsorted(t, k0)), int(np.searchsorted(t, k1))
        if head is not None:
            dots(near, 0, int(np.searchsorted(t, head)), 9.5, 2.3)
        else:
            line(done, 0, min(a + 1, len(P)), 4.1)
            dots(near, a, b, 10.5, 2.5)
            dots(far, b, len(P), 10.5, 1.7)
        # there and back on the same road: what is done stays, the way under way still shows over it
        d = np.clip(cv2.dilate(done, None, iterations=max(1, int(2 * scale))) * 1.5, 0, 1)
        far *= (1 - d) * (1 - np.clip(cv2.dilate(near, None, iterations=max(1, int(3 * scale))) * 1.5, 0, 1))
        m = np.clip(done + near + far * 0.5, 0, 1)
        f *= 1 - np.clip(cv2.GaussianBlur(m, (0, 0), 3.2 * scale) * 1.5, 0, 0.62)[..., None] * alpha
        for M, c in (
            (far[..., None] * 0.42, AHEAD),
            (done[..., None], DONE),
            (cv2.erode(done, None, iterations=max(1, int(scale)))[..., None] * 0.55, BRIGHT),
            (near[..., None], AHEAD),
        ):
            f = f * (1 - M * alpha) + np.float32(c) * M * alpha
        p = np.array([np.interp(k0, t, X[:, i]) for i in (0, 1)])
        if head is None and -20 < p[0] < W + 20 and -20 < p[1] < H + 20:
            f = route_overlay.dot(f, p, scale * 1.15, alpha)
        return np.clip(f, 0, 255).astype(np.uint8)

    def dress(self, o, n, v):
        """Return the frame with the thread and the names of its leg."""
        W, H = v.W, v.H
        scale = W / 1280
        q = self.leg(n)
        i = n - q["first"]
        frames, opening = q["frames"], q["opening"]
        whole = q["arrival"] == "overview"
        t = i / 30.0
        alpha = 1.0 if (i < opening or whole or q["arrival"] != "cloud") else 1 - float(smoothstep(i, frames - 22, frames - 6))
        opens = bool(opening and i < opening)
        head = float(self.t[-1]) * float(smoothstep(t, 0.5, 4.6)) if opens else None
        o = self.thread(o, n, v, alpha, scale, q, head)
        put = lambda o, name, note, p, dx, stem, w, size: route_overlay.label(o, name, note, p[0], p[1], dx, stem, w, size, self.font)
        if opens:  # the opening: the stages appear as the thread reaches them
            for k, name, note, dx, stem, size, rank in self.names(self.legs[-1], W, H):
                at = 0.0 if k == self.order[0] else next(x["s1"] for x in self.legs if x["to"] == k)
                w = float(smoothstep(head / self.s[-1] * self.total, at - 4, at + 45)) * (1 - float(smoothstep(t, 6.35, 6.95)))
                if w > 0.01:
                    p, _ = v.project(self.position(k)[None])
                    o = put(o, name, "", p[0], dx, stem, w, size)
            p, _ = v.project(self.position(self.order[0])[None])
            w = float(smoothstep(t, 7.35, 7.95))
            return put(o, self.stages[self.order[0]][1], "", p[0], 0, 0.085, w, 1.1) if w > 0.01 else o
        shows = q.get("shows", {})
        for k, name, note, dx, stem, size, rank in self.names(q, W, H)[::-1]:
            p, z = v.project(self.position(k)[None])
            x, y = p[0]
            if z[0] <= 0 or not (-0.01 * W < x < 1.01 * W and 0.0 < y < 1.0 * H):
                continue
            d = (i - opening) / 30.0
            D = (frames - opening) / 30.0
            if whole:
                w = float(smoothstep(t, 2.6, 3.3))
            elif k in shows:
                c = [x if x >= 0 else D + x for x in shows[k]]
                w = float(smoothstep(d, c[0], c[1])) * (1 - float(smoothstep(d, c[2], c[3])) if len(c) > 2 else 1.0)
            elif rank == 0:
                w = float(smoothstep(d, 0.55, 0.95))
            elif rank == 1:
                w = float(smoothstep(d, 0.05 if opening else 0.75, 0.1 if opening else 1.1) * (1 - smoothstep(d, D - 1.7, D - 1.2)))
            else:
                w = float(smoothstep(d, 1.0, 1.4) * (1 - smoothstep(d, D - 1.8, D - 1.3))) * 0.9
            w *= alpha * float(smoothstep(min(x / W, 1 - x / W), -0.01, 0.04) * smoothstep(y / H, 0.0, 0.06) * smoothstep(1 - y / H, 0.0, 0.05))
            if w > 0.01:
                o = put(o, name, note, (x, y), dx, stem, w, size)
        return o

    def image(self, n, W, H):
        """Return the finished frame n: rendered or rebuilt, treated by `prepare`, dressed."""
        v = View(camera_at(self.K, n), W, H)
        o = self.raw(n, W, H)
        if self.prepare:
            o = self.prepare(o, v, n)
        return self.dress(o, n, v)


# ---------- the tool

_MAP = None


def _open(scene, plan_file, renders):
    from atelier import paths, project
    from atelier.terrain.sight import Terrain

    D = project.D
    for f, what in ((f"{D}/work/scenes/{scene}.json", "the scenario of the map"), (plan_file, "the plan of the journey (journey_map.write_plan)")):
        if not os.path.exists(f):
            raise SystemExit(f"{f} is missing: {what}")
    S = json.load(open(f"{D}/work/scenes/{scene}.json"))
    return ThreadMap(read_plan(plan_file), S["camera"], Terrain.of_folder(f"{paths.DATA}/{S['data']}"), renders, stops=S.get("stops"))


def _task(a):
    global _MAP
    scene, plan_file, renders, W, frames, out = a
    cv2.setNumThreads(2)
    if _MAP is None:
        _MAP = _open(scene, plan_file, renders)
    for n in frames:
        cv2.imwrite(f"{out}/i{n:04d}.jpg", _MAP.image(n, W, W * 9 // 16), [cv2.IMWRITE_JPEG_QUALITY, 94])
    return len(frames)


def main(argv=None):
    from multiprocessing import get_context

    from atelier import project

    p = argparse.ArgumentParser(prog="atelier journey_map", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="name of the map scene: work/scenes/SCENE.json")
    p.add_argument("--plan", help="the plan written by journey_map.write_plan (default: work/journey.json)")
    p.add_argument("--renders", help="folder of the rendered frames iNNNN.jpg (default: work/3d/SCENE)")
    p.add_argument("--width", type=int, default=1280, help="width of the frames written, 16:9 (default 1280)")
    p.add_argument("--frames", help="only these frames (0,50,120), as one contact sheet work/journey_SCENE.jpg")
    p.add_argument("--threads", type=int, default=6, help="processes (default 6)")
    a = p.parse_args(argv)
    D = project.D
    plan_file = a.plan or f"{D}/work/journey.json"
    renders = a.renders or f"{D}/work/3d/{a.scene}"
    W = a.width
    if a.frames:
        m = _open(a.scene, plan_file, renders)
        L = [m.image(int(n), W, W * 9 // 16) for n in a.frames.split(",")]
        L += [np.zeros_like(L[0])] * (-len(L) % 3)
        cv2.imwrite(f"{D}/work/journey_{a.scene}.jpg", np.vstack([np.hstack(L[i : i + 3]) for i in range(0, len(L), 3)]))
        print(f"{len(a.frames.split(','))} frames -> work/journey_{a.scene}.jpg")
        return 0
    out = f"{D}/visuals/sequences/{a.scene}"
    os.makedirs(out, exist_ok=True)
    n = len(read_plan(plan_file)["s"]) if os.path.exists(plan_file) else 0
    _open(a.scene, plan_file, renders)  # the messages about missing files, before any process starts
    with get_context("spawn").Pool(a.threads) as pool:
        done = sum(pool.imap_unordered(_task, [(a.scene, plan_file, renders, W, list(range(k, min(k + 12, n))), out) for k in range(0, n, 12)]))
    print(f"{a.scene}: {done} frames -> visuals/sequences/{a.scene}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
