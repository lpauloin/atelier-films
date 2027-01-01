"""Fly from one place of the trip to the next, seen from the sky on real satellite images, the route drawn as it goes.

    atelier satellite_flight SCENE [--size 1920x1080] [--frames 0:130] [--trial 0,60,129] [--processes 3] [--output DIR]

The camera starts straight above a place, climbs, follows the route that draws itself in dashes, and comes down on
the next place, north up all the way. Same light, same water and same haze as `atelier space_dive`, which it can
follow: the two share their images (atelier/terrain/orbit_view.py).

Reads work/scenes/SCENE.json in the film folder; its "flight" settings (defaults in brackets):
  "tiles"      folder of data/ with the whole Earth and the wide windows (`atelier satellite_tiles … --globe`) [required]
  "from", "to"  {"place": [lat, lon], "tiles": folder of data/ with the fine windows around it (optional)} [required]
  "altitudes"  [at the start, at the highest, at the end] in km [required]
  "frames"     number of frames [130]
  "sun"        [lat, lon] of the place where the sun is overhead [required]
  "route"      [[lat, lon], …] the road to draw; without it, the shortest way, slightly bent (a road, not a ruler)
  "colour"     of the dashes, BGR [70, 170, 255]
  "view"       {"image": a picture in the film folder, north up, "width_km": the width of ground it shows}: the first
               frame of the scene of arrival; the tint of the flight joins it, then the picture itself takes the place

Writes visuals/sequences/SCENE/0000.jpg … (another folder: --output); `--trial` writes one sheet, work/t/flight_SCENE.jpg.
"""

import math
import os
import sys

import cv2
import numpy as np

from atelier import paths, project
from atelier.terrain import orbit_view, space_dive
from atelier.terrain.orbit_view import RADIUS, great_circle, smooth, vector

TG = math.tan(orbit_view.FIELD / 2)


class Flight:
    """A flight described by its settings (the "flight" object of a scenario); images are loaded at the first frame."""

    def __init__(self, settings, film=None):
        self.q = settings
        self.film = film or project.D
        self.n = settings.get("frames", 130)
        self.A, self.B = vector(*settings["from"]["place"]), vector(*settings["to"]["place"])
        self._earth = None
        self._fit = None
        self._view = None
        if settings.get("route"):
            P = np.array([vector(la, lo) for la, lo in settings["route"]])
            self._route = (P, np.r_[0, np.cumsum(np.arccos(np.clip((P[1:] * P[:-1]).sum(1), -1, 1)))])
        else:
            self._route = None

    @property
    def earth(self):
        if self._earth is None:
            q = self.q
            e = orbit_view.Earth(f"{paths.DATA}/{q['tiles']}", q["sun"])
            for rank, end in enumerate((q["from"], q["to"])):
                if end.get("tiles") and os.path.exists(f"{paths.DATA}/{end['tiles']}/bounds.json"):
                    e.add_levels(f"{paths.DATA}/{end['tiles']}", rank + 1)
            if q.get("view"):
                im = cv2.imread(os.path.join(self.film, q["view"]["image"]))
                if im is None:
                    raise SystemExit(f"missing picture: {os.path.join(self.film, q['view']['image'])}")
                self._view = im
                e.set_view(im, *q["to"]["place"], q["view"]["width_km"])
            self._earth = e
        return self._earth

    def route_point(self, k):
        """Return the unit vector of the route at its share k (0-1)."""
        if self._route is not None:
            P, l = self._route
            s = k * l[-1]
            i = int(min(len(P) - 2, max(0, np.searchsorted(l, s) - 1)))
            return great_circle(P[i], P[i + 1], (s - l[i]) / max(l[i + 1] - l[i], 1e-12))
        p = great_circle(self.A, self.B, k)
        q = np.cross(self.A, self.B)
        q /= np.linalg.norm(q)
        p = p + q * (0.0011 * math.sin(math.pi * k) + 0.0003 * math.sin(3 * math.pi * k))
        return p / np.linalg.norm(p)

    def altitude(self, t):
        """Return the altitude in km at t (0 to 1): up over the first half, down over the second."""
        h0, hm, h1 = (math.log(v) for v in self.q["altitudes"])
        u = float(smooth(t / 0.45)) if t < 0.45 else 1.0
        d = float(smooth((t - 0.5) / 0.5))
        return math.exp((h0 + (hm - h0) * u) * (1 - d) + h1 * d if d > 0 else h0 + (hm - h0) * u)

    def camera(self, i):
        """Return the camera of the frame i: straight above the way, north up."""
        t = i / (self.n - 1)
        h = self.altitude(t)
        s = great_circle(self.A, self.B, float(smooth((t - 0.10) / 0.78)))
        f = -s
        north = np.array([0, 0, 1.0]) - s[2] * s
        north /= np.linalg.norm(north)
        return s * (RADIUS + h), f, np.cross(f, north), north, h

    def pixel(self, P, cam, W, H):
        """Return the pixel (x, y) of the point P of the ground (unit vector) in a W x H frame of `cam`."""
        C, f, right, up, h = cam
        d = P * RADIUS - C
        z = float(d @ f)
        return (float(d @ right) / z / TG + 1) / 2 * W, (1 - float(d @ up) / z / (TG * H / W)) / 2 * H

    def _laid_view(self, cam, W, H):
        """the picture of arrival, laid on the ground under this camera, and its soft-edged masks"""
        im, (x0, y0, x1, y1) = self.earth.view
        hv, wv = im.shape[:2]
        ll = lambda x, y: (math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y)))), x * 360 - 180)

        def P(x, y):
            a, b = map(math.radians, ll(x, y))
            return np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])

        M = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [wv, 0], [wv, hv], [0, hv]]), np.float32([self.pixel(P(*p), cam, W, H) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
        )
        m = np.zeros((hv, wv), np.float32)
        b = int(wv * 0.10)
        m[b:-b, b:-b] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), b * 0.38)
        e = np.minimum(np.minimum(*np.meshgrid(np.r_[0:wv], np.r_[0:hv])), np.minimum(*np.meshgrid(np.r_[wv - 1 : -1 : -1], np.r_[hv - 1 : -1 : -1]))).astype(
            np.float32
        )
        X = cv2.warpPerspective(np.clip(e / (wv * 0.012), 0, 1), M, (W, H))  # nothing beyond the edges of the picture
        if abs(cam[4] - self.q["altitudes"][2]) < 0.02:
            X[:] = 1.0  # at the very end, the picture fills the frame
        return (
            cv2.warpPerspective(im, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32),
            np.minimum(cv2.warpPerspective(m, M, (W, H)), X),
            X,
        )

    def _arrival(self, o, i, cam, W, H):
        """end of the flight: the tint joins that of the picture of arrival, then the picture itself takes the place"""
        t = i / (self.n - 1)
        kc, kv = float(smooth((t - 0.66) / 0.30)), float(smooth((t - 0.74) / 0.22))
        if kc <= 0 or self.earth.view is None:
            return o
        if self._fit is None:  # a mean setting per colour, measured at the last frame
            last = self.camera(self.n - 1)
            z = cv2.resize(orbit_view.render(last, self.earth, W, H), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
            v = cv2.resize(self._laid_view(last, W, H)[0], (480, 270), interpolation=cv2.INTER_AREA)
            self._fit = [np.polyfit(*(np.percentile(q[..., c], np.arange(5, 90, 5)) for q in (z, v)), 1) for c in range(3)]
        g = np.stack([o[..., c] * p[0] + p[1] for c, p in enumerate(self._fit)], -1)
        o = o + (np.clip(g, 0, 255) - o) * kc
        if kv > 0:
            v, m, d = self._laid_view(cam, W, H)
            m = m + (d - m) * float(smooth((t - 0.84) / 0.13))
            m = (m * kv)[..., None]
            o = o * (1 - m) + v * m
        return o

    def frame(self, i, W=1920, H=1080):
        """Return the frame i (0 … frames - 1), BGR uint8."""
        cam = self.camera(i)
        o = self._arrival(orbit_view.render(cam, self.earth, W, H).astype(np.float32), i, cam, W, H)
        t = i / (self.n - 1)
        kt = float(smooth((t - 0.06) / 0.74))
        al = float(smooth((t - 0.04) / 0.08) * smooth((1.0 - t) / 0.12))
        c = np.zeros((H, W), np.float32)
        q = W / 1920.0
        pts = np.array([self.pixel(self.route_point(k), cam, W, H) for k in np.linspace(0, 1, 400)])
        dl = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        end = np.interp(kt, np.linspace(0, 1, 400), dl)
        s0 = 0.0
        while s0 < end and end > 1:  # dashes of 20 px every 36 px, which advance to the head of the route
            s1 = min(s0 + 20 * q, end)
            p = [(np.interp(s, dl, pts[:, 0]), np.interp(s, dl, pts[:, 1])) for s in (s0, s1)]
            if all(-200 < x < W + 200 and -200 < y < H + 200 for x, y in p):
                cv2.line(c, *[(int(x * 16), int(y * 16)) for x, y in p], 1.0, max(2, int(round(5 * q))), cv2.LINE_AA, 4)
            s0 += 36 * q
        om = cv2.GaussianBlur(c, (0, 0), 5 * q)
        o *= (1 - 0.55 * np.clip(om * 1.6, 0, 1) * al)[..., None]
        o = o * (1 - (c * al)[..., None]) + np.float32(self.q.get("colour", (70, 170, 255))) * (c * al)[..., None]
        x, y = np.interp(end, dl, pts[:, 0]), np.interp(end, dl, pts[:, 1])
        m = np.zeros((H, W), np.float32)
        cv2.circle(m, (int(x * 16), int(y * 16)), int(9 * q * 16), 1.0, -1, cv2.LINE_AA, 4)
        m *= al
        o = o * (1 - m[..., None]) + np.float32([235, 245, 255]) * m[..., None]
        return np.clip(o, 0, 255).astype(np.uint8)


def main(argv=None):
    return space_dive.run(Flight, "flight", "satellite_flight", argv, processes=3)


if __name__ == "__main__":
    sys.exit(main())
