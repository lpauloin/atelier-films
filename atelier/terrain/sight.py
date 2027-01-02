"""What a camera sees of the real terrain: cameras, the ray of each pixel, the distance to the ground along it.

A library for the terrain tools (not a tool to run). Everything is in kilometres, in the frame of an elevation
folder (x to the east, y to the north, z up); images are counted from their top left corner.

A camera is a dict: "o" its position, "b" its basis (forward, right, up: three unit vectors), "f" its focal length
divided by the width of the image (focal length in mm for a 36 mm wide sensor, divided by 36).

    Terrain(h, step, x0, y1)            the elevation: altitudes in km (rows from north to south), km between two
                                        samples, x of the west edge, y of the north edge
    Terrain.of_folder(folder)           the same, read from an elevation folder (elevation.npy, frame.json)
    terrain.altitude(x, y)              altitude at points given in km, interpolated between samples
    terrain.to_km(lat, lon)             a place of the world in the plane of the folder (its frame gives the origin)
    basis(azimuth, elevation, roll)     forward, right, up for a view direction in degrees (0 = north, 90 = east)
    photo_camera(pose)                  the camera of a located photo (a viewpoint file: see terrain/viewpoint.py)
    scene_camera(keys, frame)           the camera of a rendered flight at a frame: keys [frame, x, y, z, target x,
                                        target y, target z, focal in mm], the interpolation of terrain/flight.py
    directions(camera, W, H)            unit vector of every pixel, array (H, W, 3)
    to_image(camera, vectors, w, h)     vectors from the camera -> pixel x, pixel y, depth along the view axis
    depth(terrain, camera, W, H)        distance (km) to the ground along each pixel (inf = sky), and the directions
    slow_depth(…)                       the plain march that `depth` speeds up; same result, used for small images
    ground_points(camera, z, v)         the points hit: camera position + distance × direction

The Earth is round and the air bends light: a distant ground is lowered by distance² / CURVATURE.
"""

import math

import cv2
import numpy as np

from atelier.terrain import region
from atelier.terrain.flight import curve

CURVATURE = 14800  # km: twice the radius of the Earth as light sees it (refraction makes it look 16 % larger)


class Terrain:
    """An elevation model: `h` altitudes in km, rows from north to south; `step` km between samples; `x0`, `y1` the west and north edges, km."""

    def __init__(self, h, step, x0, y1, frame=None):
        self.h = np.asarray(h, np.float32)
        self.step = step
        self.x0 = x0
        self.y1 = y1
        self.frame = frame or {}

    @classmethod
    def of_folder(cls, folder):
        """Read the elevation folder `folder` (elevation.npy in metres and frame.json, made by `atelier elevation`)."""
        folder = folder if folder.endswith("/") else folder + "/"
        h, c = region.elevation(folder)
        return cls(h.astype(np.float32) / 1000, c["STEP"] / 1000, c["X0"] / 1000, c["Y1"] / 1000, c)

    @property
    def x1(self):
        return self.x0 + self.step * (self.h.shape[1] - 1)

    @property
    def y0(self):
        return self.y1 - self.step * (self.h.shape[0] - 1)

    def to_km(self, lat, lon):
        """Return (x, y) in km of the place (lat, lon), numbers or arrays: the flat plane around the origin "lat", "lon" of the frame."""
        c = self.frame
        if "lat" not in c or "lon" not in c:
            raise SystemExit('this terrain does not say where it is: its frame.json has no "lat" and "lon" (the origin of its plane)')
        return (np.asarray(lon) - c["lon"]) * 111.32 * math.cos(math.radians(c["lat"])), (np.asarray(lat) - c["lat"]) * 110.574

    def altitude(self, x, y):
        """Return the altitude in km at the points (x, y) in km (numbers or arrays), interpolated; outside, the altitude of the edge."""
        j = (np.asarray(x) - self.x0) / self.step
        i = (self.y1 - np.asarray(y)) / self.step
        H, W = self.h.shape
        j0 = np.clip(j.astype(int), 0, W - 2)
        i0 = np.clip(i.astype(int), 0, H - 2)
        u = np.clip(j - j0, 0, 1)
        v = np.clip(i - i0, 0, 1)
        h = self.h
        return (h[i0, j0] * (1 - u) + h[i0, j0 + 1] * u) * (1 - v) + (h[i0 + 1, j0] * (1 - u) + h[i0 + 1, j0 + 1] * u) * v


def basis(azimuth, elevation, roll):
    """Return (forward, right, up) of a camera looking at `azimuth` (0 = north, 90 = east), `elevation` above the horizon, rolled by `roll`; degrees."""
    c, s, r = map(math.radians, (azimuth, elevation, roll))
    f = np.array([math.sin(c) * math.cos(s), math.cos(c) * math.cos(s), math.sin(s)])
    d = np.array([math.cos(c), -math.sin(c), 0.0])
    u = np.cross(d, f)
    return f, d * math.cos(r) + u * math.sin(r), u * math.cos(r) - d * math.sin(r)


def photo_camera(pose):
    """Return the camera of a located photo: `pose` holds x, y, z (km), azimuth, elevation_angle, roll (degrees), focal_length (mm for 36 mm)."""
    return dict(o=np.array([pose["x"], pose["y"], pose["z"]]), b=basis(pose["azimuth"], pose["elevation_angle"], pose["roll"]), f=pose["focal_length"] / 36)


def scene_camera(keys, frame):
    """Return the camera of a flight at `frame`; `keys`: [[frame, x, y, z, target x, target y, target z, focal mm], …], held level (no roll)."""
    q = curve(np.array(keys, float), frame)
    o = q[:3]
    f = q[3:6] - o
    f = f / np.linalg.norm(f)
    d = np.cross(f, [0, 0, 1.0])
    d /= np.linalg.norm(d)
    return dict(o=o, b=(f, d, np.cross(d, f)), f=q[6] / 36)


def directions(camera, W, H):
    """Return the unit vector of each pixel of a W x H image seen by `camera`: float32 array (H, W, 3)."""
    a = ((np.arange(W, dtype=np.float32) + 0.5) / W - 0.5) / camera["f"]
    b = (0.5 * H - np.arange(H, dtype=np.float32) - 0.5) / W / camera["f"]
    A, B = np.meshgrid(a, b)
    f, d, u = (np.float32(v) for v in camera["b"])
    v = f + A[..., None] * d + B[..., None] * u
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def to_image(camera, vectors, w, h):
    """Return (x, y, z) of `vectors` (from the camera, any shape (…, 3)) in a w x h image of `camera`: pixel coordinates and depth; z <= 0 is behind."""
    f, d, u = (np.float32(v) for v in camera["b"])
    z = vectors @ f
    zz = np.where(z > 1e-6, z, 1e-6)
    return ((vectors @ d) / zz * camera["f"] + 0.5) * w - 0.5, 0.5 * h - (vectors @ u) / zz * camera["f"] * w - 0.5, z


def slow_depth(terrain, camera, W, H, near=0.004, far=70.0, n=420):
    """Return (distance in km to the ground along each pixel, directions): inf where the pixel sees the sky.

    Each ray walks `n` steps in geometric progression from `near` to `far`, then the crossing is refined by bisection."""
    v = directions(camera, W, H).reshape(-1, 3)
    o = np.float32(camera["o"])
    z = np.full(len(v), np.inf, np.float32)
    active = np.arange(len(v))
    ranges = np.exp(np.linspace(math.log(near), math.log(far), n)).astype(np.float32)
    x1, y0 = terrain.x1, terrain.y0
    previous = 0.0
    top = float(terrain.h.max())

    def above(k, r):
        p = o + v[k] * r[:, None] if np.ndim(r) else o + v[k] * r
        return p[:, 2] + r * r / CURVATURE - terrain.altitude(p[:, 0], p[:, 1]), p

    for r in ranges:
        g, p = above(active, r)
        inside = (p[:, 0] > terrain.x0) & (p[:, 0] < x1) & (p[:, 1] < terrain.y1) & (p[:, 1] > y0)
        hit = (g <= 0) & inside
        if hit.any():
            k = active[hit]
            a = np.full(len(k), previous, np.float32)
            b = np.full(len(k), r, np.float32)
            for _ in range(7):
                m = (a + b) / 2
                gm, _p = above(k, m)
                s = gm <= 0
                b = np.where(s, m, b)
                a = np.where(s, a, m)
            z[k] = (a + b) / 2
        keep = ~hit & ~((v[active][:, 2] > 0) & (p[:, 2] > top)) & ~(~inside & (r > 1.0))
        active = active[keep]
        previous = r
        if not len(active):
            break
    return z.reshape(H, W), v.reshape(H, W, 3)


def depth(terrain, camera, W, H, near=0.004, far=70.0, n=420):
    """Return (distance in km to the ground along each pixel, directions), inf = sky: `slow_depth`, ten times faster for large images.

    The march runs on an image four times smaller; each pixel then starts just in front of the ground found around it."""
    if W < 800:
        return slow_depth(terrain, camera, W, H, near, far, n)
    w4, h4 = W // 4, H // 4
    z4, _ = slow_depth(terrain, camera, w4, h4, near, far, n)
    f4 = np.where(np.isfinite(z4), z4, 999).astype(np.float32)
    d4 = cv2.erode(f4, np.ones((3, 3), np.uint8))
    Z = cv2.resize(d4, (W, H), interpolation=cv2.INTER_NEAREST).ravel()
    v = directions(camera, W, H).reshape(-1, 3)
    o = np.float32(camera["o"])
    z = np.full(W * H, np.inf, np.float32)
    active = np.where(Z < 900)[0]
    ratio = float(np.exp(math.log(far / near) / (n - 1)))
    a = np.maximum(near * 0.5, Z[active] / ratio**1.6)
    x1, y0 = terrain.x1, terrain.y0
    top = float(terrain.h.max())

    def above(k, r):
        p = o + v[k] * r[:, None]
        return p[:, 2] + r * r / CURVATURE - terrain.altitude(p[:, 0], p[:, 1]), p

    g, p = above(active, a)  # a start already under the ground: step back
    for _ in range(12):
        t = (g <= 0) & (a > near)
        if not t.any():
            break
        a[t] = np.maximum(a[t] / ratio**2, near * 0.5)
        g[t] = above(active[t], a[t])[0]
    while len(active):
        b = a * ratio
        g, p = above(active, b)
        inside = (p[:, 0] > terrain.x0) & (p[:, 0] < x1) & (p[:, 1] < terrain.y1) & (p[:, 1] > y0)
        hit = (g <= 0) & inside
        if hit.any():
            k, lo, hi = active[hit], a[hit], b[hit]
            for _ in range(7):
                m = (lo + hi) / 2
                gm = above(k, m)[0]
                q = gm <= 0
                hi = np.where(q, m, hi)
                lo = np.where(q, lo, m)
            z[k] = (lo + hi) / 2
        keep = ~hit & (b < far) & ~((v[active][:, 2] > 0) & (p[:, 2] > top)) & ~(~inside & (b > 1.0))
        active, a = active[keep], b[keep]
    return z.reshape(H, W), v.reshape(H, W, 3)


def ground_points(camera, z, v, sky=1.0):
    """Return the points (H, W, 3) seen by each pixel: position + distance × direction; sky pixels are put at the distance `sky`."""
    return np.float32(camera["o"]) + v * np.where(np.isfinite(z), z, sky)[..., None]
