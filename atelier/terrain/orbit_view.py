"""The Earth seen from above on real satellite images: from orbit down to a few kilometres, by casting rays on the sphere.

A library for `atelier space_dive` and `atelier satellite_flight` (not a tool to run). Each pixel of the frame takes
the finest image that suits its scale, from a picture of the whole Earth down to Sentinel-2 windows around a place
(`atelier satellite_tiles` downloads them); then comes the light: day and a soft terminator, the veil of the
atmosphere, its orange line at the limb, the glint of the sun on the ocean, real clouds with their shadow, and the sun
in the lens when it is in the field. The last window can be a picture of your own (the first frame of a 3D scene):
it comes to lie on the satellite image, so the dive goes on in 3D without a cut.

    vector(lat, lon)                 unit vector of a place (degrees)
    mercator(lat, lon)               its place on the square map of the tiles, 0-1 from the west and from the north
    Earth(folder, sun=…)             the images of a folder made by `atelier satellite_tiles`, loaded once
    earth.add_levels(folder, rank)   the windows of another place, laid over the first ones
    earth.set_view(image, lat, lon, width_km)   the picture that lies on the ground at the end
    dive_camera(t, start, place, altitudes, roll)       the camera of a dive, t from 0 to 1
    great_circle(a, b, k)            the point at the share k of the shortest way from a to b (unit vectors)
    render(camera, earth, W, H, speed=0)    the frame (BGR uint8); camera = (position km, forward, right, up, altitude km)
    smooth_ocean(image, level, lat)  the far windows without the dark band Sentinel leaves along the coasts

Distances are in kilometres from the centre of the Earth; directions are unit vectors (x to longitude 0, z to the
north pole). Colours are BGR.
"""

import json
import math
import os

import cv2
import numpy as np

RADIUS = 6371.0  # km
OVERSAMPLING = 1.5  # the frame is computed 1.5 times larger, then reduced
FIELD = math.radians(40.0)  # horizontal field of view
VIEW_LEVEL = 12.0  # tile level at which the picture of your own takes over from the satellite images


def vector(lat, lon):
    """Return the unit vector of the place (lat, lon) in degrees (numbers or arrays)."""
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def mercator(lat, lon):
    """Return (x, y) of a place on the square Web Mercator map: 0-1 from the west, 0-1 from the north."""
    return (lon + 180) / 360, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2


def smooth(x):
    """Return a smooth step from 0 (x <= 0) to 1 (x >= 1)."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def window(level, lat, lon, n=12):
    """Return the bounds [x0, y0, x1, y1] (Mercator 0-1) of the window of n x n tiles of `level` centred on a place, kept inside the map."""
    size = 2**level
    mx, my = mercator(lat, lon)
    n = min(n, size)
    x0 = int(min(size - n, max(0, round(mx * size - n / 2))))
    y0 = int(min(size - n, max(0, round(my * size - n / 2))))
    return [x0 / size, y0 / size, (x0 + n) / size, (y0 + n) / size]


def great_circle(a, b, k):
    """Return the unit vector at the share k (0-1) of the shortest way from the unit vector a to the unit vector b."""
    om = math.acos(float(a @ b))
    return (math.sin((1 - k) * om) * a + math.sin(k * om) * b) / math.sin(om)


def dive_camera(t, start, place, altitudes=(38000.0, 50.0), roll=22.0):
    """Return the camera of a dive at t (0 = start, 1 = end): (position, forward, right, up, altitude in km).

    start, place: (lat, lon) above which the dive begins and ends; altitudes: (first, last) in km; roll: degrees the
    horizon is tilted by at the start. The camera always looks straight down; at the end, north is up."""
    e = t - (1 - 0.2 * float(smooth((t - 0.4) / 0.2))) * math.sin(2 * math.pi * t) / (2 * math.pi)
    h = math.exp(math.log(altitudes[0]) + (math.log(altitudes[1]) - math.log(altitudes[0])) * e)
    a, b = vector(*start), vector(*place)
    s = great_circle(a, b, float(smooth(t / 0.5)))
    f = -s
    north = np.array([0, 0, 1.0]) - s[2] * s
    north /= np.linalg.norm(north)
    east = np.cross(north, s)
    r = math.radians(roll) * (1 - float(smooth(t / 0.8)))
    up = north * math.cos(r) + east * math.sin(r)
    return s * (RADIUS + h), f, np.cross(f, up), up, h


def smooth_ocean(a, level, lat):
    """Return the window `a` (BGR) of a far level with the colour of the open sea smoothed: no dark band along the coasts; lakes are left alone."""
    a = a.astype(np.float32)
    water = ((a[..., 0] > a[..., 2] * 1.35) & (a.mean(-1) < 95)).astype(np.uint8)
    water = cv2.morphologyEx(water, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, st, _ = cv2.connectedComponentsWithStats(water, connectivity=4)
    H, W = water.shape
    open_sea = (st[:, 4] > 20000) & ((st[:, 0] == 0) | (st[:, 1] == 0) | (st[:, 0] + st[:, 2] == W) | (st[:, 1] + st[:, 3] == H))
    open_sea[0] = False
    sea = open_sea[labels].astype(np.float32)
    sigma = 60.0 / (40075.0 / 2**level / 256 * math.cos(math.radians(lat)))
    f = max(1, int(sigma // 12))
    small = lambda q: cv2.resize(q, (W // f, H // f), interpolation=cv2.INTER_AREA)
    p = cv2.GaussianBlur(small(sea), (0, 0), sigma / f) + 1e-4
    li = cv2.GaussianBlur(small(a * sea[..., None]), (0, 0), sigma / f) / p[..., None]
    li = cv2.resize(li, (W, H), interpolation=cv2.INTER_CUBIC)  # the wide blur is computed small
    m = cv2.GaussianBlur(sea, (0, 0), 1.5)[..., None] * 0.86
    return np.clip(a * (1 - m) + li * m, 0, 255).astype(np.uint8)


class Earth:
    """The images of the Earth around a place, read from a folder made by `atelier satellite_tiles`.

    globe.jpg (the whole Earth, square Mercator map), n05.jpg … n14.jpg (windows; sea05.jpg … replace the far ones
    when they exist: `smooth_ocean`), bounds.json ({"centre": [lat, lon], "levels": {level: [x0, y0, x1, y1]}}) and,
    optionally, clouds.jpg (the clouds of the whole Earth, longitude from -180 to 180, latitude from 90 to -90).
    `sun`: (lat, lon) of the place where the sun is overhead."""

    def __init__(self, folder, sun):
        folder = folder if folder.endswith("/") else folder + "/"
        q = json.load(open(folder + "bounds.json"))
        self.centre = tuple(q["centre"])
        self.sun = vector(*sun)
        self.globe = cv2.imread(folder + "globe.jpg")
        if self.globe is None:
            raise SystemExit(f"missing picture of the whole Earth: {folder}globe.jpg\n(make it with: atelier satellite_tiles … --globe)")
        self.clouds = cv2.imread(folder + "clouds.jpg", cv2.IMREAD_GRAYSCALE) if os.path.exists(folder + "clouds.jpg") else None
        self.levels = {}
        self.add_levels(folder)
        z = min(self.levels)
        im, b = self.levels[z]
        g = self.globe
        x0, y0, x1, y1 = [int(v * g.shape[0]) for v in b]
        a = cv2.resize(g[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
        c = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
        # far away the windows take the tint of the whole Earth (same mean over the common area); near, they keep their own
        self.gain = np.clip((a.reshape(-1, 3).mean(0) + 8) / (c.reshape(-1, 3).mean(0) + 8), 0.6, 1.7)
        self.view = None

    def add_levels(self, folder, rank=0):
        """Add the windows of `folder` (its bounds.json); rank: 1, 2… for the windows of other places, laid over those of the same level."""
        folder = folder if folder.endswith("/") else folder + "/"
        for z, b in json.load(open(folder + "bounds.json"))["levels"].items():
            z = int(z)
            f = folder + ("sea%02d.jpg" if os.path.exists(folder + "sea%02d.jpg" % z) else "n%02d.jpg") % z
            if os.path.exists(folder + "n%02d.jpg" % z):
                self.levels[z + 0.001 * rank if rank else z] = (cv2.imread(f), b)

    def set_view(self, image, lat, lon, width_km):
        """Lay `image` (BGR, north up) on the ground, centred on (lat, lon) and `width_km` wide: it takes over from the satellite images at the end."""
        height_km = width_km * image.shape[0] / image.shape[1]
        k = 111.320 * math.cos(math.radians(lat))
        (x0, y0), (x1, y1) = mercator(lat + height_km / 2 / 110.574, lon - width_km / 2 / k), mercator(lat - height_km / 2 / 110.574, lon + width_km / 2 / k)
        self.view = (image, (x0, y0, x1, y1))


def _take(im, u, v, wrap=False):
    return cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE)


def _sun_in_the_lens(f, right, up, sun, w, hh, tg):
    """the sun and its reflections in the lens (blue anamorphic streak, halos, ghosts), only when it is in the field or close to it"""
    flare = np.zeros((hh, w, 3), np.float32)
    zs = float(sun @ f)
    if zs > 0.25:
        ex = float(sun @ right) / zs / tg
        ey = float(sun @ up) / zs / (tg * hh / w)
        vis = float(smooth((1.35 - max(abs(ex), abs(ey))) / 0.3))
        if vis > 0:
            q = w / 1920.0
            cx_, cy_ = (ex + 1) / 2 * w, (1 - ey) / 2 * hh
            yy, xx = np.mgrid[0:hh, 0:w].astype(np.float32)
            dx, dy = (xx - cx_) / q, (yy - cy_) / q
            r2 = dx * dx + dy * dy
            rr = np.sqrt(r2)
            g = 2600 * np.exp(-r2 / (2 * 9.0**2)) + 420 * np.exp(-r2 / (2 * 34.0**2)) + 120 * np.exp(-rr / 150.0) + 30 * np.exp(-rr / 520.0)
            flare += g[..., None] * np.float32([225, 240, 255]) / 255.0
            flare += (
                (150 * np.exp(-np.abs(dy) / 2.6) / (1 + (dx / 380.0) ** 2) + 14 * np.exp(-np.abs(dy) / 12.0) / (1 + (dx / 600.0) ** 2))[..., None]
                * np.float32([255, 150, 70])
                / 255.0
            )
            an = np.arctan2(dy, dx)
            flare += (80 * np.exp(-rr / 210.0) * np.abs(np.cos(an * 3 + 0.4)) ** 40)[..., None] * np.float32([235, 245, 255]) / 255.0
            for k_, ra, co_, fo_ in (
                (0.32, 34, (255, 190, 90), 20),
                (0.55, 12, (120, 255, 190), 26),
                (1.25, 70, (230, 150, 255), 11),
                (1.6, 120, (255, 200, 120), 8),
                (2.05, 46, (110, 200, 255), 14),
            ):
                gx_, gy_ = cx_ + (w / 2 - cx_) * k_ * 1.4, cy_ + (hh / 2 - cy_) * k_ * 1.4
                rg = np.hypot(xx - gx_, yy - gy_) / q
                flare += (fo_ * smooth((ra - rg) / 5.0) * (0.55 + 0.45 * smooth((rg - ra * 0.6) / (ra * 0.4))))[..., None] * np.float32(co_) / 255.0
            flare *= vis
    return flare


def render(camera, earth, W, H, speed=0.0, background=None):
    """Return the frame seen by `camera` = (position, forward, right, up, altitude in km): BGR uint8, W x H.

    speed: how much the logarithm of the altitude changes during the frame (a fast descent blurs the frame from its
    centre); background(directions): the sky behind the Earth, float32 (black without it)."""
    C, f, right, up, h = camera
    sun = earth.sun
    w, hh = int(W * OVERSAMPLING), int(H * OVERSAMPLING)
    tg = math.tan(FIELD / 2)
    x = (np.arange(w) + 0.5) / w * 2 - 1
    y = 1 - (np.arange(hh) + 0.5) / hh * 2
    X, Y = np.meshgrid(x * tg, y * tg * hh / w)
    d = f[None, None] + X[..., None] * right[None, None] + Y[..., None] * up[None, None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    b = d @ C
    disc = b * b - (C @ C - RADIUS * RADIUS)
    hit = disc > 0
    s = -b - np.sqrt(np.where(hit, disc, 0))
    P = C[None, None] + s[..., None] * d
    n = P / RADIUS
    la = np.arcsin(np.clip(n[..., 2], -1, 1))
    lo = np.arctan2(n[..., 1], n[..., 0])
    mx = lo / (2 * math.pi) + 0.5
    my = (1 - np.arcsinh(np.tan(np.clip(la, -1.48, 1.48))) / math.pi) / 2
    gx = np.hypot(np.gradient(mx, axis=1), np.gradient(my, axis=1)) * OVERSAMPLING
    Lp = np.where(hit, -np.log2(np.maximum(256 * gx, 1e-12)), 0.0)  # the tile level that suits each pixel
    g = earth.globe
    ground = _take(g, mx * g.shape[1] - 0.5, my * g.shape[0] - 0.5, True).astype(np.float32)
    pole = smooth((np.abs(np.degrees(la)) - 80) / 4)[..., None]
    ground = ground * (1 - pole) + np.float32([236, 233, 228]) * pole
    sea = np.clip((ground[..., 0] - ground[..., 2] * 1.15 - 4) / 22, 0, 1) * np.clip(1 - ground.mean(-1) / 120, 0, 1)  # the ocean: blue and dark
    rest = np.ones((hh, w), np.float32)
    acc = np.zeros((hh, w, 3), np.float32)
    if earth.view is not None:
        im, (x0, y0, x1, y1) = earth.view
        u = (mx - x0) / (x1 - x0) * im.shape[1] - 0.5
        v = (my - y0) / (y1 - y0) * im.shape[0] - 0.5
        edge = np.clip(np.minimum(np.minimum(u, im.shape[1] - 1 - u), np.minimum(v, im.shape[0] - 1 - v)) / 160.0, 0, 1)
        edge = edge * edge * (3 - 2 * edge)
        al = (edge * np.clip((Lp - VIEW_LEVEL) / 0.8, 0, 1) * hit).astype(np.float32)
        if al.max() > 0:
            acc += al[..., None] * _take(im, u, v).astype(np.float32)
            rest *= 1 - al
            sea *= 1 - al
    for z in sorted(earth.levels, reverse=True):
        im, (x0, y0, x1, y1) = earth.levels[z]
        u = (mx - x0) / (x1 - x0) * im.shape[1] - 0.5
        v = (my - y0) / (y1 - y0) * im.shape[0] - 0.5
        edge = np.clip(np.minimum(np.minimum(u, im.shape[1] - 1 - u), np.minimum(v, im.shape[0] - 1 - v)) / 90.0, 0, 1)
        al = (edge * np.clip((Lp - (z - 0.8)) / 0.6, 0, 1) * hit).astype(np.float32)
        if al.max() <= 0:
            continue
        k = float(np.clip((9.5 - z) / 4.0, 0, 1))
        c = _take(im, u, v).astype(np.float32) * (1 + (earth.gain - 1) * k)
        a = al * rest
        acc += a[..., None] * c
        rest *= 1 - al
        sea *= 1 - al
        if rest.max() < 0.004:
            break
    ground = acc + rest[..., None] * ground
    # light: day, soft terminator, veil of the atmosphere, glint on the water, clouds and their shadow
    centre = vector(*earth.centre)
    cs = n @ sun
    ref = max(float(centre @ sun), 0.05)  # the light is set for the place: by day there, whatever the hour
    day = smooth((cs + 0.08) / 0.42)
    shade = np.clip(0.18 + 0.82 * np.clip(cs, 0, 1) ** 0.55 / ref**0.55, 0, 1.12) * day
    far = float(smooth((math.log(h) - math.log(300.0)) / (math.log(2500.0) - math.log(300.0))))  # 0 near the ground, 1 in space
    cloudy = far > 0 and earth.clouds is not None
    if cloudy:
        nu = earth.clouds
        un = (lo / (2 * math.pi) + 0.5) * nu.shape[1] - 0.5
        vn = (0.5 - la / math.pi) * nu.shape[0] - 0.5
        dist = np.arccos(np.clip(n @ centre, -1, 1)) * RADIUS
        clear = 0.25 + 0.75 * smooth((dist - 250) / 900)  # fewer clouds over the place
        share = float(smooth((math.log(h) - math.log(900.0)) / (math.log(6000.0) - math.log(900.0))))
        c0 = _take(nu, un, vn, True).astype(np.float32) / 255
        c1 = _take(nu, un - 5, vn - 1.0, True).astype(np.float32) / 255
        an = np.clip((c0 - 0.12) / 0.62, 0, 1) ** 1.15 * clear * share
        ao = np.clip((c1 - 0.12) / 0.62, 0, 1) * clear * share
        ground = ground * (1 - 0.42 * ao[..., None])
    v = -d
    rfl = 2 * (n @ sun)[..., None] * n - sun
    sp = np.clip(np.sum(rfl * v, -1), 0, 1) ** 24 * sea * far
    col = ground * shade[..., None] + np.float32([84, 104, 118]) * sp[..., None] * day[..., None]
    if cloudy:
        col = col * (1 - an[..., None]) + np.float32([248, 246, 242]) * (an * np.clip(0.25 + 0.85 * np.clip(cs, 0, 1) ** 0.5, 0, 1.05) * day)[..., None]
    mu = np.clip(-np.sum(d * n, -1), 0.02, 1)
    veil = (1 - np.exp(-(0.035 + 0.075 * far) / mu)) * day
    col = col * (1 - veil[..., None]) + np.float32([255, 190, 140]) * veil[..., None]
    col *= 1.12 - 0.12 * far
    # space: the line of the atmosphere at the limb
    pc = np.sqrt(np.maximum(C @ C - b * b, 0))
    tang = C[None, None] - b[..., None] * d
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True)
    jt = smooth((tang @ sun + 0.1) / 0.4)
    halo = np.exp(-np.clip(pc - RADIUS, 0, None) / 55.0) * jt * far
    sky = background(d) if background else np.zeros((hh, w, 3), np.float32)
    sky = sky + np.float32([255, 170, 95]) * halo[..., None] * 0.95
    lim = np.clip((np.sqrt(np.maximum(disc, 0)) / RADIUS) * 60, 0, 1)[..., None]  # the edge of the disc is softened
    o = np.where(hit[..., None], col * lim + np.float32([255, 170, 95]) * (1 - lim) * day[..., None] * 0.55 * far, sky)
    o = o + _sun_in_the_lens(f, right, up, sun, w, hh, tg)
    scale = math.exp(speed * 0.30)
    if scale > 1.004:  # a fast descent: the frame is blurred from its centre
        acc = np.zeros_like(o)
        nk = 9
        for k_ in range(nk):
            z_ = 1 + (scale - 1) * k_ / (nk - 1)
            acc += cv2.warpAffine(
                o, np.float32([[z_, 0, (1 - z_) * w / 2], [0, z_, (1 - z_) * hh / 2]]), (w, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        o = acc / nk
    o = cv2.resize(np.clip(o, 0, 4000), (W, H), interpolation=cv2.INTER_AREA)
    return np.clip(o, 0, 255).astype(np.uint8)
