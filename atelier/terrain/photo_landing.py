"""A 3D flight that lands exactly on a real photo: at the last frame, the rendered landscape IS the photo.

    atelier photo_landing SCENE [--renders DIR] [--output DIR] [--size 1920x1080] [--frames 0:300] [--redo] [--threads 4]

A flight over the real terrain is rendered by Blender with a transparent sky (blender/terrain/landscape.py,
"transparent_sky"), possibly one frame out of two or four. This tool finishes each frame of the film:

  1. the render, taken from the nearest rendered frames and put back in place through the real terrain;
  2. its colours matched to the photo, measured at the frame where render and photo show the same thing;
  3. the sky of the photo behind the terrain, held at the right direction, its missing part continued;
  4. the photo itself dressing the terrain wherever the flight sees it from nearly the same angle; at the frame of
     the photo, everywhere: the 3D has become the photo;
  5. the foreground of the photo (a fence, a bush) standing at its distance: the camera passes it or joins it;
  6. trails drawn as dots lying on the ground.

A flight may start on one photo and land on another: give both, each with its frame.

Reads, in the film folder:
  work/scenes/SCENE.json         the scenario of the render, plus the "landing" settings below
  work/views3d/PHOTO.json        where each photo was taken (`atelier viewpoint`), unless the scenario gives its "pose"
  originals/PHOTO.*              the photos
  work/3d/SCENE/i0000.png        the rendered frames, RGBA (another folder: --renders)
and the terrain of the scenario ("data": a folder of data/ with elevation.npy and frame.json).
Writes visuals/sequences/SCENE/i0000.jpg (another folder: --output); a frame that exists is kept unless --redo.
`--frames`: "first:last" (last excluded) or a list "0,4,8".

The "landing" settings of the scenario (only "photos" is required; defaults in brackets):
  "photos"      [{"photo": NAME, "frame": n, …}, …]: one or two photos, in the order of the flight, with for each
                "pose"        the viewpoint, instead of work/views3d/NAME.json
                "foreground"  {"distance": km, "line": [[x %, y %], …] under which everything is near, "feather": % [required],
                              "opacity": [near km, far km] over which it fades as the camera moves away [0.12, 0.45],
                              "extra": [{"distance", "opacity", "hole": polygon in pixels of the photo reduced to 1200 wide}]}
                "wide"        true: the foreground is stretched from one edge of the frame to the other (see "wide")
                "open_water"  {"shore": row of the waterline, fraction of the height, "fringe": row where its fringe of
                              trees starts, "shift", "fold": fractions of the width}: the water of the photo arrives at
                              the very end, all at once, stretched to the bottom of the frame
  "sky_distance"  distance (km) at which the sky of the photo is held [required]
  "trails"      [{"points": [[x, y], …] in km, "spacing": km between two samples [0.003]}]
  "water_level"  altitude (km) of a lake or the sea; "water_colours": per photo, [near colour, far colour] (BGR)
  "water_fade"  [frames] over which the open water arrives [1, 16]
  "fade"        [frames from the photo] over which the photo settles [1, 8]; "late": [frames] the last photo does not
                settle by patches long before; "side_fade": width of the soft sides of the photo far from its frame
  "steps"       samples of the march to the ground [420]; given, distant trees keep a true far distance
  "map_end"     [km, km]: ground that Blender prolongs to infinity yields to the haze; "photo_low": 1 = the haze stays under the photo
  "min_elevation"  degrees above the horizon under which the sky of the photo is not trusted [1.2]
  "sky_edge"    pixels eaten around the ridge before the sky of the photo is measured [9]
  "dark_ridge"  1 = the bright sky of the photo is never painted under the ridge
  "clean_edge"  1 = where the render rises above the terrain (trees), the photo shows only its sky
  "photo_far", "photo_near"  [km, km] beyond which and km under which the photo does not dress the ground
  "foreground_frames"  [frames] over which the foregrounds fade; "trim": pixels eaten around them [none]
  "wide"        row (fraction of the height) of the stretched foreground
  "rock"        0-1: dark volcanic ground kept neutral near the camera; "cone": [x, y, radius km] limits it to a cone
  "ochre"       0-1: orange soils brought back to dry straw
  "grounds"     {"near_range", "gain", "gamma", "share", "frames", "raw", "plain_range", "plain_colour", "plain_share",
                "mean", "contrast", "keep", "dry", "dry_frames", "veil"}: the near forest and the far plain, and the
                patches of a dry season
  "blue_air"    [colour, range km, exponent, [frame, frame]]: the blue-grey of distant mountains in full daylight
  "evening_sky"  [[degrees above the horizon, colour], …] between two photos; "real_sky_frames": [frames] [18, 70]

As a library: `Scene(scenario, …)` then `compose(scene, frame, W, H)` returns the finished frame (BGR, uint8).
"""

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from atelier import paths, project
from atelier.terrain.sight import Terrain, depth, photo_camera, scene_camera, to_image

GREY = np.float32([0.114, 0.587, 0.299])  # luminance of a BGR colour


def smooth(x, a, b):
    """Return 0 below a, 1 above b, and a smooth step in between (numbers or arrays)."""
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def _noise_1d(n):
    r = np.random.default_rng(4)
    return sum(np.interp(np.arange(n), np.linspace(0, n, c), r.normal(size=c)) * k for c, k in ((60, 0.5), (200, 0.35), (700, 0.25))).astype(np.float32)


def read_photo(path):
    """Return the photo as a BGR array, turned the way its metadata says."""
    return np.ascontiguousarray(np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))[..., ::-1])


def resample(points, spacing):
    """Return the polyline `points` [[x, y], …] (km) sampled every `spacing` km: array (n, 2)."""
    g = np.array(points, float)
    l = np.r_[0, np.cumsum(np.hypot(*np.diff(g, axis=0).T))]
    t = np.arange(0, l[-1], spacing)
    return np.stack([np.interp(t, l, g[:, 0]), np.interp(t, l, g[:, 1])], 1)


class Photo:
    """A located photo of the landing: its picture, its camera, its sky alone and continued, its foreground masks."""

    def __init__(self, scene, entry, picture, pose):
        q = scene.q
        self.name, self.frame = entry["photo"], entry["frame"]
        self.entry = entry
        self.open_water = entry.get("open_water")
        self.wide = bool(entry.get("wide"))
        self.min_elevation = q.get("min_elevation", 1.2)
        self.pose = pose
        self.camera = photo_camera(pose)
        self.im = picture
        self.h, self.w = picture.shape[:2]
        W = 960
        H = int(W * self.h / self.w)
        self.z, v = depth(scene.terrain, self.camera, W, H)
        b = cv2.resize(self.im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        # the sky alone: above the true terrain; behind the mountain, the tint of the sky next to it is continued
        e = q.get("sky_edge", 9)
        sky = cv2.erode(np.isinf(self.z).astype(np.uint8), np.ones((e, e), np.uint8)).astype(bool)
        el = np.degrees(np.arcsin(v[..., 2]))
        az = np.degrees(np.arctan2(v @ np.float32(self.camera["b"][1]), v @ np.float32(self.camera["b"][0])))
        k = sky
        self.el_range = (float(np.percentile(el[k], 2)), float(np.percentile(el[k], 98)))
        self.az_range = (float(np.percentile(az[k], 2)), float(np.percentile(az[k], 98)))
        F = self._features(el[k], az[k])
        Y = b[k]
        w = np.ones(len(Y))
        for _ in range(6):
            M = np.linalg.solve((F * w[:, None]).T @ F + np.eye(F.shape[1]) * len(Y) * 1e-4, (F * w[:, None]).T @ Y)
            err = np.linalg.norm(Y - F @ M, axis=1)
            w = 1 / (1 + (err / 14) ** 2)
        self.gradient_model = M.astype(np.float32)
        back = self.gradient(el, az)
        cf = sky.astype(np.float32)
        rest = (b - back) * cf[..., None]
        num, den = 0, 1e-4
        for sigma, weight in ((8, 1.0), (30, 0.05), (90, 0.002)):
            num = num + weight * cv2.GaussianBlur(rest, (0, 0), sigma)
            den = den + weight * cv2.GaussianBlur(cf, (0, 0), sigma)
        back = back + num / np.asarray(den)[..., None]
        m = cv2.GaussianBlur(cv2.erode(sky.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.2)
        self.sky_mask = np.minimum(m, sky)
        fg = entry["foreground"]
        self.foreground_distance = fg["distance"]
        X = np.arange(self.w // 2) * 200 / self.w
        ly = np.interp(X, [p[0] for p in fg["line"]], [p[1] for p in fg["line"]])
        Yq = np.arange(self.h // 2)[:, None] * 200 / self.h
        self.near = np.uint8(255 * smooth(Yq - ly[None] + _noise_1d(self.w // 2)[None] * fg["feather"], -fg["feather"], fg["feather"]))
        self.foregrounds = [(fg["distance"], self.near, tuple(fg.get("opacity", (0.12, 0.45))), 1)]
        for extra in fg.get("extra", []):
            m2 = np.full((self.h // 2, self.w // 2), 255, np.uint8)
            cv2.fillPoly(m2, [np.int32(np.float32(extra["hole"]) * self.w / 2 / 1200)], 0)
            m2 = cv2.GaussianBlur(m2, (0, 0), 2.2)
            self.foregrounds.append((extra["distance"], m2, tuple(extra["opacity"]), 0))
            self.foregrounds[0] = (self.foregrounds[0][0], np.minimum(self.near, 255 - m2), *self.foregrounds[0][2:])
            self.near = np.maximum(self.near, m2)
            self.sky_mask = np.minimum(self.sky_mask, 1 - cv2.resize(m2, (W, H), interpolation=cv2.INTER_AREA) / 255.0)
        k = cv2.resize(self.sky_mask, (self.w // 2, self.h // 2), interpolation=cv2.INTER_LINEAR)[..., None]
        self.sky = np.clip(
            cv2.resize(self.im, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA) * k
            + cv2.resize(back, (self.w // 2, self.h // 2), interpolation=cv2.INTER_LINEAR) * (1 - k),
            0,
            255,
        ).astype(np.uint8)
        self.colour_match = None
        self._no_sky = None
        self._not_sky = None

    def _features(self, el, az):
        e = np.clip(el, max(self.min_elevation, self.el_range[0]), self.el_range[1])
        e = (e - self.el_range[0]) / (self.el_range[1] - self.el_range[0])
        a = np.clip(az, *self.az_range)
        a = ((a - self.az_range[0]) / (self.az_range[1] - self.az_range[0]) - 0.5) * np.clip((175 - np.abs(az)) / 80, 0, 1)
        return np.stack([np.ones_like(e), e, e * e, np.exp(-e * 6), a, a * e], -1).astype(np.float32)

    def gradient(self, el, az):
        """Return the smooth gradient of this photo's sky at elevations `el` and azimuths `az` from its axis (degrees)."""
        return np.clip(self._features(el, az) @ self.gradient_model, 0, 255).astype(np.float32)

    def without_sky(self):
        """mask of the foreground that does not take along the sky and the water seen between its posts and stems"""
        if self._no_sky is None:
            i = cv2.resize(self.im, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
            self._no_sky = np.uint8(255 * (1 - smooth(i[..., 0] - i[..., 2], 4, 22) * smooth(i.mean(-1), 70, 110)))
        return self._no_sky

    def not_sky(self):
        """1 on the dark terrain of the photo, 0 on its bright sky (edge pulled in by a few pixels)"""
        if self._not_sky is None:
            i = cv2.resize(self.im, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA).astype(np.float32).mean(-1)
            self._not_sky = cv2.GaussianBlur(cv2.erode((i < 165).astype(np.float32), np.ones((9, 9), np.uint8)), (0, 0), 2)
        return self._not_sky


class Scene:
    """A landing: the scenario, the terrain, the photos, the trails and the rendered frames.

    `scenario`: the dict of the scene (with "camera" and "landing"); `renders`: folder of the RGBA frames i0000.png;
    `terrain`: a sight.Terrain (default: the "data" folder of the scenario under data/); `picture(name)` returns a photo
    as a BGR array and `pose(name)` its viewpoint (defaults: originals/ and work/views3d/ of the film folder)."""

    def __init__(self, scenario, renders, terrain=None, picture=None, pose=None):
        self.scenario = scenario
        self.keys = scenario["camera"]
        self.q = scenario["landing"]
        self.cone = self.q.get("cone")
        self.terrain = terrain or Terrain.of_folder(f"{paths.DATA}/{scenario['data']}")
        self.renders = renders
        self.far = 99
        picture = picture or film_picture
        pose = pose or film_pose
        self.photos = [Photo(self, e, picture(e["photo"]), e.get("pose") or pose(e["photo"])) for e in self.q["photos"]]
        self.trails = [resample(t["points"], t.get("spacing", 0.003)) for t in self.q.get("trails", [])]

    def render(self, n):
        f = f"{self.renders}/i{n:04d}.png"
        return cv2.imread(f, cv2.IMREAD_UNCHANGED) if os.path.exists(f) else None

    def frames(self):
        """Return the numbers of the rendered frames, sorted."""
        return sorted(int(os.path.basename(f)[1:5]) for f in glob.glob(self.renders + "/i????.png"))


def film_picture(name):
    """Return the photo `name` of originals/ in the film folder."""
    found = glob.glob(f"{project.D}/originals/{name}.*")
    if not found:
        raise SystemExit(f"missing photo: {project.D}/originals/{name}.*")
    return read_photo(found[0])


def film_pose(name):
    """Return the viewpoint of the photo `name`: work/views3d/NAME.json of the film folder (`atelier viewpoint`)."""
    f = f"{project.D}/work/views3d/{name}.json"
    if not os.path.exists(f):
        raise SystemExit(f"missing viewpoint: {f}\n(locate the photo with: atelier viewpoint {name} …)")
    return json.load(open(f))


def _features(r, z):
    r = r.astype(np.float32) / 255
    h = np.exp(-np.where(np.isfinite(z), z, 60) / 12)[..., None].astype(np.float32)
    o = np.ones_like(h)
    return np.concatenate([r, r * r * 0.5, r * (1 - h), o, (1 - h)], -1)


def colour_match(scene, photo):
    """Return the colour correspondence render -> photo (matrix 11 x 3), measured at the rendered frame where both coincide."""
    if photo.colour_match is not None:
        return photo.colour_match
    n = min(scene.frames(), key=lambda i: abs(i - photo.frame))
    r = scene.render(n)
    W, H = 480, 270
    c = scene_camera(scene.keys, n)
    z, v = depth(scene.terrain, c, W, H)
    r = cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA)
    P = np.float32(c["o"]) + v * np.where(np.isfinite(z), z, 1)[..., None]
    x, y, zz = to_image(photo.camera, P - np.float32(photo.camera["o"]), photo.w, photo.h)
    im = cv2.resize(photo.im, (photo.w // 8, photo.h // 8), interpolation=cv2.INTER_AREA)
    b = cv2.remap(im, np.float32(x / 8), np.float32(y / 8), cv2.INTER_LINEAR)
    k = np.isfinite(z) & (z > 0.12) & (r[..., 3] > 250) & (x > 0) & (x < photo.w) & (y > 0) & (y < photo.h)
    a = cv2.GaussianBlur(r[..., :3], (0, 0), 2.5)
    b = cv2.GaussianBlur(b, (0, 0), 2.5)
    F = _features(a, z)[k]
    Y = b[k].astype(np.float32) / 255
    w = np.ones(len(Y))
    scene.far = min(scene.far, float(np.percentile(z[k], 97)))
    L = np.diag([0.05] * 9 + [1e-3] * 2) * len(Y) * 0.1
    identity = np.zeros((11, 3))
    identity[:3] = np.eye(3)
    for _ in range(5):
        M = identity + np.linalg.solve((F * w[:, None]).T @ F + L, (F * w[:, None]).T @ (Y - F @ identity))
        e = np.linalg.norm(Y - F @ M, axis=1)
        w = 1 / (1 + (e / 0.08) ** 2)
    photo.colour_match = M.astype(np.float32)
    return photo.colour_match


def _dilated(z, px=None):
    """What rises above the terrain (trees, rocks) takes its distance; px = focal in pixels: a 12 m tree only rises by a few pixels far away, the rest is a true distance."""
    f = np.where(np.isfinite(z), z, 0).astype(np.float32)
    g = f.copy()
    for i in range(10):
        d = cv2.dilate(g, np.ones((3, 3), np.uint8))
        if px:
            d = np.where(0.012 * px / np.maximum(d, 1e-3) + 1 > i, d, 0)
        g = np.where(g > 0, g, d)
    return np.where(g > 0, g, 200.0 if px else 40.0)  # beyond the map: in the haze


def _nearest(z):
    """The sky takes the distance of the nearest terrain in the image: put back from one frame to the next, the ridge keeps its edge."""
    f = np.isfinite(z)
    if not f.any():
        return np.full_like(z, 40.0)
    _, l = cv2.distanceTransformWithLabels((~f).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    t = np.zeros(l.max() + 1, np.float32)
    t[l[f]] = z[f]
    return np.where(f, z, t[l]).astype(np.float32)


_PATCHES = []


def _patches():
    """soft noise with no direction and no seam, mean 0, standard deviation 1/3"""
    if not _PATCHES:
        r = np.random.default_rng(8)
        n = 1024
        fy = np.fft.fftfreq(n, 1 / n)[:, None]
        fx = np.fft.rfftfreq(n, 1 / n)[None]
        k = np.hypot(fx, fy)
        q = np.fft.irfft2(np.fft.rfft2(r.standard_normal((n, n))) * np.where(k > 1.5, k, 1e9) ** -1.5 * np.exp(-((k / 160) ** 2)), s=(n, n))
        _PATCHES.append(np.clip(q / q.std() / 3, -1, 1).astype(np.float32))
    return _PATCHES[0]


def _settled(n, photo):
    return 1 - float(smooth(abs(n - photo.frame), 0, 8))


def compose(scene, n, W=1920, H=1080, overlay=None):
    """Return the finished frame `n` of the landing `scene`, W x H, BGR uint8.

    `overlay(scene, camera, n, image, z, W, H)`, if given, draws over the float image before it is rounded (birds, a boat)."""
    S = smooth
    q_ = scene.q
    c = scene_camera(scene.keys, n)
    w2, h2 = W // 2, H // 2
    z, v = depth(scene.terrain, c, w2, h2, n=q_.get("steps", 420))
    g = lambda a, i=cv2.INTER_LINEAR: cv2.resize(a.astype(np.float32), (W, H), interpolation=i)
    o = np.float32(c["o"])
    zd = _dilated(z, c["f"] * w2 * 0.3 if q_.get("steps") else None)
    Pt = o + v * zd[..., None]
    Pr = o + v * _nearest(z)[..., None]
    # 1. the render, taken from the nearest rendered frames and put back exactly through the terrain
    I = scene.frames()
    a = max([i for i in I if i <= n], default=I[0])
    b = min([i for i in I if i >= n], default=I[-1])
    R = 0
    tot = 0
    AL = 0
    pile = []
    for k in sorted({a, b}):
        q = 1.0 if a == b else (1 - abs(n - k) / (b - a))
        r = scene.render(k)
        if r.shape[1] != W:
            r = cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA if r.shape[1] > W else cv2.INTER_CUBIC)
        val = np.ones((H, W), np.float32)
        if k != n:
            ck = scene_camera(scene.keys, k)
            x, y, _ = to_image(ck, Pr - np.float32(ck["o"]), W, H)
            val = g(S(np.minimum(np.minimum(x, W - 1 - x) / W, np.minimum(y, H - 1 - y) / H), 0.0, 0.02))
            r = cv2.remap(r, g(x), g(y), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        pile.append([k, q, r, val])
    if len(pile) == 2:  # what rises above the terrain (trees, rocks) is registered from one frame to the other before the blend
        (ka, qa, ra, va), (kb, qb, rb, vb) = pile
        fw = 1280
        fh = fw * H // W
        grey = lambda r: cv2.cvtColor(cv2.resize(r[..., :3], (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(grey(ra), grey(rb), None)
        mx_ = 0.02 * fw
        no_ = np.linalg.norm(fl, axis=-1, keepdims=True)
        fl = fl * np.minimum(1, mx_ / np.maximum(no_, 1e-3))
        fl = cv2.GaussianBlur(fl, (0, 0), 1.5) * cv2.GaussianBlur(cv2.resize(np.minimum(va, vb), (fw, fh)), (0, 0), 6)[..., None]
        fl = cv2.resize(fl, (W, H)) * (W / fw)
        X_, Y_ = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        pile[0][2] = cv2.remap(ra, X_ - qb * fl[..., 0], Y_ - qb * fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        pile[1][2] = cv2.remap(rb, X_ + qa * fl[..., 0], Y_ + qa * fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    for k, q, r, val in pile:
        q = (q * (1e-3 + val))[..., None]
        r = r.astype(np.float32)
        R = R + q * r[..., :3] * r[..., 3:] / 255
        AL = AL + q * r[..., 3:] / 255
        tot = tot + q
    R, AL = R / tot, np.clip(AL / tot, 0, 1)
    R = np.where(AL > 0.002, R / np.maximum(AL, 0.002), 0)
    R = np.clip(R, 0, 255)
    if q_.get("map_end"):  # the water or the plain that Blender prolongs to infinity yields to the haze
        fi = np.isfinite(z).astype(np.uint8)
        near_ = cv2.dilate(np.where(np.isfinite(z) & (z < q_["map_end"][0] * 0.5), 1, 0).astype(np.uint8), np.ones((41, 41), np.uint8))
        cut = ((fi == 0) & (near_ == 0)).astype(np.float32)
        AL = AL * (1 - g(cv2.GaussianBlur(cut, (0, 0), 1.5)))[..., None]
    # 2. colours matched to the photo that is nearest in time
    F = scene.photos
    pt = [1.0] if len(F) == 1 else [1 - float(S(n, F[0].frame + 30, F[1].frame - 60)), float(S(n, F[0].frame + 30, F[1].frame - 60))]
    zg = g(zd)
    [colour_match(scene, q) for q in F]
    fe = _features(R, np.minimum(zg, scene.far))
    X = sum(p * (fe @ colour_match(scene, q)) for p, q in zip(pt, F) if p > 0)
    X = np.clip(X, 0, 1) * 255
    lum = lambda a: (a @ GREY)[..., None]
    X = 0.85 * X + 0.15 * np.clip(R * (lum(X).mean() / max(1, lum(R).mean())), 0, 255)
    pr = (1 - S(zg, 3, 8))[..., None] * q_.get("rock", 0)
    pr = pr * (float(S(n - F[0].frame, 8, 60)) if len(F) > 1 else 1.0)
    cn = scene.cone
    pr = pr if cn is None else (q_["rock"] * (1 - S(g(np.hypot(Pt[..., 0] - cn[0], Pt[..., 1] - cn[1])), cn[2] * 0.75, cn[2] * 1.25)))[..., None]
    X[..., 0:1] = np.where(X[..., 0:1] > X[..., 1:2] * 1.03 + 3, X[..., 0:1] * (1 - pr) + (X[..., 1:2] * 1.03 + 3) * pr, X[..., 0:1])
    lx = lum(X)
    so = pr * (1 - S(lx, 35, 85))
    X = X * (1 - so * 0.9) + lx * np.float32([1.02, 1.0, 1.0]) * so * 0.9
    mx = X.max(-1, keepdims=True)
    sa = (mx - X.min(-1, keepdims=True)) / np.maximum(mx, 1)
    cy = S(np.minimum(X[..., :1], X[..., 1:2]) - X[..., 2:], 2, 14) * pr
    X = X * (1 - cy) + lx * cy
    no = pr * (1 - S(sa, 0.22, 0.42))
    lx = lum(X)
    target = np.where(lx < 30, lx, 30 + (lx - 30) * 0.62)
    target = np.where(target > 84, 84 + (target - 84) * 0.35, target)
    X = X * (1 - no + no * target / np.maximum(lx, 1))
    X = X + no * 13 * (1 - X / 255)
    if q_.get("ochre"):
        ro = S(X[..., 2:] - X[..., 1:2], 0, 10) * (X[..., :1] > X[..., 1:2] * 0.93)
        X[..., :1] = X[..., :1] * (1 - ro) + np.minimum(X[..., :1], X[..., 1:2] * 0.93) * ro
        X[..., 2:] = X[..., 2:] * (1 - ro * 0.06)  # mauve soils -> grey straw
    if q_.get("ochre"):  # orange soils brought back to the dry straw of the photo
        mx = X.max(-1, keepdims=True)
        sa = (mx - X[..., :1]) / np.maximum(mx, 1)
        kk = S(sa, 0.22, 0.45) * (X[..., 2:] > X[..., 1:2]) * q_["ochre"]
        lx = lum(X)
        X = X * (1 - kk) + (lx * np.float32([0.80, 0.99, 1.08]) + (X - lx) * 0.25) * kk
    if q_.get("rock"):  # the shadow keeps the grain of the scoria
        lr = lum(R)
        so_ = (1 - S(lr, 30, 46)).astype(np.float32)
        fl = lambda a_: cv2.GaussianBlur(a_, (0, 0), W / 240)[..., None]
        lb = fl(lr * so_) / np.maximum(fl(so_), 0.02)
        sh = so_ * S(fl(so_), 0.45, 0.9) * (pr / max(1e-3, q_["rock"]))
        X = X * (1 + sh * (np.clip((lr + 2) / (lb + 2), 0.72, 1.3) ** 1.9 - 1)) + sh * 8 * np.float32([1.10, 1.0, 0.93])
    grounds = q_.get("grounds")
    level = q_.get("water_level")
    land = 1.0 if level is None else S(g(scene.terrain.altitude(Pt[..., 0], Pt[..., 1])), level + 0.0004, level + 0.003)[..., None]  # 1 on land, 0 on the water
    if grounds:  # two grounds read on the photo: the near forest (tint of the render, gains) and the far plain (grey brown, veiled with blue by the distance)
        hc = 1.0 if cn is None else S(g(np.hypot(Pt[..., 0] - cn[0], Pt[..., 1] - cn[1])), cn[2] * 0.75, cn[2] * 1.25)[..., None]  # outside the scoria cone
        if grounds.get("raw"):
            X = X * (1 - hc) + R * hc
        water_ = S(X[..., :1] - X[..., 2:], 14, 34) * S(zg, 2.0, 4.0)[..., None]
        T0 = 1 - float(S(n, *grounds["frames"])) if grounds.get("frames") else 1.0
        pf = (1 - S(zg, *grounds["near_range"]))[..., None] * grounds.get("share", 0.85) * T0
        pf = pf * land
        fo_ = np.clip(255 * (R / 255 * np.float32(grounds["gain"])) ** grounds.get("gamma", 0.85), 0, 255)
        X = X * (1 - pf) + fo_ * pf
        pl = S(zg, *grounds["plain_range"])[..., None] * (1 - water_) * grounds.get("plain_share", 0.9) * hc * land * (0.35 + 0.65 * T0)
        lx = lum(X)
        target = np.float32(grounds["plain_colour"])
        lc = float(target @ GREY)
        mo = grounds.get("mean", 105.0)
        cc = target * (lc + (lx - mo) * grounds.get("contrast", 0.55)) / lc
        X = X * (1 - pl) + np.clip(cc + (X - lx) * grounds.get("keep", 0.22), 0, 255) * pl
    if grounds and grounds.get(
        "dry"
    ):  # dry season: the forest is not of a single green; straw, olive and grey mix in patches, the air veils the hollows with the distance
        gx, gy = g(Pt[..., 0]), g(Pt[..., 1])
        pl_ = _patches()
        nz = sum(
            k_ * cv2.remap(pl_, np.float32(gx * e_ % 1024), np.float32(gy * e_ % 1024), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            for k_, e_ in ((0.5, 260.0), (0.3, 900.0), (0.35, 3300.0))
        )[..., None]
        green = S(X[..., 1:2] - np.maximum(X[..., :1], X[..., 2:] * 0.96), 0, 10) * (1 - water_) * land
        lx = lum(X)
        lg = cv2.GaussianBlur(lx, (0, 0), W / 300)[..., None]
        dry_ = np.clip(0.5 + 0.9 * nz, 0, 1)
        co = np.float32([0.66, 1.02, 0.99]) * (1 - dry_) + np.float32([0.60, 0.97, 1.24]) * dry_
        ly = (lg + (lx - lg) * 0.80) * (0.86 + 0.34 * dry_)
        ks = 1 - float(S(n, *grounds["dry_frames"])) if grounds.get("dry_frames") else 1.0
        green = green * ks
        X = X * (1 - green * grounds["dry"]) + (ly * co * 0.80 + (X - lx) * 0.20 + 6) * green * grounds["dry"]
        veil = (1 - np.exp(-np.maximum(zg - 0.15, 0) / grounds.get("veil", 5.0)))[..., None] * 0.55 * (1 - water_) * land * ks
        X = X * (1 - veil) + np.float32([150, 146, 136]) * veil
    if q_.get("water_colours"):  # the tint of the water comes from the photos, its drawing from the render
        ce, cl = (sum(p * np.float32(c_[k_]) for p, c_ in zip(pt, q_["water_colours"])) for k_ in (0, 1))
        lr = lum(R)
        lb = cv2.GaussianBlur(lr, (0, 0), W / 40)[..., None]
        lo_ = S(zg, 1.0, 26.0)[..., None]
        cw = (ce * (1 - lo_) + cl * lo_) * np.clip(lr / np.maximum(lb, 1), 0.6, 1.6) ** (1.4 * (1 - S(zg, 2.0, 12.0))[..., None])
        X = X * land + cw * (1 - land)
    # 3. the sky of the photo, at infinity or at the distance of the subject
    el = np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))
    C = 0
    mph = np.zeros_like(el)
    for p, q in zip(pt, F):
        if p <= 0:
            continue
        Dq = q_["sky_distance"]
        d = o + v * (Dq / np.maximum(0.3, v @ np.float32(q.camera["b"][0])))[..., None] - np.float32(q.camera["o"])
        x, y, zz = to_image(q.camera, d, q.w, q.h)
        tq = 1 - float(S(abs(n - q.frame), 1, 8))
        edge = np.minimum(np.minimum(x, q.w - x) / q.w, y / q.h)
        bx_ = 0.16 + max(0, q_.get("side_fade", 0) - 0.16) * float(S(abs(n - q.frame), 2, 30))
        m = np.where(zz > 0, np.maximum(np.minimum(S(edge, 0, 0.16), S(np.minimum(x, q.w - x) / q.w, 0, bx_)), tq * (edge > -0.001)), 0)
        im = cv2.remap(q.sky, g(x) / 2, g(y) / 2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        m = m * (1 - (cn is None) * q_.get("rock", 0) * (1 - S(el, 1.0, 5.0)) * float(S(abs(n - q.frame), 10, 40)))
        m = m * ((1 - float(S(abs(n - q.frame), *q_.get("real_sky_frames", (18, 70))))) if q_.get("evening_sky") else 1.0)
        mph = np.maximum(mph, m * p)
        m = g(m)[..., None]
        az = np.degrees(np.arctan2(v @ np.float32(q.camera["b"][1]), v @ np.float32(q.camera["b"][0])))
        C = C + p * (im * m + cv2.resize(q.gradient(el, az), (W, H)) * (1 - m))
    haze = (1 - np.exp(-np.maximum(zg - scene.far, 0) / 22))[..., None] * 0.8
    ho = sum(
        p
        * cv2.resize(
            q.gradient(
                np.full_like(el, max(1.4, q_.get("min_elevation", 0))),
                np.degrees(np.arctan2(v @ np.float32(q.camera["b"][1]), v @ np.float32(q.camera["b"][0]))),
            ),
            (W, H),
        )
        for p, q in zip(pt, F)
    )
    bd = q_.get("map_end")
    X = X * (1 - haze) + ho * haze
    if q_.get("blue_air"):  # the air of full daylight: distances take the blue-grey of the mountains of the photo
        co_, por_, ex_, (b0_, b1_) = q_["blue_air"]
        kb = ((1 - np.exp(-((np.maximum(zg, 0) / por_) ** ex_))) * (1 - float(S(n, b0_, b1_))))[..., None]
        kb = np.minimum(kb, 0.93)
        kv = S(R[..., 1] - np.maximum(R[..., 0], R[..., 2]), 1, 12)[..., None] * (1 - float(S(n, b0_, b1_)))
        X = X * (1 - kv * (1 - np.float32([0.62, 0.76, 0.60])))
        lo2 = S(zg, 15, 48)[..., None] * 0.8
        X = X * (1 - kb) + ((np.float32(co_) * (1 - lo2) + np.float32([192, 176, 156]) * lo2) * (1 + 0.3 * (lum(X) / 110.0 - 1) * (1 - kb))) * kb
    if q_.get("evening_sky"):  # between the two photos: the sky read on other photos of the same evening (height in degrees, colour)
        tb = q_["evening_sky"]
        w_ = float((S(n - F[0].frame, 15, 75) if len(F) > 1 else 1.0) * S(F[-1].frame - n, 8, 60))
        cv_ = np.stack([np.interp(el, [a_ for a_, _ in tb], [b_[j] for _, b_ in tb]) for j in range(3)], -1).astype(np.float32)
        w2_ = (g(1 - mph) * w_)[..., None]
        C = C * (1 - w2_) + cv2.resize(cv_, (W, H)) * w2_
        ho = ho * (1 - w_) + np.float32(tb[0][1]) * w_
    if bd:
        fb = S(zg, bd[0], bd[1])[..., None]
        X = X * (1 - fb) + ho * fb
        el_ = g(el)
        k = (1 - g(mph) * q_.get("photo_low", 0))[..., None] * (1 - S(el_, 0.1, 2.2 + q_.get("min_elevation", 0)))[..., None]
        C = C * (1 - k) + ho * k
    O = X * AL + C * (1 - AL)
    # 4. the photo dresses the terrain: where it sees it from nearly the same angle, without stretching it; at the very end, everywhere
    for q in F:
        ow = q.open_water
        d = Pt - np.float32(q.camera["o"])
        x, y, zz = to_image(q.camera, d, q.w, q.h)
        dd = np.linalg.norm(d, axis=-1)
        th = np.degrees(np.arccos(np.clip((d * v).sum(-1) / np.maximum(dd, 1e-6), -1, 1)))
        dz = cv2.remap(
            np.where(np.isfinite(q.z), q.z, 70).astype(np.float32),
            np.float32(x / q.w * q.z.shape[1]),
            np.float32(y / q.h * q.z.shape[0]),
            cv2.INTER_LINEAR,
            borderValue=0,
        )
        seen = S(dz * 1.06 + 0.03 - dd, 0, 0.02)
        gr = (W * c["f"] / np.maximum(zd, 0.01)) / (q.w * q.camera["f"] / np.maximum(dd, 0.01))
        bx_ = 0.05 + max(0, q_.get("side_fade", 0) - 0.05) * float(S(abs(n - q.frame), 2, 30))
        m = (
            (zz > 0)
            * S(np.minimum(y, q.h - y) / q.h, 0, 0.05)
            * S(np.minimum(x, q.w - x) / q.w, 0, bx_)
            * seen
            * (1 - S(th, 2.5, 9.0))
            * (1 - S(gr, 1.5, 3.2))
            * (1 - cv2.remap(q.near, np.float32(x / 2), np.float32(y / 2), cv2.INTER_LINEAR, borderValue=0) / 255.0)
        )
        if q_.get("late") and q is F[-1]:
            m = m * (1 - S(abs(n - q.frame), *q_["late"]))  # the photo of arrival does not settle by patches long before
        if q_.get("dark_ridge"):
            m = m * cv2.remap(
                q.not_sky(), np.float32(x / 4), np.float32(y / 4), cv2.INTER_LINEAR, borderValue=0
            )  # the sky of the photo is not painted under the ridge
        if q_.get("clean_edge"):
            m = m * cv2.erode(
                np.isfinite(z).astype(np.uint8), np.ones((13, 13), np.uint8)
            )  # where the render rises above the terrain, the photo only shows its sky
        if q_.get("photo_far"):
            m = m * (1 - S(dd, *q_["photo_far"])) * S(dd, q_["photo_near"], q_["photo_near"] * 1.25)
        if ow:
            m = m * S(
                cv2.resize(np.float32(land).reshape(H, W), (w2, h2), interpolation=cv2.INTER_AREA), 0.55, 0.95
            )  # the water of the photo only arrives at the end, in one piece
        tr = 1 - float(S(abs(n - q.frame), *((1, 16) if ow else q_.get("fade", (1, 8)))))
        open_q = np.float32(cv2.resize(np.float32(land).reshape(H, W), (w2, h2), interpolation=cv2.INTER_AREA) < 0.5) if ow else 0.0
        water_in = (1 - float(S(abs(n - q.frame), *q_.get("water_fade", (1, 16))))) * open_q * (v[..., 2] < 0) if not np.isscalar(open_q) else 0.0
        m = np.maximum(
            cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4),
            np.maximum(water_in, tr * np.maximum(open_q, (zz > 0) * S(np.minimum(np.minimum(x, q.w - x) / q.w, np.minimum(y, q.h - y) / q.h), -0.02, 0.0001))),
        )
        m = g(m)[..., None]
        x0, y0 = x, y
        # near the photo, it is looked at through the direction (exact at infinity) rather than through the coarse terrain of the foreground
        xs, ys, _ = to_image(q.camera, v, q.w, q.h)
        u = np.maximum(1 - float(S(abs(n - q.frame), 0, 8)), open_q)
        x, y = x * (1 - u) + xs * u, y * (1 - u) + ys * u
        if ow:
            be = (np.float32(open_q) > 0) & (v[..., 2] < 0) & (zz > -9)
            yr = q.h * (ow["shore"] + 0.008 * float(S(abs(n - q.frame), 1, 10)))
            yb = float(np.percentile(y[be], 99.9)) if be.any() else 0.0
            y = np.where(
                be, yr + np.maximum(y - yr, 0) * min(1.0, (q.h - 2 - yr) / max(yb - yr, 1.0)), y
            )  # the water of the photo is stretched to the bottom of the frame, not repeated
            # the water arrives everywhere at once, through the direction of sight
            x, y = np.where(open_q > 0, (q.w - 1) - np.abs((q.w - 1) - np.abs(x)), x), np.where(open_q > 0, (q.h - 1) - np.abs((q.h - 1) - np.abs(y)), y)
        im = cv2.remap(q.im, g(x), g(y), cv2.INTER_AREA if W < q.w / 2 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        over_ground = np.maximum(
            cv2.GaussianBlur(cv2.dilate(np.float32(AL).reshape(H, W), np.ones((int(W / 640) | 1,) * 2, np.uint8)), (0, 0), W / 3200)[..., None],
            np.maximum(tr, g(np.float32(water_in)))[..., None] if not np.isscalar(water_in) else tr,
        )
        O = O * (1 - m * over_ground) + im * m * over_ground
        if ow:  # the shore that runs out of the frame of the photo receives the same fringe of forest
            kt = 1 - float(S(abs(n - q.frame), 18, 50))
            if kt > 0:
                ha, ba = ow["fringe"] * q.h, ow["shore"] * q.h
                p_ = ba - ha
                yl = ba - (p_ - np.abs(p_ - np.mod(np.maximum(ba - y0, 0), 2 * p_)))
                xl = x0 - ow["shift"] * q.w
                xl = np.where(xl > ow["fold"] * q.w, 2 * ow["fold"] * q.w - xl, xl)
                ml = g(kt * S(x0 / q.w, 0.999, 1.012) * (zz > 0) * (dd < 12))[..., None] * (1.0 if np.isscalar(land) else land) * AL
                il = cv2.remap(
                    q.im, g(np.clip(xl, 0, q.w - 1)), g(yl), cv2.INTER_AREA if W < q.w / 2 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                ).astype(np.float32)
                O = O * (1 - ml) + il * ml
    # 5. the foreground of the photo, standing at its distance: the camera passes it or joins it, it is not painted on the plain
    for q, (dd_, near_mask, op_, low_) in [(q, l) for q in F for l in q.foregrounds]:
        if q.open_water:
            continue
        la_ = q_.get("wide") if q.wide else None
        dist = float(np.linalg.norm(q.camera["o"] - c["o"]))
        op = (1 - float(S(dist, *op_))) * (1 - float(S(abs(n - q.frame), *q_["foreground_frames"])) if q_.get("foreground_frames") else 1.0)
        if op <= 0:
            continue
        f_ = np.float32(q.camera["b"][0])
        t = float((q.camera["o"] + q.camera["b"][0] * dd_ - c["o"]) @ q.camera["b"][0]) / np.maximum(v @ f_, 0.05)
        x, y, zz = to_image(q.camera, o + v * t[..., None] - np.float32(q.camera["o"]), q.w, q.h)
        ok = (t > min(0.0015, dd_ * 0.06)) & (v @ f_ > 0.05)
        if la_ and n != q.frame:  # wider than the photo: the foreground is stretched from one edge to the other, it is not repeated in a mirror
            be_ = ok & (y > q.h * 0.45) & (y < q.h * 1.1)
            if be_.any():
                l0_, l1_ = min(0.0, float(x[be_].min())), max(q.w - 1.0, float(x[be_].max()))
                x = (x - l0_) / (l1_ - l0_) * (q.w - 1)
        xm = np.abs(x) if la_ else x
        xm = np.where(xm > q.w - 1, 2 * (q.w - 1) - xm, xm) if la_ else x
        dv = cv2.erode(np.minimum(near_mask, q.without_sky()), np.ones((q_.get("trim", 1),) * 2, np.uint8)) if n != q.frame and q_.get("trim") else near_mask
        m = cv2.remap(dv, np.float32(xm / 2), np.float32(y / 2), cv2.INTER_LINEAR, borderValue=0) / 255.0 * ok * np.where(y > q.h - 2, 0, 1) * op
        if la_ and n != q.frame:
            out_ = q.h * 0.12 * np.exp(-np.maximum(x - q.w, 0) / (0.05 * q.w)) * (x > q.w)
            m = m * np.where((x > q.w) | (x < 0), S(y, q.h * (la_ - 0.012) - out_, q.h * la_ - out_), 1)
        low = np.where((y >= q.h - 2) & ok & (bool(la_) | ((x > 0) & (x < q.w))), op * low_, 0)
        m = m if low_ else np.where((x < 0) | (x > q.w) | (y < 0) | (y > q.h), op * ok, m)
        if m.max() <= 0 and low.max() <= 0:
            continue
        m = np.maximum(m, low)
        side = 1.0 if not low_ or la_ else S(np.minimum(x, q.w - x) / q.w, 0, 0.03 + 0.2 * float(S(abs(n - q.frame), 0, 20)))
        m = g(m * np.maximum(side, _settled(n, q)))[..., None]
        im = cv2.remap(
            q.im, g(x), g(np.where(y > q.h - 1, 2 * (q.h - 1) - y, y)), cv2.INTER_AREA if W < q.w / 2 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        ).astype(np.float32)
        O = O * (1 - m) + im * m
    # 6. the trails, as dots lying on the ground
    vis = min([1.0] + [float(S(abs(n - q.frame), 22, 50)) for q in F])
    if vis > 0:
        L = np.zeros((H, W), np.uint8)
        for t in scene.trails:
            zt = scene.terrain.altitude(t[:, 0], t[:, 1]) + 0.0012
            d = np.float32(np.c_[t, zt]) - o
            x, y, zz = to_image(c, d, W, H)
            dd = np.linalg.norm(d, axis=1)
            ix, iy = np.clip((x / 2).astype(int), 0, w2 - 1), np.clip((y / 2).astype(int), 0, h2 - 1)
            ok = (zz > 0.02) & (x > 0) & (x < W) & (y > 0) & (y < H)
            ok &= dd < np.where(np.isfinite(z[iy, ix]), z[iy, ix], 99) * 1.04 + 0.012
            for i in range(0, len(t) - 4, 9):
                if ok[i : i + 5].all():
                    width = max(1, int(round(min(W * 0.0035, max(W * 0.0011, 0.0032 * c["f"] * W / dd[i + 2])))))
                    cv2.polylines(L, [np.int32(np.c_[x[i : i + 5], y[i : i + 5]] * 16)], False, 255, width, cv2.LINE_AA, 4)
        a = (L.astype(np.float32) / 255 * vis * 0.92)[..., None]
        om = cv2.GaussianBlur(a, (0, 0), W / 900)[..., None]
        O = O * (1 - 0.35 * om)
        O = O * (1 - a) + np.float32([225, 244, 255]) * a
    if overlay:
        O = overlay(scene, c, n, np.float32(O), z, W, H)
    return np.clip(O, 0, 255).astype(np.uint8)


def frame_list(text):
    """Return the frames of "first:last" (last excluded, an optional ":step") or of the list "0,4,8"."""
    return [int(x) for x in text.split(",")] if "," in text or ":" not in text else list(range(*map(int, text.split(":"))))


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier photo_landing", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", metavar="SCENE", help="name of the scenario: work/scenes/SCENE.json in the film folder")
    p.add_argument("--renders", metavar="DIR", help="folder of the rendered RGBA frames (default: work/3d/SCENE)")
    p.add_argument("--output", metavar="DIR", help="folder of the finished frames (default: visuals/sequences/SCENE)")
    p.add_argument("--size", default="1920x1080", metavar="WxH", help="size of the finished frames")
    p.add_argument("--frames", metavar="A:B", help="frames to make: first:last or a list 0,4,8 (default: from the first to the last rendered frame)")
    p.add_argument("--redo", action="store_true", help="make again the frames that exist")
    p.add_argument("--threads", type=int, default=4, help="threads of the image library")
    a = p.parse_args(argv)
    try:
        W, H = map(int, a.size.lower().split("x"))
    except ValueError:
        p.error(f"--size must look like 1920x1080: {a.size}")
    f = f"{project.D}/work/scenes/{a.scene}.json"
    if not os.path.exists(f):
        raise SystemExit(f"missing scenario: {f}")
    scenario = json.load(open(f))
    if "landing" not in scenario:
        raise SystemExit(f'{f} has no "landing" settings (see: atelier photo_landing -h)')
    cv2.setNumThreads(a.threads)
    scene = Scene(scenario, a.renders or f"{project.D}/work/3d/{a.scene}")
    rendered = scene.frames()
    if not rendered:
        raise SystemExit(f"no rendered frame in {scene.renders} (i0000.png …)")
    frames = frame_list(a.frames) if a.frames else list(range(rendered[0], rendered[-1] + 1))
    out = a.output or f"{project.D}/visuals/sequences/{a.scene}"
    os.makedirs(out, exist_ok=True)
    for n in frames:
        g = f"{out}/i{n:04d}.jpg"
        if os.path.exists(g) and not a.redo:
            continue
        t = time.time()
        cv2.imwrite(g, compose(scene, n, W, H), [cv2.IMWRITE_JPEG_QUALITY, 94])
        print(n, round(time.time() - t, 1), "s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
