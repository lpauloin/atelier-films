"""Dress a terrain with real satellite scenes of one season: several images, one look, no seam.

    atelier satellite_ground FOLDER SCENE.tif… [--other SCENE.tif…] [--step 10] [--soften]
    atelier satellite_ground island data/island/scenes/33SVB.tif --other data/island/scenes/33SWB_june.tif

FOLDER: a folder of data/ that holds `frame.json` with "lat" and "lon" (the origin of its plane), its edges "X0", "X1",
"Y0", "Y1" in metres. SCENE: true colour Sentinel-2 images (`atelier satellite_scenes` finds them); their place is read
in the GeoTIFF itself, whatever their UTM zone.

- The scenes given first are taken as they are, the first one that sees a point wins: give images of ONE day, so that
  the ground has one light and one season.
- `--other`: images of other days, for what the first ones do not cover (a cloud, the edge of the orbit). Each is
  brought to the colours of what is already there, land and water apart, by comparing the area both see; then it
  fades in over 400 m.
- What no scene covers keeps the ground image already in the folder (`sat.jpg`, a cloudless mosaic for instance),
  brought to the same colours. That image is kept aside as `sat_background.jpg`, and read from there the next times.
- `--soften`: bare pale ground burns to white in these images. Its highlights are held back and warmed to dry earth.
- `--step`: metres per pixel when the folder has no ground image yet (default 10, the detail of Sentinel-2).

Writes `sat.jpg`. Prints the share of the ground covered after each scene. A region prepared by `atelier elevation`
or `atelier satellite` has its own tools; this one is for the free frames of the landscape scenes.
Credit to reproduce with the film: contains modified Copernicus Sentinel data, and the year of the images.

    placed(file)                                  where a GeoTIFF is: Scene(west, north, metres per pixel, UTM zone…)
    match_tones(image, reference, common)         `image` with the colours of `reference`, learned where `common`
    fade_in(ground, covered, image, seen, step)   adds `image` to the ground, softly, where nothing better is
    soften(image)                                 the highlights of a ground image held back
"""

import argparse
import dataclasses
import json
import os
import sys

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "800000000")  # a scene has 120 million pixels

import cv2  # noqa: E402  (after the limit above)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from atelier import paths  # noqa: E402
from atelier.maps.projection import utm  # noqa: E402

FADE = 400  # metres over which an image of another day fades in
BAND = 1000  # rows computed at a time
LEAST = 3000  # pixels: under this, an area teaches nothing about colours
TIE_POINT, PIXEL_SCALE, GEO_KEYS, PROJECTION = 33922, 33550, 34735, 3072  # where a GeoTIFF says where it is


@dataclasses.dataclass
class Scene:
    """Where a satellite scene is: its north-west corner (metres), the size of a pixel, its central meridian, its size in pixels."""

    file: str
    west: float
    north: float
    step: float
    meridian: float
    south_half: bool
    width: int
    height: int

    def pixels(self, lat, lon):
        """Return the (column, row) of places, in pixels of the scene."""
        east, north = utm(lat, lon, self.meridian)
        if self.south_half:
            north = north + 1e7
        return (east - self.west) / self.step - 0.5, (self.north - north) / self.step - 0.5


def placed(file):
    """Return the Scene of a GeoTIFF in a UTM projection."""
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    try:
        with Image.open(file) as im:
            tags, (w, h) = im.tag_v2, im.size
            try:
                tie, scale, geo = tags[TIE_POINT], tags[PIXEL_SCALE], tags[GEO_KEYS]
            except KeyError:
                raise SystemExit(f"{file}: this image does not say where it is (not a GeoTIFF)") from None
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    code = next((geo[i + 3] for i in range(4, len(geo), 4) if geo[i] == PROJECTION), 0)
    if not (32601 <= code <= 32660 or 32701 <= code <= 32760):
        raise SystemExit(f"{file}: its projection is not a UTM zone (EPSG {code})")
    return Scene(file, tie[3], tie[4], scale[0], code % 100 * 6 - 183.0, code > 32700, w, h)


def places(frame, width, height, first, last):
    """Return the latitudes and longitudes of the pixels of the rows `first` to `last` of a ground image of the terrain."""
    step = (frame["X1"] - frame["X0"]) / width
    x, y = np.meshgrid(frame["X0"] + (np.arange(width) + 0.5) * step, frame["Y1"] - (np.arange(first, last) + 0.5) * step)
    return frame["lat"] + y / 110574.0, frame["lon"] + x / (111320.0 * np.cos(np.radians(frame["lat"])))


def seen_by(scene, frame, width, height, wanted=None):
    """Return (the scene laid on the ground of the terrain, where it sees it); `wanted`: compute only there. (None, None) when it sees nothing."""
    out, seen = np.zeros((height, width, 3), np.uint8), np.zeros((height, width), bool)
    k = max(1, int((frame["X1"] - frame["X0"]) / width / scene.step / 1.5))  # a coarse ground: the scene is reduced first
    a = None
    for top in range(0, height, BAND):
        rows = slice(top, min(height, top + BAND))
        x, y = scene.pixels(*places(frame, width, height, rows.start, rows.stop))
        m = (x >= 1) & (x < scene.width - 2) & (y >= 1) & (y < scene.height - 2)
        if wanted is not None:
            m &= wanted[rows]
        if not m.any():
            continue
        if a is None:
            a = cv2.imread(scene.file)
            if a is None:
                raise SystemExit(f"{scene.file} cannot be read")
            a = cv2.resize(a, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else a
        v = cv2.remap(a, (x / k).astype(np.float32), (y / k).astype(np.float32), cv2.INTER_CUBIC)
        m &= v.max(2) > 1  # black: outside the orbit
        out[rows][m] = v[m]
        seen[rows] |= m
    return (None, None) if a is None else (out, seen)


def water(image):
    """Tell where a ground image shows water: dark, and more blue than red."""
    return (image[..., 0].astype(int) > image[..., 2].astype(int) + 2) & (image.mean(-1) < 60)


def _curve(a, b):
    """Return the table of 256 levels that gives the values `a` the distribution of the values `b`."""
    q = np.linspace(1, 99, 25)
    A = np.maximum.accumulate(np.percentile(a, q) + np.arange(25) * 1e-3)
    B = np.percentile(b, q)
    table = np.interp(np.arange(256), A, B)
    low, high = int(A[0]), int(A[-1])
    table[: low + 1] = np.clip(B[0] - (A[0] - np.arange(low + 1)), 0, 255)
    table[high:] = np.clip(B[-1] + (np.arange(high, 256) - A[-1]) * (B[-1] + 1) / (A[-1] + 1), 0, 255)
    return table.astype(np.uint8)


def match_tones(image, reference, common):
    """Return `image` with the colours of `reference`, learned over `common`, for the land and for the water apart."""
    out = image.copy()
    here, there = water(image), water(reference)
    for zone, same in ((here, there), (~here, ~there)):
        k = common & zone & same
        if k.sum() <= LEAST:
            continue
        for c in range(3):
            out[..., c][zone] = _curve(image[..., c][k], reference[..., c][k])[image[..., c][zone]]
    return out


def fade_in(ground, covered, image, seen, step):
    """Return the ground with `image` where nothing covers it yet, mixed over the last 400 m; `step`: metres per pixel."""
    d = cv2.distanceTransform(covered.astype(np.uint8), cv2.DIST_L2, 5) * step
    k = np.clip(d / FADE, 0, 1)
    k = np.where(seen[..., None], (k * k * (3 - 2 * k))[..., None], 1.0)
    return np.where((seen & (d < FADE))[..., None], ground * k + image * (1 - k), ground).astype(np.uint8)


def fill(ground, covered, background):
    """Return the ground with `background` where no scene sees it, its colours brought to those of the scenes by a linear fit."""
    hole = cv2.dilate((~covered).astype(np.uint8), np.ones((5, 5), np.uint8))
    if not hole.any() or not covered.any():
        return ground if covered.any() else background.copy()
    some = slice(None, None, 7)  # one pixel out of seven is plenty to learn the colours
    a, b = (x[some, some].reshape(-1, 3).astype(np.float32) for x in (background, ground))
    k = covered[some, some].ravel()
    M = np.linalg.lstsq(np.c_[a[k], np.ones(k.sum())], b[k], rcond=None)[0].astype(np.float32)
    q = np.clip(background.astype(np.float32) @ M[:3] + M[3], 0, 255)
    w = np.maximum(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 12)[..., None], hole[..., None])
    return (ground * (1 - w) + q * w).astype(np.uint8)


def soften(image, above=100.0, room=38.0, tint=(0.74, 0.99, 1.27)):
    """Return a ground image whose light above `above` levels is held within `room` levels and turned to dry earth (`tint`, BGR)."""
    out = image.copy()
    for y in range(0, len(out), 500):
        f = out[y : y + 500].astype(np.float32)
        light = f.mean(-1)
        over = np.maximum(0, light - above)
        held = np.where(over > 0, above + room * (1 - np.exp(-over / room)), light)
        w = np.clip(over / 60, 0, 1)[..., None]
        f = f * (held / np.maximum(light, 1))[..., None]
        out[y : y + 500] = np.clip(f * (1 - w) + w * (0.35 * f + 0.65 * held[..., None] * np.float32(tint)), 0, 255)
    return out


def dress(frame, scenes, others=(), background=None, step=10.0, say=print):
    """Return (the ground image of a terrain, where a scene covers it): `scenes` of one day, then `others`, then `background`."""
    if background is not None:
        height, width = background.shape[:2]
    else:
        width, height = (int(round((frame[b] - frame[a]) / step)) for a, b in (("X0", "X1"), ("Y0", "Y1")))
    ground, covered = np.zeros((height, width, 3), np.uint8), np.zeros((height, width), bool)
    metres = (frame["X1"] - frame["X0"]) / width
    for scene in scenes:
        image, seen = seen_by(scene, frame, width, height, ~covered)
        if image is not None:
            ground[seen] = image[seen]
            covered |= seen
            say(f"  {os.path.basename(scene.file)}: {100 * covered.mean():.1f} % covered")
    for scene in others:
        image, seen = seen_by(scene, frame, width, height)
        if image is None or not seen.any():
            continue
        sure = cv2.erode(seen.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        common = covered & sure
        if common.sum() > 20000:
            image = match_tones(image, ground, common)
        ground = fade_in(ground, covered, image, seen, metres)
        covered |= seen
        say(f"  {os.path.basename(scene.file)} (another day): {100 * covered.mean():.1f} % covered")
    return (fill(ground, covered, background) if background is not None else ground), covered


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier satellite_ground", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", metavar="FOLDER", help="folder of data/ (or a path) that holds frame.json")
    p.add_argument("scenes", metavar="SCENE.tif", nargs="+", help="satellite scenes of one day, in order of priority")
    p.add_argument("--other", metavar="SCENE.tif", nargs="+", default=[], help="scenes of other days, for what the first ones miss")
    p.add_argument("--step", type=float, default=10.0, help="metres per pixel when the folder has no ground image yet (default 10)")
    p.add_argument("--soften", action="store_true", help="hold back burnt pale ground")
    a = p.parse_args(argv)
    folder = a.folder if os.path.isdir(a.folder) else f"{paths.DATA}/{a.folder}"
    if not os.path.exists(folder + "/frame.json"):
        raise SystemExit(f"{folder}/frame.json is missing: prepare the terrain first (docs/maps-and-3d.md)")
    frame = json.load(open(folder + "/frame.json"))
    if "lat" not in frame or "lon" not in frame:
        raise SystemExit(f'{folder}/frame.json has no "lat" and "lon": this tool is for the free frames of the landscape scenes')
    cv2.setNumThreads(4)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # a warning per GeoTIFF tag says nothing useful
    scenes, others = [[placed(f) for f in L] for L in (a.scenes, a.other)]
    ground, kept = folder + "/sat.jpg", folder + "/sat_background.jpg"
    source = kept if os.path.exists(kept) else ground
    background = cv2.imread(source) if os.path.exists(source) else None
    image, covered = dress(frame, scenes, others, background, a.step)
    if not covered.any():
        raise SystemExit("none of these scenes sees this terrain")
    if a.soften:
        image = soften(image)
    if background is not None and source == ground:
        os.rename(ground, kept)
    cv2.imwrite(ground, image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"{image.shape[1]} x {image.shape[0]} pixels, {100 * covered.mean():.1f} % from the scenes -> {ground}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
