"""Redo the ground of a road sharp: several Sentinel-2 images at 10 m stitched together, and the elevation at 50 m.

    atelier satellite --region NAME

For a long road that crosses several Sentinel-2 tiles, possibly in two UTM zones: the "road" settings of its
region.json list the "images" (tile, central meridian of its UTM zone, easting and northing of its north-west corner,
file, and the region that holds the file when it is another one) and the "background" picture. For a region inside
a single tile, `atelier elevation` is enough.

Reads:
  data/<road>/ and the folder of its massif: Copernicus_DSM_COG_10_Nxx_00_E0xx_00_DEM.tif    the elevation tiles
  the "images" of the road               Sentinel-2 true colour images, clear sky
  the "background" of the road           the ground of the first draft (`atelier road`): only fills what no image covers
Writes in data/<road>/:
  elevation_raw.npy    the original elevation, one sample every 50 m (metres, rows from north to south)
  frame.json       {STEP, X0, X1, Y0, Y1} in metres
  fine/raw.png     the stitched ground, 12.5 m per pixel, original tones (`atelier satellite_tone` turns it into sat.jpg)
and a check image work/t/m.jpg in the current film folder.

Data sources: Copernicus DEM GLO-30 elevation; images: modified Copernicus Sentinel-2 data
(sentinel-cogs.s3.us-west-2.amazonaws.com); a background such as Sentinel-2 cloudless by EOX. Keep the credits to
reproduce in a README.md next to the data.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from atelier import paths
from atelier.terrain import region
from atelier.terrain.elevation import mosaic

ELEVATION_STEP = 50.0  # metres between two elevation samples
GROUND_STEP = 12.5  # metres per pixel of the ground image
SENTINEL_STEP = 10  # metres per pixel of a Sentinel-2 image, unless its "step" says otherwise


def images(R, key="images"):
    """Return the satellite images of the road R: [(name, central meridian, easting, northing of the north-west corner, metres per pixel, path)].

    In order of priority: the first image that covers a point wins. `key`: "images", or "spare_images" (another date)."""
    if R.road is None:
        raise SystemExit(f'region {R.name} is not a road: its region.json has no "road" key (see atelier/terrain/region.py)')
    return [
        (
            i.get("tile") or os.path.basename(i["file"]),
            float(i["meridian"]),
            i["east"],
            i["north"],
            i.get("step", SENTINEL_STEP),
            f"{paths.DATA}/{i.get('region', R.name)}/{i['file']}",
        )
        for i in R.road.get(key, [])
    ]


def coords(R, step, k):
    """Return (width, height of the grid of the road R at the given step; latitudes, longitudes on a grid k times coarser).

    `enlarge` scales them up: accurate enough, and much faster than computing every point."""
    X0, X1, Y0, Y1 = R.declared_frame
    W, H = int((X1 - X0) / step) + 1, int((Y1 - Y0) / step) + 1
    gx, gy = np.meshgrid(np.linspace(X0, X0 + (W - 1) * step, W // k + 2), np.linspace(Y1, Y1 - (H - 1) * step, H // k + 2))
    la, lo = R.geo(gx, gy)
    return W, H, la, lo


def enlarge(a, W, H):
    """Return the array a scaled up to W x H by interpolation (its edges stay on the edges)."""
    h, w = a.shape
    mx, my = np.meshgrid(np.linspace(0, w - 1, W, dtype=np.float32), np.linspace(0, h - 1, H, dtype=np.float32))
    return cv2.remap(a.astype(np.float64).astype(np.float32), mx, my, 1)


def build_elevation(R):
    """Compute the elevation of the road R at 50 m -> elevation_raw.npy and frame.json."""
    X0, _, _, Y1 = R.declared_frame
    W, H, la, lo = coords(R, ELEVATION_STEP, 20)
    D = R.folder
    M, north, west, n = mosaic(la, lo, [D] + ([region.load(R.same_frame_as).folder] if R.same_frame_as else []))
    # the half pixel removed here shifts the elevation by 15 m: kept as it is, everything computed since relies on it
    h = cv2.remap(
        cv2.GaussianBlur(M, (0, 0), 0.7),
        enlarge((lo - west) * n - 0.5, W, H),
        enlarge((north - la) * n - 0.5, W, H),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    np.save(D + "elevation_raw.npy", h)
    json.dump(
        {"STEP": ELEVATION_STEP, "X0": X0, "X1": X0 + (W - 1) * ELEVATION_STEP, "Y0": Y1 - (H - 1) * ELEVATION_STEP, "Y1": Y1}, open(D + "frame.json", "w")
    )
    print("elevation", h.shape, h.min(), h.max(), flush=True)


def build_ground(R):
    """Stitch the satellite images of the road R in its frame -> fine/raw.png."""
    D = R.folder
    IMAGES = images(R)
    if not IMAGES or not R.road.get("background"):
        raise SystemExit(f'region {R.name}: "road" needs "images" and "background" in its region.json (see atelier/terrain/region.py)')
    files = [f for *_, f in IMAGES] + [D + R.road["background"]]
    for f in files:
        if not os.path.exists(f):
            raise region.missing(f, None, "satellite image of the road")
    W, H, la, lo = coords(R, GROUND_STEP, 60)
    taken = np.zeros((H, W), np.uint8)
    with ThreadPoolExecutor(6) as e:
        I = list(e.map(cv2.imread, files[:-1]))
    print("images read", [i.shape for i in I], flush=True)
    out = np.zeros((H, W, 3), np.uint8)
    for (n, cm, x0, y0, step, _), s in zip(IMAGES, I):
        E, N = R.utm(la, lo, cm)
        mx = enlarge((E - x0) / step - 0.5, W, H)
        my = enlarge((y0 - N) / step - 0.5, W, H)
        t = cv2.remap(s, mx, my, cv2.INTER_LINEAR)
        m = (t.max(2) > 0) & (taken == 0)
        m = cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0 if taken.any() == 0 else m
        out[m] = t[m]
        taken[m] = 1
        print(n, "share of the frame:", round(float(m.mean()), 3), flush=True)
    v = cv2.resize(cv2.imread(files[-1]), (W, H))
    out[taken == 0] = v[taken == 0]
    os.makedirs(D + "fine", exist_ok=True)
    cv2.imwrite(D + "fine/raw.png", out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    print("empty", float((taken == 0).mean()))
    region.write_check_image("m.jpg", cv2.resize(out, (1800, round(1800 * H / W)), interpolation=3))


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier satellite", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    region.add_option(p, "region of the road: a folder of data/")
    R = region.select(p.parse_args(argv).region)
    if not os.path.isdir(R.folder):
        raise region.missing(R.folder, None, "the folder of the road, with its elevation tiles and its images")
    images(R)  # a clear message right away if the region is not a road
    build_elevation(R)
    build_ground(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
