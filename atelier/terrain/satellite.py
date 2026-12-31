"""Redo the ground of the Nepal road sharp: six Sentinel-2 images at 10 m stitched together, and the elevation at 50 m.

    atelier satellite

Specific to the Nepal data set: the IMAGES list of the six Sentinel-2 tiles (two UTM zones), their corners and the
frame are written below. For another region inside a single UTM zone, `atelier elevation` is enough.

Reads:
  data/route/ and data/annapurna/: Copernicus_DSM_COG_10_N2x_00_E08x_00_DEM.tif    the six elevation tiles
  data/annapurna/TCI.tif, data/route/fine/44RQR.tif, 45RTM.tif, 45RTL.tif, 45RUM.tif, 45RUL.tif
                                         Sentinel-2 true colour images of 11 November 2020, clear sky
  data/route/background50.jpg               the ground of the first draft, at 50 m: only fills what no image covers
Writes in data/route/:
  elevation_raw.npy    the original elevation, one sample every 50 m (metres, rows from north to south)
  frame.json       {STEP, X0, X1, Y0, Y1} in metres
  fine/raw.png     the stitched ground, 12.5 m per pixel, original tones (`atelier satellite_tone` turns it into sat.jpg)
and a check image work/t/m.jpg in the current film folder.

Data sources: Copernicus DEM GLO-30 elevation; images: modified Copernicus Sentinel-2 data [2020]
(sentinel-cogs.s3.us-west-2.amazonaws.com); background50.jpg: Sentinel-2 cloudless by EOX. The credits to reproduce are in
data/route/README.md.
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

D = paths.DATA + "/route/"  # as it is at import; the tool itself asks `road_folder()`, which follows ATELIER_DATA at any time
X0, X1, Y0, Y1 = -45000.0, 157500.0, -102000.0, 18000.0  # the frame of the road, in metres from the base camp
ELEVATION_STEP = 50.0  # metres between two elevation samples
GROUND_STEP = 12.5  # metres per pixel of the ground image
SENTINEL_STEP = 10  # metres per pixel of the Sentinel-2 images
# (Sentinel-2 tile, central meridian of its UTM zone, easting and northing of its north-west corner in metres, region, file)
# in order of priority: the first image that covers a point wins
IMAGES = [
    ("44RQS", 81.0, 699960, 3200040, "annapurna", "TCI.tif"),
    ("44RQR", 81.0, 699960, 3100020, "route", "fine/44RQR.tif"),
    ("45RTM", 87.0, 199980, 3200040, "route", "fine/45RTM.tif"),
    ("45RTL", 87.0, 199980, 3100020, "route", "fine/45RTL.tif"),
    ("45RUM", 87.0, 300000, 3200040, "route", "fine/45RUM.tif"),
    ("45RUL", 87.0, 300000, 3100020, "route", "fine/45RUL.tif"),
]


def road_folder():
    """Return the data folder of the road, ending with '/'."""
    return paths.DATA + "/route/"


def coords(step, k):
    """Return (width, height of the grid at the given step; latitudes, longitudes on a grid k times coarser).

    `enlarge` scales them up: accurate enough, and much faster than computing every point."""
    W, H = int((X1 - X0) / step) + 1, int((Y1 - Y0) / step) + 1
    gx, gy = np.meshgrid(np.linspace(X0, X0 + (W - 1) * step, W // k + 2), np.linspace(Y1, Y1 - (H - 1) * step, H // k + 2))
    la, lo = region.load("route").geo(gx, gy)
    return W, H, la, lo


def enlarge(a, W, H):
    """Return the array a scaled up to W x H by interpolation (its edges stay on the edges)."""
    h, w = a.shape
    mx, my = np.meshgrid(np.linspace(0, w - 1, W, dtype=np.float32), np.linspace(0, h - 1, H, dtype=np.float32))
    return cv2.remap(a.astype(np.float64).astype(np.float32), mx, my, 1)


def build_elevation():
    """Compute the elevation of the road at 50 m -> elevation_raw.npy and frame.json."""
    W, H, la, lo = coords(ELEVATION_STEP, 20)
    D = road_folder()
    M, north, west, n = mosaic(la, lo, [D, paths.DATA + "/annapurna/"])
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


def build_ground():
    """Stitch the six Sentinel-2 images in the frame of the road -> fine/raw.png."""
    D = road_folder()
    files = [f"{paths.DATA}/{reg}/{f}" for *_, reg, f in IMAGES] + [D + "background50.jpg"]
    for f in files:
        if not os.path.exists(f):
            raise region.missing(f, None, "Sentinel-2 image, see data/route/README.md")
    R = region.load("route")
    W, H, la, lo = coords(GROUND_STEP, 60)
    taken = np.zeros((H, W), np.uint8)
    with ThreadPoolExecutor(6) as e:
        I = list(e.map(cv2.imread, files[:-1]))
    print("images read", [i.shape for i in I], flush=True)
    out = np.zeros((H, W, 3), np.uint8)
    for (n, cm, x0, y0, _, _), s in zip(IMAGES, I):
        E, N = R.utm(la, lo, cm)
        mx = enlarge((E - x0) / SENTINEL_STEP - 0.5, W, H)
        my = enlarge((y0 - N) / SENTINEL_STEP - 0.5, W, H)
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
    region.write_check_image("m.jpg", cv2.resize(out, (1800, 1067), interpolation=3))


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier satellite", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args(argv)
    if not os.path.isdir(road_folder()):
        raise region.missing(road_folder(), None, "the folder of the road, with its elevation tiles and its images")
    build_elevation()
    build_ground()
    return 0


if __name__ == "__main__":
    sys.exit(main())
