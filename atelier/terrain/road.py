"""Prepare the elevation, the ground image and the course of the bus road, in the frame of the massif (first draft, at 75 m).

    atelier road --region NAME

The region is a road (see atelier/terrain/region.py): its frame, its stages and the picture of the ground come from
its region.json; "ground_image" names an already assembled picture and the rectangle of degrees it covers.

Reads in data/<region>/ (elevation tiles are also looked for in the folder of the massif):
  Copernicus_DSM_COG_10_N27_00_E083_00_DEM.tif …   the elevation tiles that cover the frame
  the ground image                                  a cloudless picture ("ground_image" of the region)
  osrm.json                                         the itinerary computed by OSRM (longitude, latitude of each point)
Writes in the same folder:
  elevation.npy   altitudes in metres, one sample every 75 m, rows from north to south
  frame.json   {STEP, X0, X1, Y0, Y1} in metres
  sat.jpg      the ground image, 50 m per pixel, low clouds removed
  road.json   {"pts": [[x, y, z] every 100 m, in metres], "places": {town: [km from the start, altitude]}}
and a check image work/t/m.jpg in the current film folder.

What comes next: `atelier satellite` and `atelier satellite_tone` redo the elevation at 50 m and a sharp ground image (they
replace elevation.npy, frame.json and sat.jpg), `atelier road_wide` widens the road, `atelier rivers` lays the water.

Data sources: Copernicus DEM GLO-30 elevation; a ground image such as Sentinel-2 cloudless by EOX (s2maps.eu, licence
to check before any public release); osrm.json: OSRM, © OpenStreetMap contributors (ODbL). Keep the credits to
reproduce in a README.md next to the data.
"""

import argparse
import json
import sys

import cv2
import numpy as np

from atelier.terrain import region
from atelier.terrain.elevation import mosaic

STEP = 75.0  # metres between two samples of this first elevation
TILE_SIDE = 1800  # each elevation tile (3600 samples per degree) is halved: plenty for 75 m
ROAD_STEP = 100.0  # one point of the road every 100 m

ENLARGE = 1.5  # sat.jpg: 1.5 pixel per elevation sample, that is 50 m

# low clouds to remove: bright, grey, and lower than the snow line
CLOUD_BRIGHT, CLOUD_GREY, SNOW_ABOVE = 84, 80, 4300


def remove_clouds(t, h):
    """Return the image t with low clouds (bright, grey) replaced by the colour of their surroundings: otherwise they look like snow.

    h: the elevation in metres, in the same frame."""
    h = cv2.resize(h, (t.shape[1], t.shape[0]))
    hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV)
    g = cv2.GaussianBlur(t.mean(2), (0, 0), 1.5)
    m = cv2.dilate(((g > CLOUD_BRIGHT) & (hsv[..., 1] < CLOUD_GREY) & (h < SNOW_ABOVE)).astype(np.uint8), np.ones((9, 9), np.uint8))
    k = (1 - m).astype(np.float32)
    a = t.astype(np.float32)
    acc = np.zeros_like(a)
    w = np.zeros_like(k)

    def blur(x, s):
        return cv2.resize(cv2.GaussianBlur(cv2.resize(x, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), s / 4), (t.shape[1], t.shape[0]))

    for s in (8, 30, 110):  # from near to far: each hole takes the colour of the closest safe pixels
        n = blur(a * k[..., None], s)
        d = blur(k, s)
        v = np.clip(d * 4, 0, 1) * (1 - w)
        acc += n / np.maximum(d, 1e-3)[..., None] * v[..., None]
        w += v
    b = acc / np.maximum(w, 1e-3)[..., None] + np.random.default_rng(1).normal(0, 3, t.shape)
    k2 = cv2.GaussianBlur(k, (0, 0), 4)[..., None]
    return np.clip(a * k2 + b * (1 - k2), 0, 255).astype(np.uint8)


def prepare(R):
    """Make elevation.npy, frame.json, sat.jpg and road.json of the region R."""
    X0, X1, Y0, Y1 = R.declared_frame
    d = R.folder
    massif = [region.load(R.same_frame_as).folder] if R.same_frame_as else []
    if R.road is None or "ground_image" not in R.road:
        raise SystemExit(
            f'region {R.name}: its region.json needs "road": {{"ground_image": {{"file", "west", "north", "width", "height"}}}} (see atelier/terrain/region.py)'
        )
    g = R.road["ground_image"]
    s = cv2.imread(R.file(g["file"], what="assembled cloudless ground image"))
    itinerary = json.load(open(R.file("osrm.json", what="OSRM itinerary of the road")))

    # the elevation
    la, lo = R.geo(*R.grid(STEP))
    M, north, west, n = mosaic(la, lo, [d, *massif], TILE_SIDE)
    h = cv2.remap(
        M, ((lo - west) * n - 0.5).astype(np.float32), ((north - la) * n - 0.5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float32)
    np.save(d + "elevation.npy", h)
    json.dump({"STEP": STEP, "X0": X0, "X1": X1, "Y0": Y0, "Y1": Y1}, open(d + "frame.json", "w"))

    # the ground image
    H, W = s.shape[:2]
    t = cv2.remap(
        s,
        ((lo - g["west"]) / g["width"] * W - 0.5).astype(np.float32),
        ((g["north"] - la) / g["height"] * H - 0.5).astype(np.float32),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    t = cv2.resize(t, None, fx=ENLARGE, fy=ENLARGE, interpolation=cv2.INTER_CUBIC)
    t = remove_clouds(t, h)
    cv2.imwrite(d + "sat.jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # the road: one point every 100 m, laid on the elevation
    C = np.array(itinerary["routes"][0]["geometry"]["coordinates"])
    x, y = R.xy(C[:, 1], C[:, 0])
    P = np.stack([x, y], 1)
    s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    q = np.arange(0, s_[-1], ROAD_STEP)
    P = np.stack([np.interp(q, s_, P[:, i]) for i in (0, 1)], 1)
    z = cv2.remap(h, np.float32((P[:, 0] - X0) / STEP)[None], np.float32((Y1 - P[:, 1]) / STEP)[None], 1)[0]
    L = {}
    for name, (a, b) in R.stages.items():  # each town: the nearest point of the road
        c = R.xy(a, b)
        i = int(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]).argmin())
        L[name] = [float(q[i]) / 1000, float(z[i])]
    json.dump({"pts": [[round(float(v), 1) for v in (*p, k)] for p, k in zip(P, z)], "places": L}, open(d + "road.json", "w"))
    print("elevation", h.shape, h.min(), h.max(), "; road:", len(P), "points from", P[0], "to", P[-1], "; towns (km, altitude):", L)

    v = cv2.resize(t, (1450, 1000))
    for a, b in P:
        cv2.circle(v, (int((a - X0) / (X1 - X0) * 1450), int((Y1 - b) / (Y1 - Y0) * 1000)), 2, (0, 200, 255), -1)
    region.write_check_image("m.jpg", v)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier road", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    region.add_option(p, "region of the road: a folder of data/")
    a = p.parse_args(argv)
    prepare(region.select(a.region))
    return 0


if __name__ == "__main__":
    sys.exit(main())
