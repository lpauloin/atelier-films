"""Finish the ground of the Nepal road: valley fog replaced by another date, then ground tones (readable forests, snow held back).

    atelier satellite_tone

Specific to the Nepal data set: the two spare images (SPARE_IMAGES), their UTM zone and the altitude thresholds are
written below.

Reads in data/route/:
  fine/raw.png, elevation_raw.npy               the stitched ground and the elevation (`atelier satellite`)
  fine/45RTM_b.tif, fine/45RTL_b.tif          Sentinel-2 images of 28 October 2018, with no fog in the valleys
Writes:
  data/route/sat.jpg                     the finished ground, 12.5 m per pixel
and a check image work/t/m.jpg (four crops) in the current film folder.

Data sources: modified Copernicus Sentinel-2 data [2018, 2020], Copernicus DEM GLO-30 elevation; the credits to
reproduce are in data/route/README.md.
"""

import argparse
import os
import sys

import cv2
import numpy as np

from atelier.terrain import region
from atelier.terrain.satellite import GROUND_STEP, SENTINEL_STEP, coords, enlarge, road_folder

MERIDIAN = 87.0  # UTM zone 45, the one of the spare images
EAST = 199980  # easting of their north-west corner, in metres
SPARE_IMAGES = ((3200040, "45RTM_b.tif"), (3100020, "45RTL_b.tif"))  # (northing of the north-west corner, file in fine/)
FOG_BRIGHT = 105  # fog: any pixel brighter than this on its three colours…
FOG_BELOW = 3300  # … below this altitude (above, it is snow)
FOG_MIN_AREA = 3500  # pixels: a smaller patch is not fog
SNOW_ABOVE = 3000  # metres: above, colours slightly muted; below, slightly boosted
CHECK_CROPS = ((12, -35), (41, -60), (95, -75), (-3, -14))  # centres (x, y in km) of the four check crops


def remove_fog(o, h):
    """Return the ground o with the fog banks of the valleys replaced by the image of another date, matched in tone; h: the elevation at the size of o."""
    H, W = o.shape[:2]
    m = ((o.min(2) > FOG_BRIGHT) & (h < FOG_BELOW)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9)))
    n, l, s, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((25, 25))))
    g = np.zeros(n, np.uint8)
    g[1:] = s[1:, 4] > FOG_MIN_AREA
    m = g[l]
    m = cv2.dilate(m, np.ones((61, 61)))
    k = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 18)
    _, _, la, lo = coords(GROUND_STEP, 60)
    E, N = region.load("route").utm(la, lo, MERIDIAN)
    alt = np.zeros_like(o)
    for y0, f in SPARE_IMAGES:
        s_ = cv2.imread(road_folder() + "fine/" + f)
        t = cv2.remap(s_, enlarge((E - EAST) / SENTINEL_STEP - 0.5, W, H), enlarge((y0 - N) / SENTINEL_STEP - 0.5, W, H), 1)
        v = (t.max(2) > 0) & (alt.max(2) == 0)
        alt[v] = t[v]
    ring = (cv2.dilate(m, np.ones((121, 121))) > 0) & (m == 0) & (alt.max(2) > 0)  # the ring around the fog: both dates show the ground there
    a = alt.astype(np.float32)
    for c in range(3):  # the other date takes the mean and the contrast of the first one, measured in the ring
        x = o[..., c][ring].astype(float)
        y = a[..., c][ring]
        a[..., c] = (a[..., c] - y.mean()) * min(1.3, x.std() / y.std()) + x.mean()
    k *= alt.max(2) > 0
    print("fog replaced: %.2f %%" % (100 * m.mean()))
    return o * (1 - k[..., None]) + np.clip(a, 0, 255) * k[..., None]


def tone(o, h):
    """Return the toned ground (image 0-255 -> 0-1): forests lightened, soft highlights, red rock calmed down, detail sharpened."""
    x = o / 255.0
    L = x.mean(2, keepdims=True)
    x = np.clip(L + (x - L) * np.where(h[..., None] > SNOW_ABOVE, 0.72, 1.06), 0, 1)
    x = 1 - (1 - np.clip(x * 1.75, 0, 1.6) / 1.6) ** 1.45
    x = x / x.max()
    x = x**0.86
    x = np.clip(x, 0, 1).astype(np.float32)
    b = cv2.GaussianBlur(x, (0, 0), 1.6)
    return np.clip(x + 0.5 * (x - b), 0, 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier satellite_tone", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args(argv)
    D = road_folder()
    for f, tool in [("fine/raw.png", "satellite"), ("elevation_raw.npy", "satellite")] + [("fine/" + f, None) for _, f in SPARE_IMAGES]:
        if not os.path.exists(D + f):
            raise region.missing(D + f, tool, None if tool else "Sentinel-2 image of 28 October 2018, see data/route/README.md")
    o = cv2.imread(D + "fine/raw.png")
    H, W = o.shape[:2]
    h = cv2.resize(np.load(D + "elevation_raw.npy"), (W, H))
    x = tone(remove_fog(o, h), h)
    cv2.imwrite(D + "sat.jpg", (x * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 94])

    def crop(X, Y, w=1500):  # 80 pixels per km, from the north-west corner of the frame (-45, 18)
        return (x[int((18 - Y) * 80) - w * 9 // 32 : int((18 - Y) * 80) + w * 9 // 32, int((X + 45) * 80) - w // 2 : int((X + 45) * 80) + w // 2] * 255).astype(
            np.uint8
        )

    q = [cv2.resize(crop(*c), (950, 534), interpolation=3) for c in CHECK_CROPS]
    region.write_check_image("m.jpg", np.vstack([np.hstack(q[:2]), np.hstack(q[2:])]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
