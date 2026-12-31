"""Finish the ground of a road: valley fog replaced by another date, then ground tones (readable forests, snow held back).

    atelier satellite_tone --region NAME

The images of the other date are the "spare_images" of the road (see atelier/terrain/region.py), the centres of the
check crops its "check_crops". The altitude thresholds below suit high mountains: fog lies under 3300 m, snow above.

Reads in data/<road>/:
  fine/raw.png, elevation_raw.npy               the stitched ground and the elevation (`atelier satellite`)
  the "spare_images" of the road                Sentinel-2 images of another date, with no fog in the valleys
Writes:
  data/<road>/sat.jpg                    the finished ground, 12.5 m per pixel
and a check image work/t/m.jpg (the crops) in the current film folder.

Data sources: modified Copernicus Sentinel-2 data, Copernicus DEM GLO-30 elevation. Keep the credits to reproduce
in a README.md next to the data.
"""

import argparse
import os
import sys

import cv2
import numpy as np

from atelier.terrain import region
from atelier.terrain.satellite import GROUND_STEP, coords, enlarge, images

FOG_BRIGHT = 105  # fog: any pixel brighter than this on its three colours…
FOG_BELOW = 3300  # … below this altitude (above, it is snow)
FOG_MIN_AREA = 3500  # pixels: a smaller patch is not fog
SNOW_ABOVE = 3000  # metres: above, colours slightly muted; below, slightly boosted


def remove_fog(o, h, R):
    """Return the ground o of the road R with the fog banks of the valleys replaced by the image of another date, matched in tone; h: the elevation at the size of o."""
    H, W = o.shape[:2]
    m = ((o.min(2) > FOG_BRIGHT) & (h < FOG_BELOW)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9)))
    n, l, s, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((25, 25))))
    g = np.zeros(n, np.uint8)
    g[1:] = s[1:, 4] > FOG_MIN_AREA
    m = g[l]
    m = cv2.dilate(m, np.ones((61, 61)))
    k = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 18)
    _, _, la, lo = coords(R, GROUND_STEP, 60)
    alt = np.zeros_like(o)
    for _, meridian, east, y0, step, f in images(R, "spare_images"):
        E, N = R.utm(la, lo, meridian)
        s_ = cv2.imread(f)
        t = cv2.remap(s_, enlarge((E - east) / step - 0.5, W, H), enlarge((y0 - N) / step - 0.5, W, H), 1)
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
    region.add_option(p, "region of the road: a folder of data/")
    R = region.select(p.parse_args(argv).region)
    D = R.folder
    for f, tool in [(D + "fine/raw.png", "satellite"), (D + "elevation_raw.npy", "satellite")] + [(f, None) for *_, f in images(R, "spare_images")]:
        if not os.path.exists(f):
            raise region.missing(f, tool, None if tool else "satellite image of another date")
    o = cv2.imread(D + "fine/raw.png")
    H, W = o.shape[:2]
    h = cv2.resize(np.load(D + "elevation_raw.npy"), (W, H))
    x = tone(remove_fog(o, h, R), h)
    cv2.imwrite(D + "sat.jpg", (x * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 94])

    X0, X1, Y0, Y1 = (v / 1000 for v in R.declared_frame)
    k = 1000 / GROUND_STEP  # pixels per km

    def crop(X, Y, w=1500):  # around the point (X, Y) km, counted from the north-west corner of the frame
        i, j = int((Y1 - Y) * k), int((X - X0) * k)
        return (x[max(0, i - w * 9 // 32) : i + w * 9 // 32, max(0, j - w // 2) : j + w // 2] * 255).astype(np.uint8)

    centres = R.road.get("check_crops") or [(X0 + (X1 - X0) * u, Y0 + (Y1 - Y0) * v) for u, v in ((0.3, 0.7), (0.7, 0.7), (0.3, 0.3), (0.7, 0.3))]
    q = [cv2.resize(crop(*c), (950, 534), interpolation=3) for c in centres]
    q += [np.zeros_like(q[0])] * (len(q) % 2)
    region.write_check_image("m.jpg", np.vstack([np.hstack(q[i : i + 2]) for i in range(0, len(q), 2)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
