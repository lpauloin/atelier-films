"""Find where a mountain photo was taken from and which way it looks, by fitting its skyline to the real terrain.

    atelier viewpoint PHOTO X Y [Z] [AZIMUTH] [--region NAME] [--threshold 9] [--focal MM]

  PHOTO     name of the photo, without extension: originals/PHOTO.JPG in the film folder
  X Y       where we think it was taken, in km in the frame of the region (origin: the base camp)
  Z         altitude in km; "-" or nothing: the ground at that place, plus 2 m
  AZIMUTH   rough direction of view in degrees (0 = north, 90 = east); without it, the whole horizon is tried

Reads the elevation of the region (data/<region>/elevation.npy and frame.json, made by `atelier elevation`) and the
focal length of the photo (macOS Spotlight, else EXIF, else 18 mm; `--focal` forces it).
Writes in the film folder:
  work/views3d/PHOTO.json            x, y, z (km), azimuth, elevation_angle, roll in degrees,
                                    focal_length (mm for a 36 mm sensor), error_px_600 (median error in pixels, photo
                                    reduced to 600 wide), columns (number of columns used)
  work/views3d/PHOTO_check.jpg    the skyline read on the photo in red, the computed ridge line in green

`--threshold` (or the ATELIER_SKYLINE_THRESHOLD variable): colour difference beyond which we are no longer in the sky; lower it if the
ridge is pale (mist), raise it if the sky is cloudy. `atelier project_photo PHOTO` then prepares the photo.
"""

import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

from atelier import project
from atelier.terrain import region

THRESHOLD = 9.0  # colour difference (Lab) beyond which a column leaves the sky
FIT_WIDTH = 600  # the photo is reduced to 600 pixels wide for the fit
SENSOR = (23.6, 15.6)  # mm: sensor width (APS-C) for a landscape photo, for a portrait one
DEFAULT_FOCAL = 18.0  # mm, when the photo does not tell its focal length
EYE_HEIGHT = 0.002  # km: the camera is 2 m above the ground
EARTH_RADIUS = 6371.0  # km
REFRACTION = 1.17  # air bends light rays: the Earth looks 17 % larger
RANGES = np.r_[np.arange(0.15, 4, 0.02), np.arange(4, 34, 0.04)]  # distances (km) where the ridge is looked for: dense nearby, up to 34 km


def __getattr__(name):
    """Module attributes read from the current region at the time they are asked for: its elevation (h in km, P its step, X0 and Y1 its west and north edges), C its frame, D its folder."""
    if name in ("h", "P", "X0", "Y1"):
        return region.load().elevation_km()[("h", "P", "X0", "Y1").index(name)]
    if name == "C":
        return json.load(open(region.load().file("frame.json", f"elevation --region {region.current()}")))
    if name == "D":
        return region.load().folder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def fit(f, p, scale, n=40):
    """Return (cost, parameters) that best cancel the residuals f(p); robust Levenberg-Marquardt (Cauchy, 4 px).

    p: the starting point; scale: the scale of each parameter."""
    p = np.array(p, float)
    scale = np.array(scale)
    l = 1e-2
    cost = lambda r: np.log1p((r / 4) ** 2).sum()
    r = f(p)
    c = cost(r)
    for _ in range(n):
        w = 1 / (1 + (r / 4) ** 2)
        J = np.stack([(f(p + np.eye(len(p))[i] * scale[i] * 0.05) - r) / 0.05 for i in range(len(p))], 1)
        A = J.T @ (J * w[:, None])
        g = J.T @ (w * r)
        better = False
        for _ in range(6):
            q = p - np.linalg.solve(A + l * np.diag(np.diag(A) + 1e-9), g) * scale
            r2 = f(q)
            c2 = cost(r2)
            if c2 < c:
                better = c - c2 > 1e-4 * c
                p, r, c = q, r2, c2
                l /= 4
                break
            l *= 5
        if not better:
            break
    return c, p


def altitude(x, y):
    """Return the terrain altitude in km at the points (x, y) in km (numbers or arrays), interpolated; 0 outside the elevation model."""
    h, P, X0, Y1 = region.load().elevation_km()
    return cv2.remap(
        h, ((np.atleast_2d(x) - X0) / P).astype(np.float32), ((Y1 - np.atleast_2d(y)) / P).astype(np.float32), 1, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )


alt = altitude


def ridge(x, y, z, az):
    """Return the ridge line seen from (x, y, z): for each azimuth of `az` (degrees), (angle above the horizon in radians, distance in km).

    The roundness of the Earth and the refraction of the air lower distant mountains."""
    a = np.radians(az)[:, None]
    g = altitude(x + np.sin(a) * RANGES, y + np.cos(a) * RANGES) - RANGES * RANGES / (2 * EARTH_RADIUS * REFRACTION)
    t = (g - z) / RANGES
    return np.arctan(t.max(1)), RANGES[t.argmax(1)]


def skyline(im, threshold=None):
    """Return, for each column of the image, the first row that is no longer sky; `threshold`: see THRESHOLD."""
    threshold = THRESHOLD if threshold is None else threshold
    g = cv2.GaussianBlur(im, (0, 0), 1.5).astype(np.float32)
    L = cv2.cvtColor(g / 255, cv2.COLOR_BGR2Lab)
    H, W = L.shape[:2]
    y = np.zeros(W)
    for c in range(W):
        l = L[:, c]
        ref = l[2:12].mean(0)
        for i in range(12, H):
            if np.abs(l[i] - ref).sum() > threshold:
                break
            ref = ref * 0.9 + l[i] * 0.1  # the sky changes slowly from top to bottom: the reference follows it
        y[c] = i
    return cv2.medianBlur(y.astype(np.float32)[None], 5)[0]


def focal_length(path):
    """Return the focal length of the photo in mm: macOS Spotlight metadata, else EXIF, else 18 mm."""
    try:
        return float(subprocess.run(["mdls", "-raw", "-name", "kMDItemFocalLength", path], capture_output=True, text=True).stdout)
    except (OSError, ValueError):
        pass
    try:
        from PIL import Image

        return float(Image.open(path).getexif().get_ifd(0x8769)[0x920A])
    except Exception:
        print(f"unknown focal length for {path}: assuming {DEFAULT_FOCAL:.0f} mm (give it with --focal)")
        return DEFAULT_FOCAL


def original_photo(n):
    """Return the file of the photo n in originals/; a clear message if it is missing."""
    for ext in ("JPG", "jpg", "JPEG", "jpeg"):
        f = f"{project.D}/originals/{n}.{ext}"
        if os.path.exists(f):
            return f
    raise SystemExit(f"missing photo: {project.D}/originals/{n}.JPG\n(give the name without extension; run the command from the film folder)")


def locate(n, x, y, z=None, az0=None, threshold=None, f=None):
    """Fit the photo n to the terrain, starting from the assumed position (x, y, z) and azimuth az0; write and return the viewpoint found."""
    path = original_photo(n)
    z = float(altitude(x, y)[0, 0]) + EYE_HEIGHT if z is None else z
    f = focal_length(path) if f is None else f
    im = cv2.imread(path)
    im = cv2.resize(im, (FIT_WIDTH, int(FIT_WIDTH * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
    H, W = im.shape[:2]
    c = skyline(im, threshold)
    f0 = f / (SENSOR[0] if W > H else SENSOR[1]) * W  # the focal length in pixels
    u = np.arange(0, W, 4)  # one column out of four
    v = c[u]
    ok = (v > 14) & (v < H * 0.85)  # columns where the skyline is well inside the image

    def residuals(p):
        """the gap in pixels, for each column, between the skyline of the photo and the ridge computed for the viewpoint p"""
        az, ti, ro, lf, dx, dy, dz = p
        F = f0 * np.exp(lf)
        X = (u - W / 2) / F
        Y = (H / 2 - v) / F
        c1, s1 = np.cos(ro), np.sin(ro)
        X, Y = X * c1 - Y * s1, X * s1 + Y * c1
        d = np.stack([X, np.cos(ti) - Y * np.sin(ti), np.sin(ti) + Y * np.cos(ti)], 1)
        a = az + np.degrees(np.arctan2(d[:, 0], d[:, 1]))
        e = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
        m, _ = ridge(x + dx, y + dy, z + dz, a)
        return (e - m) * F

    # 1. the starting azimuth: the one whose ridge line looks most alike, camera held level
    best = None
    for a0 in np.arange(az0 - 24, az0 + 25, 4) if az0 is not None else np.arange(0, 360, 6):
        T = np.median(residuals([a0, 0, 0, 0, 0, 0, 0])[ok]) / f0
        r = residuals([a0, -T, 0, 0, 0, 0, 0])[ok]
        s = np.abs(r - np.median(r)).mean()
        if best is None or s < best[0]:
            best = (s, a0, -T)
    # 2. the fine fit, from five neighbouring azimuths: azimuth, tilt, roll, focal length, position;
    #    the last five are held close to their starting value
    q = None
    for da in (-6, -3, 0, 3, 6):
        r = fit(
            lambda p: np.r_[residuals(p)[ok], np.array([p[2] * 300, p[3] * 150, p[4] * 40, p[5] * 40, p[6] * 200])],
            [best[1] + da, best[2], 0, 0, 0, 0, 0],
            [1, 0.02, 0.02, 0.03, 0.1, 0.1, 0.02],
        )
        if q is None or r[0] < q[0]:
            q = r
    p = q[1]
    e = np.abs(residuals(p)[ok])
    out = {
        "x": x + p[4],
        "y": y + p[5],
        "z": z + p[6],
        "azimuth": p[0] % 360,
        "elevation_angle": float(np.degrees(p[1])),
        "roll": float(np.degrees(p[2])),
        "focal_length": f0 * np.exp(p[3]) / W * 36,
        "error_px_600": float(np.median(e)),
        "columns": int(ok.sum()),
    }
    d = project.D + "/work/views3d"
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(f"{d}/{n}.json", "w"))
    print(n, "focal length", f, "mm ->", {k: round(float(a), 3) for k, a in out.items()})
    # 3. the check image
    r = residuals(p)
    t = im.copy()
    for a, b, w, o in zip(u, v, r, ok):
        if o:
            cv2.circle(t, (int(a), int(b)), 2, (0, 0, 255), -1)
            cv2.circle(t, (int(a), int(b + w)), 1, (0, 255, 0), -1)
    cv2.imwrite(f"{d}/{n}_check.jpg", t)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier viewpoint", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("photo", metavar="PHOTO", help="name of the photo in originals/, without extension")
    p.add_argument("x", metavar="X", type=float, help="assumed position, km east of the origin")
    p.add_argument("y", metavar="Y", type=float, help="assumed position, km north of the origin")
    p.add_argument("z", metavar="Z", nargs="?", default="-", help="altitude in km; '-': the ground, plus 2 m")
    p.add_argument("azimuth", metavar="AZIMUTH", nargs="?", type=float, help="rough direction of view, in degrees")
    p.add_argument("--threshold", type=float, help="colour difference where the sky ends (default: the ATELIER_SKYLINE_THRESHOLD variable, else 9)")
    p.add_argument("--focal", type=float, metavar="MM", help="real focal length of the photo, if its metadata does not hold it")
    region.add_option(p)
    a = p.parse_args(argv)
    try:
        z = None if a.z == "-" else float(a.z)
    except ValueError:
        p.error(f"Z must be an altitude in km or '-': {a.z}")
    region.select(a.region)
    locate(a.photo, a.x, a.y, z, a.azimuth, a.threshold if a.threshold is not None else float(os.environ.get("ATELIER_SKYLINE_THRESHOLD", THRESHOLD)), a.focal)
    return 0


if __name__ == "__main__":
    sys.exit(main())
