"""Widen the bus road to the scale of the bus: hairpins spread so they do not touch, roadbed carved into the terrain.

    atelier road_wide ROAD [ROAD…]

A real bus would be invisible on a real road: here the road is WIDTH km wide (the bus is at the same scale, see
examples/nepal/scenes/bus.py). Two neighbouring hairpins would overlap: they are spread apart, keeping a supple
curve close to the real course.

Reads:
  data/<road>/elevation_raw.npy, frame.json   the original elevation (`atelier satellite`); if elevation_raw.npy is missing,
                                             elevation.npy is first copied to it. A road whose settings say
                                             "data_from" reads them in the folder of that other road
  the real course of each road               trail.trace(road, raw=True): road.json (`atelier road`), or for a road
                                             that starts on a trail ("after_trail") the trail and its OSRM itinerary
Writes in data/<road>/:
  elevation.npy   the elevation with the roadbed
  wide.json   {"start": first widened point, "width": width in km, "pts": [[x, y, z] in km, every 100 m]}
and, for a road with "data_from": frame.json and sat.jpg, copied from that road.

A road is a region whose region.json has a "road" key (see atelier/terrain/region.py). With "starts_at", the stretch
before that stage (a trail) is left as it is, and the U-turn loop of the itinerary at that stage is replaced by a
gentle curve. Otherwise the road is widened from end to end.
"""

import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

from atelier import paths
from atelier.terrain import region

WIDTH = 0.13  # km: width of the road, at the scale of the bus
GAP = 0.24  # km: smallest distance between two neighbouring passes of the road (two hairpins)


def data_road(reg):
    """Return the road whose original elevation, frame, ground image and OpenStreetMap extract the road `reg` uses: itself, unless its settings say "data_from"."""
    return region.load(reg).road.get("data_from") or reg


def smooth(A, sg):
    """Return the columns of A (one row per point of the road) filtered by a Gaussian of sg points."""
    n = int(sg * 4)
    g = np.exp(-0.5 * (np.arange(-n, n + 1) / sg) ** 2)
    g /= g.sum()
    return np.stack([np.convolve(np.pad(A[:, i], n, mode="edge"), g, "valid") for i in range(A.shape[1])], 1)


def spread(A, rounds=350, ec=GAP + 0.06, m0=7, m1=420):
    """Return the road A with its neighbouring passes pushed apart, keeping a supple curve close to the real course.

    Two points repel each other when they are between m0 and m1 points apart along the road and closer than ec km;
    rounds: number of relaxation rounds."""
    B = smooth(A, 2.5)
    R = B.copy()
    n = len(A)
    off = np.arange(m0, m1)
    I = np.arange(n)[:, None] + off
    ok = I < n
    I = np.minimum(I, n - 1)
    for t in range(rounds):
        d = B[:, None] - B[I]
        l = np.hypot(d[..., 0], d[..., 1]) + 1e-6
        f = np.where(ok, np.clip(ec - l, 0, None), 0) / l
        v = d * f[..., None]
        F = v.sum(1)
        c = (f > 0).sum(1).astype(float)
        np.subtract.at(F, I.ravel(), v.reshape(-1, 2))
        np.add.at(c, I.ravel(), (f > 0).ravel().astype(float))
        F /= np.maximum(c, 1)[:, None]
        B = smooth(B + 0.55 * F + 0.004 * (R - B), 1.0)  # push apart, pull gently back to the real course, smooth
    return B


def tight_spots(B, l=GAP, m0=8, m1=420):
    """Return the passes of the road B that are still too close: [(km from the start, distance to the neighbouring pass)] where it is under l km."""
    return [
        (i / 10, round(float(np.hypot(*(B[i + m0 : i + m1] - B[i]).T).min()), 2))
        for i in range(0, len(B) - m0)
        if np.hypot(*(B[i + m0 : i + m1] - B[i]).T).min() < l
    ]


def carve(h, c, B, z=None):
    """Carve a flat roadbed WIDTH km wide along the road B, its banks blended into the mountain -> (elevation, altitude of the road).

    h: elevation in metres; c: its frame; z: altitude of each point of the road in km (default: the smoothed ground)."""
    p = c["STEP"] / 1000
    x0, y1 = c["X0"] / 1000, c["Y1"] / 1000
    if z is None:
        z = cv2.remap(h, np.float32((B[:, 0] - x0) / p)[None], np.float32((y1 - B[:, 1]) / p)[None], 1)[0] / 1000
        z = smooth(z[:, None], 6)[:, 0]
    k = np.arange(0, len(B) - 1, 0.25)
    j = np.arange(len(B))
    Q = np.stack([np.interp(k, j, B[:, 0]), np.interp(k, j, B[:, 1]), np.interp(k, j, z)], 1)
    dm = np.full(h.shape, 9.0, np.float32)
    zz = np.zeros(h.shape, np.float32)
    r = 10
    for x, y, a in Q:
        ci, cj = int((y1 - y) / p), int((x - x0) / p)
        s = np.s_[max(0, ci - r) : ci + r + 1, max(0, cj - r) : cj + r + 1]
        ii, jj = np.mgrid[s]
        d = np.hypot(x0 + jj * p - x, y1 - ii * p - y)
        m = d < dm[s]
        dm[s] = np.where(m, d, dm[s])
        zz[s] = np.where(m, a, zz[s])
    u = np.clip((dm - (WIDTH / 2 + 0.03)) / 0.13, 0, 1)
    w = 1 - u * u * (3 - 2 * u)
    return (h * (1 - w) + zz * 1000 * w).astype(np.float32), z


def widen(reg, elevations):
    """Widen the road `reg` and carve its roadbed; `elevations` keeps the original elevations already read."""
    from atelier.terrain import trail

    source = data_road(reg)
    ds, d = f"{paths.DATA}/{source}/", f"{paths.DATA}/{reg}/"
    if source not in elevations:
        if not os.path.exists(ds + "elevation_raw.npy"):
            if not os.path.exists(ds + "elevation.npy"):
                raise region.missing(ds + "elevation_raw.npy", "satellite", "the original elevation of the road")
            shutil.copy(ds + "elevation.npy", ds + "elevation_raw.npy")
        if not os.path.exists(ds + "frame.json"):
            raise region.missing(ds + "frame.json", "satellite", "the frame of the elevation of the road")
        elevations[source] = np.load(ds + "elevation_raw.npy"), json.load(open(ds + "frame.json"))
    h, c = elevations[source]
    os.makedirs(d, exist_ok=True)
    P, S, L = trail.trace(reg, raw=True)
    start = region.load(reg).road.get("starts_at")  # the stage where the roadway starts; before it there is a trail, which is not widened
    i = int(np.searchsorted(S, L[start][0])) if start else 0
    B = P[:, :2].copy()
    if i:  # the loop in the village (a U-turn of the routing engine): go straight through, in a gentle curve
        a, b = i - 9, i + 27
        ta, tb = (B[a] - B[a - 8]), (B[b + 8] - B[b])
        l = np.hypot(*(B[b] - B[a]))
        ta, tb = ta / np.hypot(*ta) * l, tb / np.hypot(*tb) * l
        u = np.linspace(0, 1, b - a + 1)[:, None]
        B[a : b + 1] = (2 * u**3 - 3 * u**2 + 1) * B[a] + (u**3 - 2 * u**2 + u) * ta + (3 * u**2 - 2 * u**3) * B[b] + (u**3 - u**2) * tb
    R = B[i:].copy()
    R[30 if i else 0 :] = spread(B[i + 30 if i else 0 :])  # the first 3 km after the trail do not move
    if i:  # gradual join between the course left as it is and the spread course
        u = np.clip((np.arange(len(R)) - 30) / 25, 0, 1)[:, None]
        R = B[i:] * (1 - u) + R * u
    B[i:] = R
    s = tight_spots(R[30 if i else 0 :])
    H, z = carve(h, c, R)
    np.save(d + "elevation.npy", H)
    Z = np.r_[P[:i, 2] - trail.ABOVE_ROAD, z]  # the trail before the road keeps its altitude, brought back to the ground
    json.dump({"start": i, "width": WIDTH, "pts": [[round(float(v), 4) for v in (*b, a)] for b, a in zip(B, Z)]}, open(d + "wide.json", "w"))
    print(
        reg,
        "passes still too close:",
        len(s),
        s[:: max(1, len(s) // 6)],
        "largest shift from the real course (km):",
        round(float(np.hypot(*(B - P[:, :2]).T).max()), 2),
    )
    if source != reg:
        shutil.copy(ds + "frame.json", d)
        shutil.copy(ds + "sat.jpg", d)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier road_wide", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roads", nargs="+", metavar="ROAD", help='the roads to process: folders of data/ whose region.json has a "road" key')
    a = p.parse_args(argv)
    for reg in a.roads:
        if not region.is_road(reg):
            raise SystemExit(f"'{reg}' is not a road: {paths.DATA}/{reg}/region.json must have a \"road\" key (see atelier/terrain/region.py)")
    elevations = {}
    for reg in a.roads:
        widen(reg, elevations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
