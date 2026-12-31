"""Lay the OpenStreetMap rivers along the widened road: they run beside it without passing under it, dig their bed, become 3D water.

    atelier rivers ROAD

The road has been widened and its hairpins spread (`atelier road_wide`): a river left at its real place would
run under the roadway. So each river follows the displacement of the road, then moves away from it while staying
on the same side (except at bridges).

Reads:
  data/<road>/elevation_raw.npy    the original elevation (`atelier satellite`)
  data/<road>/osm.json         rivers (waterway=river) and water bodies (natural=water) of OpenStreetMap, with "geometry"
                               (both in the folder of the "data_from" road, when the road names one)
  data/<road>/frame.json, wide.json      the frame and the widened road (`atelier road_wide`)
  the real course of the road     trail.trace(road, raw=True)
Writes in data/<road>/:
  elevation.npy  the elevation: beds dug, roadbed carved again on top
  rivers.json   [{"l": width in km, "pts": [[x, y] in km]}]
  water.png         the water mask (rivers and lakes), in the frame and at the scale of the road map

Data sources: © OpenStreetMap contributors (ODbL), Copernicus DEM GLO-30 elevation.
The rivers drawn wider are the "main_rivers" of the road (OpenStreetMap names, in its region.json); the water mask
is in the frame of the road map (`atelier road_map`).
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

from atelier import paths
from atelier.terrain import region
from atelier.maps import road_map
from atelier.terrain.road_wide import WIDTH, carve, data_road, smooth

HALF_WIDTH = 0.013  # km: a river is 26 m wide…
HALF_WIDTH_MAIN = 0.034  # … a main one, 68 m
TOO_SHORT = 0.06  # km: a shorter stretch is not drawn
RIVER_STEP = 0.05  # km between two points of a river
FAR_FROM_ROAD = 4  # km: a river that never comes closer is not moved, and digs no bed
BELOW_GROUND = 0.007  # km: the water is 7 m below the lowest point nearby
BANK = 0.10  # km: width of the bank, from the bed to the untouched ground


def fit_to_road(q, P, B, tn, hw):
    """Fit the river q (points in km) to the road: it follows its displacement P -> B, then moves off the roadway while staying on the same side.

    tn: the direction of the road at each point of B; hw: half-width of the river. Return (points, is it near the road?)."""

    def nearest(q, A):
        d = np.stack([np.hypot(q[:, 0, None] - A[None, a : a + 400, 0], q[:, 1, None] - A[None, a : a + 400, 1]).min(1) for a in range(0, len(A), 400)], 1)
        i = d.argmin(1) * 400
        return np.array([k + int(np.hypot(*(A[k : k + 400] - p).T).argmin()) for k, p in zip(i, q)]), d.min(1)

    i, d = nearest(q, P)
    if d.min() > FAR_FROM_ROAD:
        return q, False
    q = q + (B[i] - P[i]) * np.exp(-((d / 1.3) ** 2))[:, None]
    i, d = nearest(q, B)
    n = np.stack([-tn[i, 1], tn[i, 0]], 1)
    sd = ((q - B[i]) * n).sum(1)
    m = WIDTH / 2 + 0.02 + hw
    if len(q) > 8 and d.min() < m * 1.5:
        c = np.tanh(sd / 0.05)
        g = np.exp(-0.5 * (np.arange(-40, 41) / 14.0) ** 2)
        g /= g.sum()
        c = np.convolve(np.pad(c, 40, mode="edge"), g, "valid")
        c = np.clip(c * 3, -1, 1)
        u = np.clip((m * 1.5 - d) / (m * 0.5), 0, 1)
        target = np.where(np.abs(sd) < m, c * m, sd)
        q = q + n * ((target - sd) * np.maximum(u, d < m))[:, None]
        w = np.convolve(np.pad((d < m * 2).astype(float), 12, mode="edge"), np.ones(25) / 25, "valid")[:, None]
        q = q * (1 - w) + smooth(q, 3) * w
    return q, True


def lay_rivers(reg):
    """Fit the rivers to the road `reg`, dig their bed and write elevation.npy, rivers.json and water.png."""
    from atelier.terrain import trail

    if not region.is_road(reg):
        raise SystemExit(f"'{reg}' is not a road: {paths.DATA}/{reg}/region.json must have a \"road\" key (see atelier/terrain/region.py)")
    source = data_road(reg)
    main_rivers = set(region.load(reg).road.get("main_rivers", ()))
    F = road_map.frame(reg)  # the frame of the road map: the water mask is drawn in it
    X0, X1, Y0, Y1, M = F.x0, F.x1, F.y0, F.y1, F.m
    px = lambda la, lo: road_map.px(la, lo, reg, X0, Y1, M)
    ds, d_ = f"{paths.DATA}/{source}/", f"{paths.DATA}/{reg}/"
    for path, tool, what in (
        (ds + "elevation_raw.npy", "satellite", "the original elevation of the road"),
        (ds + "osm.json", None, "rivers and water bodies of OpenStreetMap"),
        (d_ + "frame.json", "road_wide", "the frame of the elevation"),
        (d_ + "wide.json", f"road_wide {reg}", "the widened road"),
    ):
        if not os.path.exists(path):
            raise region.missing(path, tool, what)
    h = np.load(ds + "elevation_raw.npy")
    c = json.load(open(d_ + "frame.json"))
    J = json.load(open(d_ + "wide.json"))
    osm = json.load(open(ds + "osm.json"))["elements"]
    k = J["start"]
    B = np.array(J["pts"])[k:, :2]  # the widened road
    P = trail.trace(reg, True)[0][k:, :2]  # the real course
    t = np.gradient(smooth(B, 3), axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    p = c["STEP"] / 1000
    x0, y1 = c["X0"] / 1000, c["Y1"] / 1000

    # the rivers: fitted to the road, and their bed (distance to the water's edge, altitude of the water)
    R = []
    bed = np.full(h.shape, 9.0, np.float32)
    zl = np.zeros(h.shape, np.float32)
    for e in osm:
        g = e.get("tags", {})
        if g.get("waterway") != "river" or e["type"] != "way":
            continue
        a = np.array([(v["lat"], v["lon"]) for v in e["geometry"] if v])
        x, y = px(a[:, 0], a[:, 1])
        q = np.stack([X0 + x * M / 1000, Y1 - y * M / 1000], 1)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        if s[-1] < TOO_SHORT:
            continue
        u = np.linspace(0, s[-1], max(2, int(s[-1] / RIVER_STEP)))
        q = np.stack([np.interp(u, s, q[:, i]) for i in (0, 1)], 1)
        nm = g.get("name:en") or g.get("name")
        hw = HALF_WIDTH_MAIN if nm in main_rivers else HALF_WIDTH
        q, v = fit_to_road(q, P, B, t, hw)
        R.append(dict(l=hw * 2, pts=np.round(q, 4).tolist()))
        if not v:
            continue
        z = cv2.remap(h, np.float32((q[:, 0] - x0) / p)[None], np.float32((y1 - q[:, 1]) / p)[None], 1)[0] / 1000
        b = np.array([z[max(0, i - 6) : i + 7].min() for i in range(len(z))])
        z = smooth(b[:, None], 5)[:, 0] - BELOW_GROUND
        for (X, Y), a_ in zip(q, z):
            ci, cj = int((y1 - Y) / p), int((X - x0) / p)
            if not (6 < ci < h.shape[0] - 7 and 6 < cj < h.shape[1] - 7):
                continue
            w = np.s_[max(0, ci - 5) : max(0, min(h.shape[0], ci + 6)), max(0, cj - 5) : max(0, min(h.shape[1], cj + 6))]
            ii, jj = np.mgrid[w]
            D = np.hypot(x0 + jj * p - X, y1 - ii * p - Y) - hw
            m = D < bed[w]
            bed[w] = np.where(m, D, bed[w])
            zl[w] = np.where(m, a_, zl[w])

    # the elevation: beds dug (never raised), then the roadbed on top
    u = np.clip((bed - 0.01) / BANK, 0, 1)
    w = 1 - u * u * (3 - 2 * u)
    H = (h * (1 - w) + np.minimum(zl * 1000, h) * w).astype(np.float32)
    H, _ = carve(H, c, B, np.array(J["pts"])[k:, 2])
    np.save(d_ + "elevation.npy", H)
    json.dump(R, open(d_ + "rivers.json", "w"))

    # the water mask, at the scale of the road map: rivers, then lakes
    W_, H_ = int((X1 - X0) * 1000 / M), int((Y1 - Y0) * 1000 / M)
    E = np.zeros((H_, W_), np.uint8)
    for r in R:
        cv2.polylines(
            E,
            [np.int32(np.stack([(np.array(r["pts"])[:, 0] - X0) * 1000 / M, (Y1 - np.array(r["pts"])[:, 1]) * 1000 / M], 1) * 8).reshape(-1, 1, 2)],
            False,
            255,
            max(2, round(r["l"] * 1000 / M)),
            cv2.LINE_AA,
            3,
        )
    for e in osm:
        if (e.get("tags", {}).get("natural")) != "water":
            continue
        for q in [e["geometry"]] if e["type"] == "way" else [m["geometry"] for m in e.get("members", []) if m.get("geometry") and m.get("role") == "outer"]:
            a = np.array([(v["lat"], v["lon"]) for v in q if v])
            x, y = px(a[:, 0], a[:, 1])
            cv2.fillPoly(E, [np.int32(np.stack([x, y], 1) * 8).reshape(-1, 1, 2)], 255, cv2.LINE_AA, 3)
    cv2.imwrite(d_ + "water.png", E)
    F = np.zeros_like(E)
    cv2.polylines(F, [np.int32(np.stack([(B[:, 0] - X0) * 1000 / M, (Y1 - B[:, 1]) * 1000 / M], 1))], False, 255, int(WIDTH * 1000 / M * 0.9))
    print(reg, len(R), "rivers; share of the road covered by water: %.1f %%" % (100 * (E[F > 0] > 128).mean()))


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier rivers", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("road", metavar="ROAD", help='the road: a folder of data/ whose region.json has a "road" key')
    a = p.parse_args(argv)
    lay_rivers(a.road)
    return 0


if __name__ == "__main__":
    sys.exit(main())
