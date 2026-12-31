"""Prepare a real massif for 3D: elevation, ground image and the trail of the journey, in the frame of its region.

    atelier elevation [--region NAME]

The region (see atelier/terrain/region.py) gives the origin, the frame, the step, the stages, the days and the summits.

Reads in data/<region>/:
  Copernicus_DSM_COG_10_N28_00_E083_00_DEM.tif …   the elevation tiles that cover the frame (one per degree)
  TCI.tif                                           the ground image (the "satellite" key of the region)
  trails.json                                       trails and roads of OpenStreetMap (Overpass answer with "geometry")
Writes in the same folder:
  elevation.npy   altitudes in metres, one sample every `step` metres, rows from north to south
  sat.jpg      the ground image in the same frame, 10 m per pixel
  trace.json   {"places": {stage: [x, y, z]}, "days": [{"j", "stages", "km", "trace": [[x, y, z], …]}],
                "summits": {name: [x, y, altitude of the terrain, official altitude]}}, in metres from the origin
  frame.json   {STEP, X0, X1, Y0, Y1} in metres

Data sources: Copernicus DEM GLO-30 elevation (copernicus-dem-30m.s3.amazonaws.com), Sentinel-2 image
(sentinel-cogs.s3.us-west-2.amazonaws.com), trails © OpenStreetMap contributors (ODbL). The credits to reproduce
are in data/<region>/README.md.

The names `utm`, `xy`, `geo`, `O`, `D`, `STEP`, `X0`, `X1`, `Y0`, `Y1` of this module are those of the current region.
"""

import argparse
import heapq
import json
import math
import os
import sys

import cv2
import numpy as np

from atelier.terrain import region

# the search for the trail
ROAD_PENALTY = 1.4  # one metre of road or track counts as 1.4 m: between two stages, the footpath is preferred
FOOTPATHS = ("path", "footway", "steps")
TRAIL_STEP = 25  # one point of the trail every 25 m
ALTITUDE_SMOOTHING = 5  # trail altitudes averaged over 5 points: the 30 m elevation model makes steps
SUMMIT_RADIUS = 500  # metres: a summit is the highest sample within 500 m of its coordinates
IMAGE_STEP = 10  # metres per pixel of sat.jpg
_FRAME = ("X0", "X1", "Y0", "Y1")


def utm(la, lo, cm=None):
    """Return (easting, northing) in UTM metres, in the zone of the current region (or of central meridian `cm`)."""
    return region.load().utm(la, lo, cm)


def xy(la, lo):
    """Latitude, longitude -> (x, y) in metres from the origin of the current region."""
    return region.load().xy(la, lo)


def geo(x, y):
    """(x, y) in metres -> latitude, longitude; the inverse of `xy`."""
    return region.load().geo(x, y)


def __getattr__(name):
    """Module attributes read from the current region at the time they are asked for: O, D, STEP, X0, X1, Y0, Y1."""
    if name == "O":  # the origin in UTM metres
        return region.load().O
    if name == "D":  # the data folder, ending with '/'
        return region.load().folder
    if name == "STEP":  # metres between two elevation samples
        return region.load().step
    if name in _FRAME:
        return region.load().declared_frame[_FRAME.index(name)]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------- the Copernicus elevation


def tile_name(lat, lon):
    """Return the Copernicus GLO-30 file name of the tile whose south-west corner is (lat, lon), in whole degrees."""
    return f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM.tif"


def tile(lat, lon, folders):
    """Return the altitudes of one tile (3600 x 3600, north up), looked for in several folders."""
    name = tile_name(lat, lon)
    for d in folders:
        if os.path.exists(d + name):
            t = cv2.imread(d + name, cv2.IMREAD_UNCHANGED)
            if t is None:
                raise SystemExit(f"unreadable elevation tile: {d + name}")
            return t
    raise region.missing(folders[0] + name, what="Copernicus GLO-30 elevation, to download from copernicus-dem-30m.s3.amazonaws.com")


def mosaic(la, lo, folders, side=None):
    """Glue the tiles that cover the latitudes `la` and longitudes `lo`.

    Return (altitudes, latitude of the north edge, longitude of the west edge, samples per degree).
    `side`: each tile is first reduced to side x side samples."""
    north, south = math.floor(float(np.max(la))), math.floor(float(np.min(la)))
    west, east = math.floor(float(np.min(lo))), math.floor(float(np.max(lo)))

    def one(n, e):
        t = tile(n, e, folders)
        return t if side is None else cv2.resize(t, (side, side), interpolation=cv2.INTER_AREA)

    M = np.vstack([np.hstack([one(n, e) for e in range(west, east + 1)]) for n in range(north, south - 1, -1)])
    return M, north + 1, west, M.shape[1] // (east - west + 1)


def dem():
    """Return the raw elevation of the current region: its Copernicus tiles glued together."""
    R = region.load()
    return mosaic(*R.geo(*R.grid()), [R.folder])[0]


def elevations(R):
    """Return the elevation of the region on its grid (metres, rows from north to south)."""
    la, lo = R.geo(*R.grid())
    M, north, west, n = mosaic(la, lo, [R.folder])
    # the first sample of a Copernicus tile sits exactly on its north-west corner: no half pixel to remove
    return cv2.remap(M, ((lo - west) * n).astype(np.float32), ((north - la) * n).astype(np.float32), cv2.INTER_CUBIC)


def ground_image(R):
    """Return the satellite image cropped to the region, 10 m per pixel; with several images, the first one that covers a point wins."""
    X0, X1, Y0, Y1 = R.declared_frame
    size = int((X1 - X0) / IMAGE_STEP), int((Y1 - Y0) / IMAGE_STEP)
    t = None
    for s in R.satellite:
        if s.get("step", IMAGE_STEP) != IMAGE_STEP:
            raise SystemExit(f"region {R.name}: the image {s['file']} is not at {IMAGE_STEP} m per pixel")
        a = cv2.imread(R.file(s["file"], what="Sentinel-2 true colour image (TCI), sentinel-cogs.s3.us-west-2.amazonaws.com"))
        if a is None:
            raise SystemExit(f"unreadable image: {R.folder}{s['file']}")
        # same UTM projection as the region: a plain shift, from the corner of the image to the corner of the frame
        corner = (X0 + R.O[0] - s["east"]) / IMAGE_STEP, (s["north"] - (Y1 + R.O[1])) / IMAGE_STEP
        u = cv2.warpAffine(a, np.float32([[1, 0, corner[0]], [0, 1, corner[1]]]), size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        if t is None:
            t = u
        else:
            empty = t.max(2) == 0
            t[empty] = u[empty]
    return t


# ---------- the trail


def trail_network(path, to_xy):
    """Read the OpenStreetMap trails -> ({point: [(neighbour, counted length)]}, {point: (x, y)}); a point is (lat, lon), rounded."""
    G, P = {}, {}
    for w in json.load(open(path))["elements"]:
        g = [(round(p["lat"], 6), round(p["lon"], 6)) for p in w["geometry"]]
        for a in g:
            if a not in P:
                P[a] = to_xy(*a)
        for a, b in zip(g, g[1:]):
            d = math.dist(P[a], P[b]) * (1 if w["tags"]["highway"] in FOOTPATHS else ROAD_PENALTY)
            G.setdefault(a, []).append((b, d))
            G.setdefault(b, []).append((a, d))
    return G, P


def shortest_path(G, a, b):
    """Return the shortest path from a to b in the network (Dijkstra): the list of points, or None if they are not connected."""
    d = {a: 0}
    pr = {}
    q = [(0, a)]
    while q:
        c, u = heapq.heappop(q)
        if u == b:
            break
        if c > d[u]:
            continue
        for v, k in G[u]:
            if c + k < d.get(v, 1e18):
                d[v] = c + k
                pr[v] = u
                heapq.heappush(q, (c + k, v))
    if b not in d:
        return None
    r = [b]
    while r[-1] != a:
        r.append(pr[r[-1]])
    return r[::-1]


def trail(R, h):
    """Trace the journey on foot: position of the stages and path of each day along the trails -> {"places", "days"}."""
    X0, _, _, Y1 = R.declared_frame

    def z(x, y):
        return float(cv2.remap(h, np.float32([[(x - X0) / R.step]]), np.float32([[(Y1 - y) / R.step]]), 1)[0, 0])

    G, P = trail_network(R.file("trails.json", what="OpenStreetMap trails, Overpass answer with 'geometry'"), R.xy)
    K = list(G)
    A = np.array([P[k] for k in K])

    def nearest(la, lo):
        """the nearest point of the network, and its distance"""
        q = np.hypot(*(A - np.array(R.xy(la, lo))).T)
        i = int(q.argmin())
        return K[i], q[i]

    out = {"places": {}, "days": []}
    for n, (a, b) in R.stages.items():
        x, y = R.xy(a, b)
        out["places"][n] = [x, y, z(x, y)]
        print(n, "distance to the trail %.0f m, altitude %.0f" % (nearest(a, b)[1], z(x, y)))
    for day, stages in R.days:
        r = []
        for a, b in zip(stages, stages[1:]):
            v = shortest_path(G, nearest(*R.stages[a])[0], nearest(*R.stages[b])[0])
            if v is None:
                print("NO TRAIL BETWEEN", a, "AND", b, ": straight line")
                v = [nearest(*R.stages[a])[0], nearest(*R.stages[b])[0]]
            r += v[1 if r else 0 :]
        p = np.array([P[k] for k in r])
        c = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        n = max(2, int(c[-1] / TRAIL_STEP))
        q = np.linspace(0, c[-1], n)
        p = np.c_[np.interp(q, c, p[:, 0]), np.interp(q, c, p[:, 1])]
        zz = np.array([z(*a) for a in p])
        k = np.ones(ALTITUDE_SMOOTHING) / ALTITUDE_SMOOTHING
        zz = np.convolve(np.pad(zz, ALTITUDE_SMOOTHING // 2, mode="edge"), k, "valid")
        d = np.diff(zz)
        out["days"].append(
            {"j": day, "stages": stages, "km": round(c[-1] / 1000, 1), "trace": [[round(a, 1), round(b, 1), round(float(t), 1)] for (a, b), t in zip(p, zz)]}
        )
        print(day, stages, "%.1f km  +%.0f -%.0f" % (c[-1] / 1000, d[d > 0].sum(), -d[d < 0].sum()))
    return out


def summits(R, h):
    """Return {name: [x, y, altitude of the terrain, official altitude]}: each summit is put on the highest sample nearby."""
    X0, _, _, Y1 = R.declared_frame
    r = max(1, round(SUMMIT_RADIUS / R.step))  # in samples
    out = {}
    for n, (a, b, e) in R.summits.items():
        x, y = R.xy(a, b)
        i, k = int((Y1 - y) / R.step), int((x - X0) / R.step)
        if not (r <= i < h.shape[0] - r and r <= k < h.shape[1] - r):
            raise SystemExit(f"region {R.name}: the summit '{n}' is outside the frame, or less than {r * R.step:.0f} m from its edge")
        w = h[i - r : i + r + 1, k - r : k + r + 1]
        m = np.unravel_index(w.argmax(), w.shape)
        out[n] = [X0 + (k - r + m[1]) * R.step, Y1 - (i - r + m[0]) * R.step, float(w.max()), e]
    return out


def prepare(R):
    """Make elevation.npy, sat.jpg, trace.json and frame.json of the region."""
    X0, X1, Y0, Y1 = R.declared_frame
    if not os.path.isdir(R.folder):
        raise region.missing(R.folder, what="the folder of the region, with its elevation tiles")
    h = elevations(R)
    np.save(R.folder + "elevation.npy", h.astype(np.float32))
    if R.satellite:
        t = ground_image(R)
        cv2.imwrite(R.folder + "sat.jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print("elevation", h.shape, h.min(), h.max(), "satellite", t.shape, "empty", float((t.max(2) == 0).mean()))
    else:
        print("elevation", h.shape, h.min(), h.max(), "; no ground image: the region declares no 'satellite'")
    if R.stages:
        out = trail(R, h)
        out["summits"] = summits(R, h)
        json.dump(out, open(R.folder + "trace.json", "w"), ensure_ascii=False)
    else:
        print("no trail: the region declares no 'stages'")
    json.dump({"STEP": R.step, "X0": X0, "X1": X1, "Y0": Y0, "Y1": Y1}, open(R.folder + "frame.json", "w"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier elevation", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    region.add_option(p)
    a = p.parse_args(argv)
    prepare(region.select(a.region))
    return 0


if __name__ == "__main__":
    sys.exit(main())
