"""Draw the road map laid on the terrain of the road: roads, rivers, lakes, towns, tints by altitude.

    atelier road_map [route]          (or route2: the map of the way back)

Reads:
  data/route/elevation.npy, frame.json   the elevation (`atelier road_wide`, `atelier rivers`)
  data/route/osm.json                 roads, rivers and water bodies of OpenStreetMap, with "geometry"
  data/route/names.json                towns of OpenStreetMap (place=city, town)
  data/<road>/rivers.json           the rivers fitted to the road (`atelier rivers <road>`)
  data/<road>/wide.json              the widened road (`atelier road_wide`), if there is one
  data/<road>/road_map.json           what the film decides for this map (optional, see below)
Writes in data/<road>/:
  topo.jpg     the map, M metres per pixel
  topo.json    [X0, X1, Y0, Y1]: its frame in km, in the frame of the region
and a check image work/t/m_<road>.jpg in the current film folder.

Under the bus road (laid in 3D), the road of the map and the town dots are erased; town names are not written
here (they are 3D pins): `write_text` is used by the topographic map.

road_map.json, every key optional:
  {"frame": [X0, X1, Y0, Y1],            the rectangle drawn, in km from the origin of the region (default: its whole frame)
   "metres_per_pixel": 14,
   "renames": {"Kathmandu": "KATMANDOU"}, names as the film writes them
   "drop": [" Bazar"],                   pieces of text removed from the names
   "extra_towns": [["MUGLING", 27.856, 84.558, "town"]],   towns missing from names.json: name, latitude, longitude, city or town
   "big_towns": ["KATMANDOU"],           drawn first, with a larger dot
   "check_centre": [27.80, 85.1],        latitude, longitude of the centre of the check image (default: the middle of the map)
   "same_as": "route"}                   the settings of another road
Without that file in data/<road>/, the one of examples/regions/<road>/ is used: the roads of the Nepal film (route,
route2) keep their map. The module names X0, X1, Y0, Y1, M, FRENCH_NAMES, EXTRA_TOWNS, BIG_TOWNS and CHECK_CENTRE are
those of the road `route`.

Data sources: © OpenStreetMap contributors (ODbL), Copernicus DEM GLO-30 elevation. The font is a macOS one (DIN
Condensed Bold); set `road_map.FONT` to use another one.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

from atelier import paths
from atelier.maps import map_labels, markers, osm_raster, route_line as route, shading
from atelier.maps.osm_raster import vivid
from atelier.maps.projection import RasterFrame
from atelier.terrain import region

DEFAULT_ROAD = "route"  # the road that holds the elevation and OpenStreetMap
SETTINGS = "road_map.json"  # in data/<road>/, else in examples/regions/<road>/
D = paths.DATA + "/route/"  # as it is at import; `draw_map` asks paths.DATA again, so that it follows ATELIER_DATA at any time
METRES_PER_PIXEL = 14.0
FONT = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"  # a macOS font

# paper tints by altitude (blue, green, red) and contour lines
LEVELS = [0, 400, 900, 1600, 2400, 3300, 4500, 9000]
TINTS = [(196, 226, 208), (200, 232, 220), (208, 236, 234), (206, 230, 240), (196, 216, 236), (206, 216, 232), (240, 240, 244), (255, 252, 250)]
CONTOUR_INTERVAL = 250  # metres between two contour lines
# OpenStreetMap roads, from the least to the most important: (category, edge colour, centre colour, thickness)
ROADS = (
    ("tertiary", (150, 165, 170), (255, 255, 255), 4),
    ("secondary", (90, 140, 170), (120, 220, 250), 5),
    ("primary", (70, 110, 175), (90, 185, 245), 6),
    ("trunk", (70, 70, 140), (95, 110, 225), 6),
)
UNDER_THE_BUS = 1.7  # km: within this distance of the bus road, the main roads of the map are erased
BETWEEN_TOWNS = 420  # pixels: no two towns closer than this
CHECK_CROP = (1200, 1300, 2600, 2200)  # the check image: pixels kept above, below, left and right of its centre


def settings(road=DEFAULT_ROAD):
    """Return what the film decides for the map of a road: the content of its road_map.json ({} if it has none)."""
    return osm_raster.settings(road, SETTINGS)


def frame(road=DEFAULT_ROAD):
    """Return the frame of the map of a road (a `RasterFrame`, in km): the one of its settings, else the whole frame of its region."""
    s = settings(road)
    x0, x1, y0, y1 = s["frame"] if "frame" in s else (v / 1000 for v in region.load(road).declared_frame)
    return RasterFrame(x0, x1, y0, y1, s.get("metres_per_pixel", METRES_PER_PIXEL))


def __getattr__(name):
    """Module attributes read from the settings of the road `route` at the time they are asked for: X0, X1, Y0, Y1, M, FRENCH_NAMES, EXTRA_TOWNS, BIG_TOWNS, CHECK_CENTRE."""
    if name in ("X0", "X1", "Y0", "Y1", "M"):
        f = frame()
        return {"X0": f.x0, "X1": f.x1, "Y0": f.y0, "Y1": f.y1, "M": f.m}[name]
    s = settings()
    if name == "FRENCH_NAMES":
        return dict(s.get("renames", {}))
    if name == "EXTRA_TOWNS":
        return [tuple(t) for t in s.get("extra_towns", [])]
    if name == "BIG_TOWNS":
        return tuple(s.get("big_towns", ()))
    if name == "CHECK_CENTRE":
        return tuple(s["check_centre"]) if "check_centre" in s else None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def write_text(o, t, x, y, T, ang, colour=(45, 40, 38), halo=(250, 252, 253), dx=0.0, centred=False):
    """Write the text t of height T into the image o at (x, y), rotated by ang (radians, counter-clockwise), with a light halo.

    The text starts to the right of the point (shifted by dx), or is centred on it with `centred`. Nothing is written
    if it would go over the edge of the image. The font is `road_map.FONT`."""
    map_labels.write_rotated(o, t, x, y, T, ang, FONT, colour, halo, dx, centred)


def place_name(t, road=DEFAULT_ROAD):
    """Return the name to write for an OpenStreetMap place (its tags), in capitals, as the film of this road writes it; None if it has none in Latin letters."""
    s = settings(road)
    return osm_raster.place_name(t, s.get("renames"), s.get("drop", ()))


def px(la, lo, x0=None, y1=None, m=None):
    """Latitude, longitude -> (column, row) on the map whose north-west corner is (x0, y1) km, at m metres per pixel (default: the map of the road `route`)."""
    f = frame() if None in (x0, y1, m) else None
    x, y = region.load().km(np.asarray(la, float), np.asarray(lo, float))
    return RasterFrame(f.x0 if x0 is None else x0, None, None, f.y1 if y1 is None else y1, f.m if m is None else m).pixels(x, y)


def draw_map(reg=DEFAULT_ROAD):
    """Draw the map of the road `reg` and write it in its folder (topo.jpg, topo.json)."""
    D, DS = f"{paths.DATA}/{DEFAULT_ROAD}/", f"{paths.DATA}/{reg}/"  # the road that holds the elevation and OpenStreetMap; the road the map is for
    for path, tool, what in (
        (D + "frame.json", "satellite", "the frame of the elevation of the road"),
        (D + "elevation.npy", "road_wide", "the elevation of the road"),
        (D + "osm.json", None, "roads and rivers of OpenStreetMap"),
        (D + "names.json", None, "towns of OpenStreetMap"),
        (DS + "rivers.json", f"rivers {reg}", "the rivers fitted to the road"),
        (FONT, None, "the macOS font DIN Condensed Bold; set road_map.FONT to use another one"),
    ):
        if not os.path.exists(path):
            raise region.missing(path, tool, what)
    s, F, R = settings(reg), frame(reg), region.load(reg)
    W, H = F.size
    M = F.m

    def pixels(la, lo):
        return F.pixels(*R.km(np.asarray(la, float), np.asarray(lo, float)))

    def km_line(pts, k=1000):
        return np.stack([(pts[:, 0] - F.x0) * k / M, (F.y1 - pts[:, 1]) * k / M], 1)

    # the paper: tint by altitude, contour lines
    z = cv2.remap(np.load(D + "elevation.npy"), *F.elevation_samples(json.load(open(D + "frame.json"))), 1)
    o = shading.tint(z, LEVELS, TINTS)
    a = np.clip(1.6 - shading.contour_distance(z, CONTOUR_INTERVAL, shading.slope(z)), 0, 1) * 0.28
    o = o * (1 - a[..., None]) + np.float32((110, 140, 170)) * a[..., None]
    o = np.clip(o, 0, 255).astype(np.uint8)

    # the OpenStreetMap lines, by category, in eighths of a pixel
    S = osm_raster.shapes(json.load(open(D + "osm.json"))["elements"], osm_raster.main_tag, pixels)
    osm_raster.fill(o, S.get("water", []), (222, 180, 110))
    rivers = json.load(open(DS + "rivers.json"))
    for c_, e_ in (((176, 128, 58), 3), ((226, 180, 104), 0)):  # the dark edge, then the water
        for r in rivers:
            osm_raster.draw_lines(o, [route.fixed(km_line(np.array(r["pts"]))).reshape(-1, 1, 2)], c_, max(3, round(r["l"] * 1000 / M)) + e_)

    # under the bus road (laid in 3D, road_wide), the old road of the map is erased
    PR = np.full((H // 10 + 1, W // 10 + 1), 255, np.uint8)  # a tenth of the size of the map
    if os.path.exists(DS + "wide.json"):
        G = json.load(open(DS + "wide.json"))
        cv2.polylines(PR, [np.int32(km_line(np.array(G["pts"])[G["start"] :, :2], 100))], False, 0, 1)
    PR = cv2.distanceTransform(PR, cv2.DIST_L2, 5) * M / 100 < UNDER_THE_BUS
    for k, ca, co, e in ROADS:
        av = o.copy() if k in ("primary", "trunk") else None
        osm_raster.draw_lines(o, S.get(k, []), ca, e + 3)
        osm_raster.draw_lines(o, S.get(k, []), co, e)
        if av is not None:
            m_ = cv2.resize(PR.astype(np.uint8), (W, H), interpolation=0) > 0
            o[m_] = av[m_]

    # the towns: a dot, except on the bus road where the 3D pins are enough
    big = tuple(s.get("big_towns", ()))
    V = []
    N = [
        (osm_raster.place_name(e["tags"], s.get("renames"), s.get("drop", ())), e["lat"], e["lon"], e["tags"]["place"])
        for e in json.load(open(D + "names.json"))["elements"]
        if e.get("tags", {}).get("place") in ("city", "town")
    ] + [tuple(t) for t in s.get("extra_towns", [])]
    N = [n for n in N if n[0]]
    N.sort(key=lambda n: (n[0] not in big, n[3] != "city"))
    for t, la, lo, k in N:
        x, y = [float(v) for v in pixels(la, lo)]
        if not osm_raster.far_enough(x, y, V, BETWEEN_TOWNS) or not (0 < x < W and 0 < y < H) or any(t == q for *_, q in V):
            continue
        V.append((x, y, t))
        if PR[min(H // 10, int(y / 10)), min(W // 10, int(x / 10))]:
            continue
        r = 26 if t in big else 16
        markers.dot(o, (int(x), int(y)), r, (255, 255, 255), r + 6, (45, 40, 38))
    o = vivid(o)
    cv2.imwrite(DS + "topo.jpg", o, [cv2.IMWRITE_JPEG_QUALITY, 93])
    json.dump(F.bounds, open(DS + "topo.json", "w"))
    print("map", o.shape, "towns:", [q for *_, q in V][:20])
    x, y = pixels(*s["check_centre"]) if "check_centre" in s else (W / 2, H / 2)
    up, down, left, right = CHECK_CROP
    region.write_check_image(
        f"m_{reg}.jpg", cv2.resize(o[max(0, int(y) - up) : int(y) + down, max(0, int(x) - left) : int(x) + right], None, fx=0.38, fy=0.38, interpolation=3)
    )


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier road_map", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "road",
        metavar="ROAD",
        nargs="?",
        default=DEFAULT_ROAD,
        help="the folder of data/ where the map is written: route (default), or route2 for the way back",
    )
    a = p.parse_args(argv)
    draw_map(a.road)
    return 0


if __name__ == "__main__":
    sys.exit(main())
