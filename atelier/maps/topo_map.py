"""Draw the topographic map of a massif: contour lines, rivers, forests, glaciers, roads, trails, houses, names.

    atelier topo_map [--region NAME]

Reads in data/<region>/:
  elevation.npy, frame.json   the elevation (`atelier elevation`)
  osm.json                 all of OpenStreetMap inside the frame (Overpass answer with "geometry"): water, woods,
                           farmland, glaciers, buildings, roads, tracks, trails
  names.json                villages (place) and summits (natural=peak) of OpenStreetMap; if missing, the one of data/route
  topo_map.json            what the film decides for this map (optional, see below)
Writes in the same folder:
  topo.jpg     the map, M metres per pixel
  topo.json    [X0, X1, Y0, Y1]: its frame in km, in the frame of the region
and a check image work/t/m.jpg in the current film folder.

The stages of the journey are not written on the map: in the film they are pins, and must not appear twice.

topo_map.json, every key optional:
  {"frame": [X0, X1, Y0, Y1],            the rectangle drawn, in km from the origin of the region (default: its whole frame)
   "metres_per_pixel": 4,
   "unnamed": ["chhomrong"],             place names not to write: a name that contains one of these words is skipped
                                         (default: the stages of the region)
   "renames": {"Kathmandu": "KATMANDOU"}, names as the film writes them
   "drop": [" Bazar"],                   pieces of text removed from the names
   "check_centre": [-4.7, -17.8]}        x, y in km of the centre of the check image (default: the middle of the map)
Without that file in data/<region>/, the one of examples/regions/<region>/ is used: the Annapurna of the Nepal film
keeps its map. The module names X0, X1, Y0, Y1, CHECK_CENTRE and ANNAPURNA_STAGES are those of the region `annapurna`.

Data sources: © OpenStreetMap contributors (ODbL), Copernicus DEM GLO-30 elevation.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

from atelier import paths
from atelier.maps import osm_raster, route_line as route, shading
from atelier.maps.osm_raster import layer_of  # noqa: F401
from atelier.maps.projection import RasterFrame
from atelier.terrain import region

SETTINGS = "topo_map.json"  # in data/<region>/, else in examples/regions/<region>/
M = 4.0  # metres per pixel, unless the settings of the region say otherwise

# colours (blue, green, red)
PAPER = (222, 238, 243)
FILLS = (("wood", (178, 214, 190)), ("field", (196, 232, 238)), ("built", (190, 212, 232)), ("ice", (250, 240, 222)), ("water", (222, 186, 120)))
CONTOURS = ((40.0, 0.75, 0.55), (200.0, 1.7, 0.95))  # (interval in metres, thickness, opacity): thin lines, index lines
LIGHTER_ABOVE = (3600, 1200)  # the paper gets lighter from 3600 to 4800 m
ICE_ABOVE = (4700, 300)  # contour lines turn from brown to blue from 4700 to 5000 m
BETWEEN_NAMES, BETWEEN_SUMMITS = 210, 60  # pixels
TRAIL_DASH = (11.0, 6)  # pixels: a dash of 6 every 11


def settings(name):
    """Return what the film decides for the map of a region: the content of its topo_map.json ({} if it has none)."""
    return osm_raster.settings(name, SETTINGS)


def frame(R):
    """Return the frame of the map of the region R (a `RasterFrame`, in km): the one of its settings, else the whole frame of the region."""
    s = settings(R.name)
    x0, x1, y0, y1 = s["frame"] if "frame" in s else (v / 1000 for v in R.declared_frame)
    return RasterFrame(x0, x1, y0, y1, s.get("metres_per_pixel", M))


def __getattr__(name):
    """Module attributes read from the settings of the region `annapurna` at the time they are asked for: X0, X1, Y0, Y1, CHECK_CENTRE, ANNAPURNA_STAGES."""
    s = settings(region.DEFAULT)
    if name in ("X0", "X1", "Y0", "Y1") and "frame" in s:
        return s["frame"][("X0", "X1", "Y0", "Y1").index(name)]
    if name == "CHECK_CENTRE" and "check_centre" in s:
        return tuple(s["check_centre"])
    if name == "ANNAPURNA_STAGES":
        return tuple(s.get("unnamed", ()))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def draw_map(R):
    """Draw the topographic map of the region R and write it in its folder (topo.jpg, topo.json)."""
    from atelier.maps import road_map

    D = R.folder
    s, F = settings(R.name), frame(R)
    unnamed = tuple(s["unnamed"]) if "unnamed" in s else tuple(n.lower() for n in R.stages)
    names = D + "names.json" if os.path.exists(D + "names.json") else paths.DATA + "/route/names.json"
    for path, what in (
        (D + "osm.json", "OpenStreetMap inside the frame of the region"),
        (names, "villages and summits of OpenStreetMap"),
        (road_map.FONT, "the macOS font DIN Condensed Bold; set road_map.FONT to use another one"),
    ):
        if not os.path.exists(path):
            raise region.missing(path, None, what)
    h, c = R.elevation()
    W, H = F.size
    z = cv2.remap(cv2.GaussianBlur(h, (0, 0), 1.3), *F.elevation_samples(c), cv2.INTER_CUBIC)
    o = np.full((H, W, 3), PAPER, np.uint8)

    def pixels(la, lo):
        return F.pixels(*R.km(la, lo))

    # the OpenStreetMap shapes, by layer, in eighths of a pixel
    S = osm_raster.shapes(json.load(open(D + "osm.json"))["elements"], osm_raster.layer_of, pixels, min_points=2)

    # the flat fills, then the paper getting lighter with altitude
    for k, col in FILLS:
        osm_raster.fill(o, S.get(k, []), col)
    o = cv2.GaussianBlur(o, (0, 0), 1.2).astype(np.float32)
    hi = np.clip((z - LIGHTER_ABOVE[0]) / LIGHTER_ABOVE[1], 0, 1)[..., None]
    o = o * (1 - hi * 0.6) + np.float32((250, 246, 240)) * hi * 0.6

    # the contour lines: brown, blue on ice; lighter on steep slopes
    g = shading.slope(z)
    ice = np.clip((z - ICE_ABOVE[0]) / ICE_ABOVE[1], 0, 1)[..., None]
    col = np.float32((78, 120, 176)) * (1 - ice) + np.float32((190, 130, 70)) * ice
    for step, ep, al in CONTOURS:
        a = np.clip(ep - shading.contour_distance(z, step, g) + 0.5, 0, 1) * al * np.clip(step / g / 3.2, 0.15, 1)
        o = o * (1 - a[..., None]) + col * a[..., None]
    o = np.clip(o, 0, 255).astype(np.uint8)

    # water, roads, dashed trails, houses
    osm_raster.draw_lines(o, S.get("stream", []), (205, 150, 70), 2)
    osm_raster.draw_lines(o, S.get("river", []), (200, 140, 55), 7)
    osm_raster.draw_lines(o, S.get("track", []), (120, 140, 150), 3)
    osm_raster.draw_lines(o, S.get("road", []), (70, 110, 170), 7)
    osm_raster.draw_lines(o, S.get("road", []), (120, 215, 255), 4)
    for p in S.get("trail", []):
        for a, b in route.dashes(p.reshape(-1, 2) / 8.0, *TRAIL_DASH):
            cv2.line(o, tuple(int(v * 8) for v in a), tuple(int(v * 8) for v in b), (60, 60, 70), 2, cv2.LINE_AA, route.SUBPIXEL)
    osm_raster.fill(o, S.get("house", []), (50, 45, 95))

    # the names: summits first, then villages; never two names too close, never a stage of the journey
    V = []
    for e in sorted(json.load(open(names))["elements"], key=lambda e: ({"peak": 0}.get(e["tags"].get("natural"), 1), e["tags"].get("place") != "village")):
        t = e["tags"]
        n = osm_raster.place_name(t, s.get("renames"), s.get("drop", ()))
        x, y = pixels(e["lat"], e["lon"])
        peak = t.get("natural") == "peak"
        if (
            not n
            or not (60 < x < W - 60 and 60 < y < H - 60)
            or any(q in n.lower() for q in unnamed)
            or not osm_raster.far_enough(x, y, V, BETWEEN_NAMES if not peak else BETWEEN_SUMMITS)
        ):
            continue
        V.append((x, y))
        if peak:
            cv2.fillPoly(o, [np.int32([[x, y - 12], [x - 11, y + 8], [x + 11, y + 8]])], (40, 40, 45), cv2.LINE_AA)
        road_map.write_text(
            o,
            n + (f"  {int(float(t['ele']))} m" if peak and t.get("ele", "").replace(".", "").isdigit() else ""),
            x,
            y + (30 if peak else -20),
            34 if peak else 30,
            0.0,
            centred=True,
        )
    o = osm_raster.vivid(o)
    cv2.imwrite(D + "topo.jpg", o, [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump(F.bounds, open(D + "topo.json", "w"))
    i, j = (int(v) for v in F.pixels(*s["check_centre"])[::-1]) if "check_centre" in s else (H // 2, W // 2)
    region.write_check_image("m.jpg", o[max(0, i - 500) : i + 500, max(0, j - 800) : j + 800])
    print("map", o.shape)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier topo_map", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    region.add_option(p)
    a = p.parse_args(argv)
    draw_map(region.select(a.region))
    return 0


if __name__ == "__main__":
    sys.exit(main())
