"""OpenStreetMap drawn as a map image: sorts the objects into layers by their tags, turns them into pixels, draws lines and fills, picks the names.

A library, not a tool, shared by the two maps laid on 3D terrain (`road_map`, `topo_map`):

- `outlines(element)`, `shapes(elements, classify, to_pixels)`: the lines and outlines of an Overpass answer (with
  "geometry"), sorted into layers and converted to eighths of a pixel;
- `layer_of(tags)`: the layer of a topographic map (woods, water, roads, trails, houses…); `main_tag(tags)`: the
  plain category of a road map (the value of highway, waterway or natural);
- `draw_lines`, `fill`: one layer drawn in the image;
- `place_name(tags, renames, drop)`: the name to write for a place; `far_enough`: no two names too close;
- `vivid(image)`: stronger colours, for a paper that the 3D render washes out;
- `settings(region, file)`: what a film decides for the map of a region (frame, names…), read from a small JSON.

Data sources: © OpenStreetMap contributors (ODbL), through the Overpass API. This module needs neither a film nor the engine.
"""

import json
import math
import os

import cv2
import numpy as np

from atelier import paths
from atelier.maps import route_line as route

SAMPLES = paths.ROOT + "/examples/regions"  # the settings of the maps of the films already made


def settings(region, file):
    """Return the map settings of a region: the JSON object data/<region>/<file>, else the sample examples/regions/<region>/<file>, else {}.

    The JSON may say {"same_as": "other region"} to share the settings of another region.
    """
    for folder in (paths.DATA, SAMPLES):
        f = f"{folder}/{region}/{file}"
        if os.path.isfile(f):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except ValueError as e:
                raise SystemExit(f"{f} is not a readable JSON file: {e}") from None
            if not isinstance(d, dict):
                raise SystemExit(f"{f} must hold a JSON object")
            return settings(d["same_as"], file) if d.get("same_as") and d["same_as"] != region else d
    return {}


# ---------- from the Overpass answer to pixels


def outlines(element):
    """Return the lines of an OpenStreetMap element: its own for a way, the outer ones of its members for a relation."""
    if element["type"] == "way":
        return [element["geometry"]]
    return [m["geometry"] for m in element.get("members", []) if m.get("geometry") and m.get("role") == "outer"]


def layer_of(t):
    """Return the map layer an OpenStreetMap object goes to, from its tags; None if it is not drawn.

    Layers: bois (woods), field (farmland), built (built-up), glace (glacier), water (water), riv (river), ruis (stream),
    route (road), piste (track), sent (trail), mais (house)."""
    k = (
        "house"
        if "building" in t
        else {"river": "river", "stream": "stream"}.get(t.get("waterway"))
        or {"wood": "wood", "glacier": "ice", "water": "water"}.get(t.get("natural"))
        or {"forest": "wood", "farmland": "field", "residential": "built"}.get(t.get("landuse"))
    )
    if not k and "highway" in t:
        k = {"path": "trail", "footway": "trail", "steps": "trail", "track": "track"}.get(t["highway"], "road")
    return k


def main_tag(t):
    """Return the category of an OpenStreetMap object on a road map: the value of its highway, waterway or natural tag (None if it has none)."""
    return t.get("highway") or t.get("waterway") or t.get("natural")


def shapes(elements, classify, to_pixels, min_points=1):
    """Return {layer: [line, …]}: the lines of the elements, sorted by `classify(tags)`, in eighths of a pixel (for OpenCV with shift=3).

    `to_pixels(lats, lons)` returns (columns, rows); elements that `classify` puts nowhere (None) and lines with fewer
    than `min_points` points are dropped.
    """
    F = {}
    for e in elements:
        k = classify(e.get("tags", {}))
        if not k:
            continue
        for g in outlines(e):
            if len(g) < min_points:
                continue
            a = np.array([(v["lat"], v["lon"]) for v in g if v])
            x, y = to_pixels(a[:, 0], a[:, 1])
            F.setdefault(k, []).append(route.fixed(np.stack([x, y], 1)).reshape(-1, 1, 2))
    return F


def draw_lines(image, lines, colour, width):
    """Draw the lines of a layer (see `shapes`) in the image."""
    for p in lines:
        cv2.polylines(image, [p], False, colour, width, cv2.LINE_AA, route.SUBPIXEL)


def fill(image, outlines_, colour):
    """Fill the outlines of a layer (see `shapes`) in the image."""
    for p in outlines_:
        cv2.fillPoly(image, [p], colour, cv2.LINE_AA, route.SUBPIXEL)


# ---------- names


def place_name(t, renames=None, drop=()):
    """Return the name to write for an OpenStreetMap place (its tags), in capitals; None if it has none in Latin letters.

    `renames`: {name in OpenStreetMap: name to write}; `drop`: pieces of text removed from the names.
    """
    for k in ("name:en", "name"):
        v = t.get(k)
        if v and all(ord(c) < 0x250 for c in v):
            v = (renames or {}).get(v, v)
            for piece in drop:
                v = v.replace(piece, "")
            return v.upper()


def far_enough(x, y, kept, gap):
    """Return whether the point (x, y) is at least `gap` away from every point (x, y, …) of `kept`."""
    return not any(math.hypot(x - q[0], y - q[1]) < gap for q in kept)


# ---------- finishing


def vivid(o, s=1.55, g=1.18):
    """Return the image o with stronger colours (saturation s, gamma g): the 3D render (AgX) washes out light papers."""
    a = o.astype(np.float32) / 255
    m = a.mean(2, keepdims=True)
    return (np.clip(m + (a - m) * s, 0, 1) ** g * 255).astype(np.uint8)
