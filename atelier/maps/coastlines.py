"""The coastline of the world for every 2D map: reads the Natural Earth land polygons, picks those of a zone, draws the land.

A library, not a tool. One reader for all the maps (`light_map`, `itinerary`, `sea_chart`, and the maps drawn by the
styles):

    from atelier.maps import coastlines
    rings = coastlines.rings(41.0, 43.2, 8.0, 10.0)    # Corsica: a list of arrays of (longitude, latitude)
    land = coastlines.land_mask([to_screen(r) for r in rings], W, H)

- `read_polygons(path)`: the polygons of a shapefile;
- `land_polygons()`: all the land of the world, read on first use and kept for the whole process;
- `rings(lat0, lat1, lon0, lon1)`, `select(zone, near, crop)`: the coastline that touches a zone;
- `land_mask`, `coast_distance`, `band`, `shoreline`: the land as a mask, the distance to the coast (for the pale
  lines drawn in the sea), the stroke of the shore.

Data: the Natural Earth "10m land" coastline (public domain), file `data/coastlines/ne_10m_land.shp`
(https://www.naturalearthdata.com/downloads/10m-physical-vectors/). Nothing is read at import; the `data/` folder
can be moved with the `ATELIER_DATA` environment variable.
"""

import functools
import struct

import cv2
import numpy as np

from atelier import paths

FILE = ("coastlines", "ne_10m_land.shp")  # in data/
ZONE_MARGIN = 25  # degrees kept around the requested zone when a continent is cut
POLYGON = 5  # shape type of a polygon in a shapefile


def coastline_file():
    """Return the path of the coastline file; if it is missing, say which file to download and where to put it."""
    try:
        return paths.data_file(*FILE)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{e}\nTravel maps need the Natural Earth '10m land' coastline (public domain): download ne_10m_land.zip from "
            f"https://www.naturalearthdata.com/downloads/10m-physical-vectors/ and unzip it into {paths.DATA}/coastlines/"
        ) from None


def read_polygons(path):
    """Return the polygons of a shapefile: [((lon0, lat0, lon1, lat1), [ring, …]), …], a ring being an array of (longitude, latitude).

    The file is a 100-byte header, then records (a big-endian header of 8 bytes, then the shape in little-endian);
    only polygons (type 5) are kept. The arrays are read-only views of the file content.
    """
    b = open(path, "rb").read()
    i = 100
    R = []
    while i < len(b):
        n = struct.unpack(">i", b[i + 4 : i + 8])[0] * 2  # length of the record, counted in 16-bit words in the file
        r = b[i + 8 : i + 8 + n]
        i += 8 + n
        if struct.unpack("<i", r[:4])[0] != POLYGON:
            continue
        box = struct.unpack("<4d", r[4:36])
        parts, points = struct.unpack("<2i", r[36:44])
        starts = list(struct.unpack(f"<{parts}i", r[44 : 44 + 4 * parts])) + [points]
        P = np.frombuffer(r, "<f8", points * 2, 44 + 4 * parts).reshape(-1, 2)
        R.append((box, [P[a:c] for a, c in zip(starts[:-1], starts[1:])]))
    return R


@functools.lru_cache(1)
def land_polygons():
    """Return all the land of the world (see `read_polygons`), read once per process from the Natural Earth file."""
    return read_polygons(coastline_file())


def select(zone, near=None, crop=True, polygons=None):
    """Return the coastline that touches a zone: a list of rings in (longitude, latitude).

    `zone` = (lat0, lat1, lon0, lon1): a polygon is kept when its bounding box touches it. `near`, a wider box in the
    same order (default: the zone and 25 degrees around): a ring needs at least 4 points inside it. With `crop`, a ring
    with more than half of its points inside `near` is reduced to those points; otherwise it is kept whole (cut, a
    continent would be closed by a straight line). `polygons`: other polygons than the land of the world.
    """
    lat0, lat1, lon0, lon1 = zone
    a0, a1, o0, o1 = near or (lat0 - ZONE_MARGIN, lat1 + ZONE_MARGIN, lon0 - ZONE_MARGIN, lon1 + ZONE_MARGIN)
    R = []
    for (x0, y0, x1, y1), rings_ in land_polygons() if polygons is None else polygons:
        if x1 < lon0 or x0 > lon1 or y1 < lat0 or y0 > lat1:
            continue
        for p in rings_:
            m = (p[:, 0] > o0) & (p[:, 0] < o1) & (p[:, 1] > a0) & (p[:, 1] < a1)
            if m.sum() >= 4:
                R.append(p[m] if crop and m.sum() > len(p) * 0.5 else p)
    return R


@functools.lru_cache(2)
def rings(lat0, lat1, lon0, lon1):
    """Return the coastline that touches the zone (see `select`), kept in memory for the last two zones asked."""
    return select((lat0, lat1, lon0, lon1))


# ---------- drawing the land


def land_mask(rings_on_screen, W, H, around=0, limit=6):
    """Return the mask of the land (0 or 255, smooth edge) of a W x H image, from rings already projected to screen pixels.

    A ring entirely further than `around` screens from the image is skipped; coordinates are clipped to `limit`
    screens on each side before drawing (OpenCV misdraws very large numbers).
    """
    m = np.zeros((H, W), np.uint8)
    for p in rings_on_screen:
        if p[:, 0].max() < -around * W or p[:, 0].min() > (1 + around) * W or p[:, 1].max() < -around * H or p[:, 1].min() > (1 + around) * H:
            continue
        cv2.fillPoly(m, [np.int32(np.clip(p, -limit * W, (limit + 1) * W) * 8)], 255, cv2.LINE_AA, 3)
    return m


def coast_distance(mask, inland=False):
    """Return the distance to the coast, at a quarter of the size of the mask, counted in pixels of a 1080-line image.

    On the sea side by default (0 on land); `inland`: on the land side (0 at sea). Enlarge it with `cv2.resize`.
    """
    H, W = mask.shape[:2]
    land = cv2.threshold(cv2.resize(mask, (W // 4, H // 4), interpolation=cv2.INTER_AREA), 127, 255, 0)[1]
    return cv2.distanceTransform(land if inland else 255 - land, cv2.DIST_L2, 3) * 4 / (H / 1080)


def band(distance, at, width):
    """Return a line of the given half-width following the coast at the distance `at`: 1 on the line, 0 away from it."""
    return np.clip(1 - np.abs(distance - at) / width, 0, 1)


def shoreline(image, mask, colour, sigma, strength):
    """Return the image (real numbers) with the edge of the land mask stroked in `colour`; `sigma` softens it, `strength` darkens it."""
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    e = (cv2.GaussianBlur(edge, (0, 0), sigma).astype(np.float32) / 255)[..., None]
    return image * (1 - np.clip(e * strength, 0, 1)) + np.array(colour, np.float32) * np.clip(e * strength, 0, 1)
