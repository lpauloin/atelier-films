"""Download satellite images around a place, level by level, for the views from above (space dive, satellite flight).

    atelier satellite_tiles NAME LAT LON [--levels 5 14] [--window 12] [--globe] [--offline]

  NAME       folder of data/ that receives the images (made if needed)
  LAT LON    the place, in degrees
  --levels   first and last tile levels (5 = a continent in 12 tiles, 14 = 10 m per pixel)  [5 14]
  --window   tiles per side of each window  [12]
  --globe    also the whole Earth (NASA Blue Marble, level 4): needed once, in the folder a dive starts from
  --offline  never ask the network: only the tiles already in the cache

Each level is a square window of tiles centred on the place, on the Web Mercator grid: 256 px tiles, so 3072 px
windows by default. Tiles come from the WMTS of EOX (tiles.maps.eox.at) and are kept in data/NAME/tiles/: running the
command again only fetches what is missing. A tile that cannot be fetched is left black and counted.

Writes in data/NAME/:
  n05.jpg … n14.jpg    the windows
  sea05.jpg … sea11.jpg  the far ones with the open sea smoothed (the dark band Sentinel leaves along coasts removed)
  globe.jpg            the whole Earth (--globe)
  bounds.json          {"centre": [lat, lon], "levels": {level: [x0, y0, x1, y1]}}: the place of each window on the
                       square map, 0-1 from the west and from the north
  README.md            the credits to reproduce

Sources and credits: "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus
Sentinel data 2016)", CC BY 4.0; Blue Marble: NASA Earth Observatory. Read the terms of tiles.maps.eox.at before a
large download, and keep the credits with the film.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from atelier import paths
from atelier.terrain import orbit_view

URL = "https://tiles.maps.eox.at/wmts/1.0.0/%s/default/g/%d/%d/%d.jpg"  # layer, level, row, column
GROUND = "s2cloudless_3857"
WHOLE_EARTH = "bluemarble_3857"
CREDITS = """# Credits of the images in this folder

- n*.jpg, sea*.jpg: Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016), CC BY 4.0.
- globe.jpg: Blue Marble, NASA Earth Observatory.

Fetched from the WMTS of EOX (tiles.maps.eox.at) by `atelier satellite_tiles`.
"""


def fetch(url):
    """Return the bytes at `url`, or None after four tries."""
    for k in range(4):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=40).read()
            if len(r) > 60:
                return r
        except Exception:
            time.sleep(2 + 3 * k)
    return None


def tile(cache, layer, z, y, x, get=fetch):
    """Return the tile (256 x 256, BGR) kept in the folder `cache`, fetched with `get(url)` when it is not there yet; None when it cannot be had."""
    f = f"{cache}/{layer}_{z}_{y}_{x}.jpg"
    if not (os.path.exists(f) and os.path.getsize(f) > 60) and get:
        r = get(URL % (layer, z, y, x))
        if r:
            open(f, "wb").write(r)
    a = cv2.imread(f) if os.path.exists(f) else None
    return a if a is not None and a.shape[:2] == (256, 256) else None


def mosaic(cache, layer, z, x0, y0, nx, ny, get=fetch):
    """Return (the picture of nx x ny tiles of level z from column x0 and row y0, the number of missing tiles)."""
    jobs = [(y, x) for y in range(y0, y0 + ny) for x in range(x0, x0 + nx)]
    M = np.zeros((ny * 256, nx * 256, 3), np.uint8)
    missing = 0
    with ThreadPoolExecutor(4) as ex:
        for (y, x), a in zip(jobs, ex.map(lambda j: tile(cache, layer, z, *j, get=get), jobs)):
            if a is None:
                missing += 1
            else:
                M[(y - y0) * 256 : (y - y0 + 1) * 256, (x - x0) * 256 : (x - x0 + 1) * 256] = a
    return M, missing


def download(folder, lat, lon, levels=(5, 14), size=12, globe=False, get=fetch, say=print):
    """Fill `folder` with the windows around (lat, lon): see the top of the file; return the number of missing tiles."""
    cache = folder + "/tiles"
    os.makedirs(cache, exist_ok=True)
    total = 0
    if globe:
        M, m = mosaic(cache, WHOLE_EARTH, 4, 0, 0, 16, 16, get)
        cv2.imwrite(folder + "/globe.jpg", M, [cv2.IMWRITE_JPEG_QUALITY, 93])
        say("globe", M.shape, "missing", m)
        total += m
    bounds = {}
    for z in range(levels[0], levels[1] + 1):
        b = orbit_view.window(z, lat, lon, size)
        n = 2**z
        x0, y0, side = round(b[0] * n), round(b[1] * n), round((b[2] - b[0]) * n)
        M, m = mosaic(cache, GROUND, z, x0, y0, side, side, get)
        cv2.imwrite(folder + "/n%02d.jpg" % z, M, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if z <= 11:
            cv2.imwrite(folder + "/sea%02d.jpg" % z, orbit_view.smooth_ocean(cv2.imread(folder + "/n%02d.jpg" % z), z, lat), [cv2.IMWRITE_JPEG_QUALITY, 94])
        bounds[z] = b
        say(z, M.shape, "missing", m)
        total += m
    json.dump({"centre": [lat, lon], "levels": bounds}, open(folder + "/bounds.json", "w"))
    open(folder + "/README.md", "w").write(CREDITS)
    return total


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier satellite_tiles", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", metavar="NAME", help="folder of data/ to fill")
    p.add_argument("lat", metavar="LAT", type=float)
    p.add_argument("lon", metavar="LON", type=float)
    p.add_argument("--levels", type=int, nargs=2, default=(5, 14), metavar=("FIRST", "LAST"))
    p.add_argument("--window", type=int, default=12, metavar="TILES")
    p.add_argument("--globe", action="store_true", help="also the whole Earth")
    p.add_argument("--offline", action="store_true", help="only the tiles already in the cache")
    a = p.parse_args(argv)
    if not (0 <= a.levels[0] <= a.levels[1] <= 16) or not (-85 <= a.lat <= 85):
        p.error("levels go from 0 to 16, first before last; latitude from -85 to 85")
    missing = download(f"{paths.DATA}/{a.name}", a.lat, a.lon, a.levels, a.window, a.globe, None if a.offline else fetch)
    print("->", f"{paths.DATA}/{a.name}", f"({missing} tiles missing: run again later)" if missing else "")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
