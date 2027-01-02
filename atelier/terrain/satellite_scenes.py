"""Find the clearest Sentinel-2 images of a place, in the season of the trip.

    atelier satellite_scenes TILE… --season 02-20 04-25 [--years 2018 2026] [--cloud 6] [--missing 12] [--best 5]
    atelier satellite_scenes 33SVB --season 06-01 08-31

TILE: the square of 100 km that holds the place, as Sentinel-2 names it (33SVB). A ground image taken in another
season has the wrong colours (green rice fields for a dry-season trip, snow on a summer pass): the search keeps only
the days between the two dates of `--season`, for each year of `--years`, under `--cloud` percent of clouds and
with less than `--missing` percent of the square outside the image.

Prints, for each tile, the best scenes: clouds (%), day, part of the square without image (%), and the address of the
true colour picture, a GeoTIFF at 10 m per pixel (about 300 MB). Nothing is downloaded: fetch the one you choose into
the folder of your region, then give it to `atelier satellite` or `atelier elevation` (see `region.py`).

Source: the public catalogue Earth Search (earth-search.aws.element84.com). Credit to reproduce with the film:
contains modified Copernicus Sentinel data, and the year of the image.

    search(tile, year, season, cloud, get=ask)     the scenes of one year: [(clouds, day, missing, address)]
    best(tile, years, season, …)                   the same over several years, the clearest first
"""

import argparse
import datetime
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://earth-search.aws.element84.com/v1/search"


def ask(query):
    """Return the scenes that answer `query` (a STAC search), as the catalogue describes them."""
    headers = {"Content-Type": "application/json", "User-Agent": "python-urllib"}
    with urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(query).encode(), headers=headers), timeout=60) as r:
        return json.load(r)["features"]


def search(tile, year, season, cloud=6, get=ask):
    """Return the scenes of `tile` between the two days of `season` ("MM-DD") in `year`: [(clouds %, day, missing %, address)].

    A season whose end comes before its start runs over the new year."""
    first, last = season
    end = year + 1 if last < first else year
    query = {
        "collections": ["sentinel-2-l2a"],
        "limit": 30,
        "query": {"grid:code": {"eq": "MGRS-" + tile}, "eo:cloud_cover": {"lt": cloud}},
        "datetime": f"{year}-{first}T00:00:00Z/{end}-{last}T23:59:59Z",
    }
    scenes = []
    for f in get(query):
        p = f["properties"]
        scenes.append((p["eo:cloud_cover"], p["datetime"][:10], round(p.get("s2:nodata_pixel_percentage", 0), 1), f["assets"]["visual"]["href"]))
    return scenes


def best(tile, years, season, cloud=6, missing=12, get=ask):
    """Return (the scenes of `tile` over several years, the clearest first; the years the catalogue did not answer for)."""

    def one(year):
        try:
            return search(tile, year, season, cloud, get), None
        except Exception:
            return [], year

    with ThreadPoolExecutor(6) as pool:
        answers = list(pool.map(one, years))
    return sorted(s for scenes, _ in answers for s in scenes if s[2] < missing), [y for _, y in answers if y is not None]


def main(argv=None, get=ask):
    p = argparse.ArgumentParser(prog="atelier satellite_scenes", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tiles", metavar="TILE", nargs="+", help="the square that holds the place, like 33SVB")
    p.add_argument("--season", nargs=2, required=True, metavar=("FROM", "TO"), help="first and last day, MM-DD")
    p.add_argument("--years", nargs=2, type=int, default=(2018, datetime.date.today().year), metavar=("FIRST", "LAST"))
    p.add_argument("--cloud", type=float, default=6, help="most clouds accepted, in %% (default 6)")
    p.add_argument("--missing", type=float, default=12, help="largest part of the square without image, in %% (default 12)")
    p.add_argument("--best", type=int, default=5, help="scenes shown per tile (default 5)")
    a = p.parse_args(argv)
    for d in a.season:
        if not re.fullmatch(r"(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])", d):
            p.error(f"{d!r} is not a day of the year (MM-DD)")
    empty = False
    for tile in a.tiles:
        if not re.fullmatch(r"\d{2}[C-X][A-Z]{2}", tile):
            p.error(f"{tile!r} is not the name of a square (two digits and three letters, like 33SVB)")
        scenes, silent = best(tile, range(a.years[0], a.years[1] + 1), a.season, a.cloud, a.missing, get)
        print(f"{tile}: {len(scenes)} clear scenes")
        for clouds, day, missing, address in scenes[: a.best]:
            print(f"   {clouds:5.2f} % clouds  {day}  {missing:4.1f} % missing  {address}")
        if silent:
            print("   no answer for", ", ".join(map(str, silent)))
        empty = empty or not scenes
    return 1 if empty else 0


if __name__ == "__main__":
    sys.exit(main())
