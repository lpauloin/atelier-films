"""The true road between places: what the line of a map or a 3D journey follows, instead of a straight stroke.

    atelier road_route NAME LAT LON LAT LON [LAT LON…]
    atelier road_route to_the_pass 45.76 4.84 45.57 5.92 45.42 6.02

Asks the OSRM demo server (router.project-osrm.org) for the way by car through the places, in order, and writes
work/routes/NAME.json in the film folder:

    {"pts": [[longitude, latitude], …], "km": length, "offsets": [metres between each place asked and the road]}

`pts` is a line for the "paths" of a leg of `terrain/journey_map.plan`. A large offset means that the place is not
on a road (an island, a summit): cut the leg there, and draw the rest yourself (a ferry line, a trail). Add a place
in the middle when the server prefers another road than the one you took. A file already there is kept: delete it to
ask again.

The places are sent to a public server: give towns and crossroads, not a private address. Its use is for light,
occasional requests. Credit to reproduce with the film: routes by OSRM, © OpenStreetMap contributors (ODbL).

    route(places, get=fetch)        [(latitude, longitude), …] -> that dictionary, or None when no road joins them
"""

import argparse
import json
import os
import sys
import time
import urllib.request

URL = "https://router.project-osrm.org/route/v1/driving/%s?overview=full&geometries=geojson"
FAR = 300  # metres between a place and the road from which the tool warns


def fetch(url, tries=4):
    """Return the JSON answer of `url`, tried several times; None when the server does not answer."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=40) as r:
                return json.load(r)
        except Exception:
            if k + 1 < tries:
                time.sleep(3 + 3 * k)
    return None


def route(places, get=fetch):
    """Return {"pts", "km", "offsets"} of the road through `places` [(latitude, longitude), …], or None."""
    answer = get(URL % ";".join(f"{lon:.4f},{lat:.4f}" for lat, lon in places))
    if not answer or not answer.get("routes"):
        return None
    r = answer["routes"][0]
    return {"pts": r["geometry"]["coordinates"], "km": r["distance"] / 1000, "offsets": [round(w["distance"]) for w in answer["waypoints"]]}


def main(argv=None, get=fetch):
    from atelier import project

    p = argparse.ArgumentParser(prog="atelier road_route", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", metavar="NAME", help="name of the file written: work/routes/NAME.json")
    p.add_argument("places", metavar="LAT LON", type=float, nargs="+", help="the places, in order, in degrees")
    a = p.parse_args(argv)
    places = list(zip(a.places[::2], a.places[1::2]))
    if len(a.places) % 2 or len(places) < 2:
        p.error("give at least two places, each as a latitude and a longitude")
    if any(not (-90 <= lat <= 90 and -180 <= lon <= 180) for lat, lon in places):
        p.error("a latitude goes from -90 to 90, a longitude from -180 to 180 (latitude first)")
    file = f"{project.D}/work/routes/{a.name}.json"
    if os.path.exists(file):
        print(f"work/routes/{a.name}.json is already there: delete it to ask again")
        return 0
    r = route(places, get)
    if r is None:
        raise SystemExit(f"{a.name}: no road found, or the server does not answer")
    os.makedirs(os.path.dirname(file), exist_ok=True)
    with open(file, "w") as f:
        json.dump(r, f)
    print(f"{a.name}: {r['km']:.1f} km, {len(r['pts'])} points -> work/routes/{a.name}.json")
    for (lat, lon), d in zip(places, r["offsets"]):
        if d > FAR:
            print(f"   {lat}, {lon} is {d} m away from the road")
    return 0


if __name__ == "__main__":
    sys.exit(main())
