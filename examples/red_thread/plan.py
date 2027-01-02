"""The film of the map, for a journey told by its route: run it once, before rendering anything.

    python plan.py            from the film folder; writes work/journey.json and the "camera" of work/scenes/the_map.json

An invented trip around Mount Etna, on public landmarks. The roads come from `atelier road_route` when they are there
(work/routes/NAME.json); otherwise a straight stroke stands in, good enough to judge the camera.
"""

import json
import os

from atelier.terrain import journey_map

STAGES = [  # key, name written on the map, note (an altitude), latitude, longitude; in the order of the journey
    ("catania", "CATANIA", "", 37.502, 15.087),
    ("taormina", "TAORMINA", "", 37.852, 15.288),
    ("etna", "ETNA", "3 357 m", 37.751, 14.994),
    ("end", "CATANIA", "", 37.502, 15.087),
]
OVERVIEW = (0.0, 0.0, 110.0, 50.0, 28.0)  # the whole journey: centre x, y in km, height in km, pitch, focal


def road(name, start, end):
    """The road written by `atelier road_route`, else a straight stroke between two (latitude, longitude)."""
    file = f"work/routes/{name}.json"
    if os.path.exists(file):
        with open(file) as f:
            return json.load(f)["pts"]
    return [[start[1], start[0]], [end[1], end[0]]]


def legs():
    place = {k: (la, lo) for k, _, _, la, lo in STAGES}
    return [
        {"to": "taormina", "paths": [road("to_taormina", place["catania"], place["taormina"])], "frames": 150, "arrival": "photo"},
        {"to": "etna", "paths": [road("to_etna", place["taormina"], place["etna"])], "frames": 165, "arrival": "photo", "names": ["etna", "taormina"]},
        {"to": "end", "paths": [road("home", place["etna"], place["end"])], "frames": 210, "arrival": "overview"},
    ]


def make(to_km):
    """Return (plan, camera keys) of the map; `to_km`: `sight.Terrain.to_km` of the terrain of the map."""
    return journey_map.plan(STAGES, legs(), to_km, OVERVIEW)


if __name__ == "__main__":
    from atelier import paths
    from atelier.terrain.sight import Terrain

    scenario = json.load(open("work/scenes/the_map.json"))  # a landscape scene (examples/landscape) on the terrain of the country
    plan, camera = make(Terrain.of_folder(f"{paths.DATA}/{scenario['data']}").to_km)
    journey_map.write_plan(plan, "work/journey.json")
    json.dump(dict(scenario, camera=camera), open("work/scenes/the_map.json", "w"))
    print(f"{len(camera)} frames, {len(plan['legs'])} legs -> work/journey.json, work/scenes/the_map.json")
