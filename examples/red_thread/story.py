"""The montage of a journey told by its route: the map, the photos of a stage with their corner marker, the map again.

An invented trip: see `plan.py` for the map. The photos P1…, the pieces THEME and ROAD do not exist.
"""

import json

from atelier import paths, project
from atelier.audio import score
from atelier.core import engine
from atelier.core.montage import Chapter, P, R
from atelier.maps import thread_marker
from atelier.terrain import journey_map
from atelier.terrain.sight import Terrain
from atelier.themes.bright import FullFrame
from atelier.views.map_leg import MapLeg, beats_of
from atelier.wipes import map_prints

PLACES = {"catania": "CATANIA", "taormina": "TAORMINA", "etna": "ETNA"}
MUSIC = [  # the shot where the piece starts, the piece, its entry bar, gain (dB), cross-fade (s), fade-out (s)
    ("the_map", "THEME", 0, 0.0, 0.0, 1.2),
    ("P1010031", "ROAD", 8, -2.0, 3.0, 2.5),
]


def film():
    plan = journey_map.read_plan(project.D + "/work/journey.json")
    scene = json.load(open(project.D + "/work/scenes/the_map.json"))
    thread = journey_map.ThreadMap(plan, scene["camera"], Terrain.of_folder(f"{paths.DATA}/{scene['data']}"), project.D + "/work/3d/the_map")
    beats = R["THEME"]["beats"]
    step = (beats[-1] - beats[0]) / (len(beats) - 1)
    leg = lambda to: MapLeg("the_map", plan, to, thread.where)
    shots = [
        P(leg("taormina"), beats_of(plan, "taormina", step)),
        *thread_marker.tag("taormina", P(FullFrame("P1010012"), 6, map_prints.rise, 1.0), P(FullFrame("P1010015"), 6, "crossfade", 0.6), day="JUNE 3"),
        P(leg("etna"), beats_of(plan, "etna", step), map_prints.settle, 1.15),
        *thread_marker.tag("etna", P(FullFrame("P1010031"), 6, map_prints.rise, 1.0), P(FullFrame("P1010040"), 8, "crossfade", 0.6), day="JUNE 4"),
        P(leg("end"), beats_of(plan, "end", step), map_prints.settle, 1.15),
    ]
    engine.OVERLAY = thread_marker.overlay(thread_marker.Thread.of_plan(plan), PLACES)
    return score.lay([Chapter("the journey", "THEME", 0, shots)], MUSIC)
