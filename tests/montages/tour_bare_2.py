"""The bare theme, second part: replayed 3D frames (Sequence), the elevation profile, the other camera drifts."""

import math

from atelier import project
import _assets

_assets.frame_sequence("visuals/sequences/demo_flight", 70)
# The profile reads the walk of a region from data/<region>/trace.json: a drawn trek, kept in the film folder, with its settings.
_STEPS = [(k * 300.0, 4000 * math.sin(k / 30), 1000 + 3100 * (k / 200) ** 1.5 + 150 * math.sin(k / 7)) for k in range(201)]
_assets.data(
    "work/data/trek/trace.json",
    dict(
        days=[dict(trace=_STEPS[:101]), dict(trace=_STEPS[101:])], places={"Le village": _STEPS[40], "Le col": _STEPS[120], "Le camp": _STEPS[195]}, summits={}
    ),
)
_assets.data(
    "work/data/trek/elevation_profile.json",
    dict(
        floor=800,
        span=7300,
        levels=[2000, 4000, 6000, 8000],
        summit=dict(label="ANNAPURNA  8 091 m", altitude=8091),
        labels={"ANNAPURNA BASE CAMP": "CAMP DE BASE"},
    ),
)
project.DATA = project.D + "/work/data"

from atelier.core.montage import P, Chapter
from atelier.themes.bare import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def _time_label(o, t):
    return lay(o, f"{t:.1f} s", 0.5, 0.2, 0.08, (255, 255, 255), 1.0, "c")


def film():
    shots = [
        P(Sequence("demo_flight"), 4),
        P(Sequence("demo_flight", start=0.5, text=_time_label), 4, "crossfade", 0.6),
        P(Profile(View(N[4]), 5.0, [("Le village", 0.10), ("Le col", 0.16), ("Le camp", 0.10)], region="trek"), 10, "cloud", 0.8),
        P(View(N[5], "left"), 4, "crossfade", 0.6, over=place("LE COL", "5 416 m", side="r")),
        P(View(N[6], "right", strength=1.5), 4, "prayer_wheel", 0.8),
        P(View(N[8], "rise"), 4, "crossfade", 0.6),
        P(Wide(N[9], direction=-1, x0=0.2, x1=0.9), 4, "crossfade", 0.6),
        P(SideBySide(N[8], N[3], start=0.5), 4, "crossfade", 0.6),
    ]
    return [Chapter("bare 2", "DEMO", 0, shots, end=1.0)]
