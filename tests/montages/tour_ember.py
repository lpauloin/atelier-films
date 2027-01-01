"""The ember theme: photos chained by the camera, with fire, smoke and water between them."""

from atelier.core.montage import P, Chapter
from atelier.themes.ember import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
LENSES = [[(0.30, 0.40), (0.40, 0.40), (0.41, 0.50), (0.31, 0.51)], [(0.55, 0.40), (0.65, 0.41), (0.65, 0.50), (0.56, 0.50)]]


def film():
    series = [(N[3], 0.5, 0.5, 0.30), (N[4], 0.45, 0.55, 0.25), (N[5], 0.5, 0.4, 0.40)]
    shots = [
        P(View(N[0]), 4),
        P(View(N[1]), 4, push(0.4, 0.5, 0.6, 0.45), 0.7),
        P(View(N[2]), 4, whip(180.0), 0.5),
        P(AnchoredSeries(series, passing=0.8, zoom=1.04, rise=True), 8, light(0.5, 0.4), 0.9),
        P(AnchoredSeries(series, passing=0.4, mode="crossfade", approach=True, target=(0.45, 0.5)), 6, push(0.5, 0.5, 0.5, 0.5, -1), 0.7),
        P(CoolingSlabs(N[6], N[7], N[8]), 6, "ember_fade", 1.0),
        P(FaceTravel(N[9]), 6, "burn", 1.0),
        P(View(N[10]), 4, water, 1.5),
        P(View(N[10], "back", strength=0.6), 4, same_photo, 1.0),
        P(View(N[11]), 4, "smoke", 1.2),
        P(View(N[0]), 4, landmarks([(0.3, 0.5), (0.7, 0.6)], [(0.25, 0.45), (0.75, 0.62)]), 1.5),
        P(View(N[1]), 4, lens(N[0], LENSES), 1.5),
        P(View(N[2]), 4, lava(light(0.6, 0.55)), 0.8),
        P(View(N[3]), 4, "ash", 1.0),
    ]
    return [Chapter("ember", "DEMO", 0, shots, end=1.0)]
