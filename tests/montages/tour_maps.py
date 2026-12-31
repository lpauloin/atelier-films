"""The route maps: light map on paper, then dotted itinerary."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.maps.light_map import LightMap
from atelier.maps.itinerary import RouteMap

STAGES = [
    ("Lyon", (45.76, 4.84), None, False),
    ("Marseille", (43.30, 5.37), None, False),
    ("Nice", (43.70, 7.27), None, False),
    ("Ajaccio", (41.93, 8.74), None, True),
]
DAYS = [("MARSEILLE", "le port", "3 mai", 0, 1), ("NICE", "la baie", "4 mai", 1, 2), ("AJACCIO", "l'île", "5 mai", 2, 3)]


def film():
    shots = [
        P(LightMap(STAGES, "Vers le sud", paper=True), 16),
        P(RouteMap(STAGES, DAYS, 0), 10, "crossfade", 0.8),
        P(RouteMap(STAGES, DAYS, "all"), 14, "crossfade", 0.8),
    ]
    return [Chapter("cartes", "DEMO", 0, shots, end=1.0)]
