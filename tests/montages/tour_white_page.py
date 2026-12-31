"""The white_page theme (white paper) then parchment: title pages, cards, plates."""

import sys
from atelier import project
from atelier.core.montage import P, Chapter

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
STYLE = "white_page"


def film():
    import importlib

    s = importlib.import_module("atelier.themes." + STYLE)
    shots = [
        P(s.Title("DÉMONSTRATION", "un essai", N[0]), 6),
        P(s.FullFrame(N[1], banner_text=("LE LAC", "au matin")), 4, "crossfade", 0.6),
        P(s.Card(N[2], "LE BALLON", "espèce rare", "vu le 3 mai"), 6, "crossfade", 0.6),
        P(s.Pose(N[5], "LE BALLON", "de face"), 6, "crossfade", 0.6),
        P((s.Splinters if STYLE == "white_page" else s.Plates)(N[6:9]), 6, "crossfade", 0.6),
    ]
    return [Chapter({"white_page": "banquise", "parchment": "grimoire"}[STYLE], "DEMO", 0, shots, end=1.0)]
