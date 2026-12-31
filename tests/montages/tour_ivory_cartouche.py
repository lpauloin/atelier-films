"""The ivory_cartouche theme: carved_stone, colour_plates and illuminated merged into one graphic family (ivory cartouches, painted map, rock niches)."""

from atelier import project
import _assets

# three friends on one photo: the reframings of ivory_cartouche are checked against the faces of the index
_assets.faces("DEMO_0012", [(0.22, 0.42, 0.07, 0.11), (0.47, 0.40, 0.07, 0.11), (0.72, 0.43, 0.07, 0.11)])

from atelier.core.montage import P, Chapter
from atelier.themes.ivory_cartouche import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
STEP = 0.5
G = "DEMO_0012"
# The big whole prints go without the enhancement (RAW: the gentle grading only), which is slow on large photos;
# the other photos go through it.
RAW.update([N[2], N[4], N[5], G])


def film():
    valley = [P(View(N[1]), 4, "arc", 0.8), P(View(N[2], pan=(0.3, 0.7)), 4), P(View(N[3], tilt=(0.7, 0.3), step=STEP), 4)]
    one = [
        P(Title("Kapadokya", "la Cappadoce", N[0], date="2009"), 6),
        *place("Vadi", "la vallée", valley, start=0.3, before=0.3),
        P(Punch(N[4], step=STEP), 4, "slap", 0.4),
        P(Map("all", 1, stage=1, title=("Birinci gün", "premier jour", "2 mai", 0.3, 0.3)), 8, "crossfade", 0.6),
        P(Journey(1, title=("Güzelyurt", "le premier jour", "2 mai")), 6, "crossfade", 0.6),
        P(Journey("all", pale=0.6), 6, "crossfade", 0.6),
        P(Passage(N[5], N[6], step=STEP), 6, "crossfade", 0.6),
        P(View(N[6], z=(1.0, 1.04)), 2),
        P(Refrain(G, tr="Hep beraber", fr="tous ensemble", step=STEP), 6, "slap", 0.4),
    ]
    top = P(View(N[9], anchor=(0.5, 0.4)), 4, "crossfade", 0.6)
    place("Yukarı", "en haut, à droite", top, side="r", top=True)
    two = [
        P(
            Wall(
                N[7],
                [(N[k], (0.5, 0.5), z) for k, z in ((0, 1.0), (1, 1.2), (2, 1.0), (4, 1.0))],
                step=STEP,
                tr="Güvercinlik",
                fr="les niches",
                mirror=True,
                rows=2,
            ),
            6,
        ),
        P(Night(N[8]), 4, "crossfade", 0.6),
        P(Circle(N[10], r=0.45, rock_wall=N[7]), 6, "crossfade", 0.6),
        P(Glow(N[10], path=((0.3, 0.5), (0.7, 0.4))), 4, "crossfade", 0.6),
        P(Burst([(N[0], 2, None), (N[1], 2, (0.5, 0.5)), (N[0], 1, None), (N[1], 1, None)], step=STEP), 4, "slap", 0.4),
        P(Parts([N[4], N[5], N[6]], (0.4, 0.35, 0.25), step=STEP), 6, "crossfade", 0.6),
        top,
        P(Portrait(N[3]), 4, "crossfade", 0.6),
        P(End(N[0], black=1.5), 4, "crossfade", 0.6),
        P(Black(), 1),
    ]
    return [Chapter("ivory_cartouche", "DEMO", 0, one, end=0.5), Chapter("ivory_cartouche 2", "DEMO", 0, two, end=1.0)]
