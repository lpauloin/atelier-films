"""The colour_plates theme: the group of friends, plates in two languages, strips, photo booth, album, map on paper."""

from atelier import project
import _assets

# three friends on one photo: every reframing of colour_plates checks that no face is cut
_assets.faces("DEMO_0012", [(0.22, 0.42, 0.07, 0.11), (0.47, 0.40, 0.07, 0.11), (0.72, 0.43, 0.07, 0.11)])

from atelier.core.montage import P, Chapter
from atelier.themes.colour_plates import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
STEP = 0.5
G = "DEMO_0012"
# The big whole prints go without the enhancement (RAW: the gentle grading only), which is slow on large photos;
# the other photos go through it.
RAW.update([N[2], N[3], N[4], G])

STAGES = [
    ("Güzelyurt", (38.277, 34.372), "r", 1.6, N[0], (0.20, -0.16)),
    ("Derinkuyu", (38.374, 34.735), "r", 1.8, None, (0, 0)),
    ("Uçhisar", (38.630, 34.806), "l", 2.2, N[1], (-0.22, 0.14)),
    ("Avanos", (38.715, 34.847), "r", 2.2, None, (0, 0)),
]


def film():
    one = [
        P(Title("Kapadokya", "la Cappadoce", N[0], day="premier jour", step=STEP), 6),
        P(View(N[1], tr="Vadi", fr="la vallée"), 4, "kilim", 0.8),
        P(View(N[2], fr="à droite", right=True), 4, "spin", 0.8),
        P(Strips(G, (0.36, 0.62), step=STEP, tr="Arkadaşlar", fr="les copains"), 6, "slap", 0.4),
        P(Divided([N[4], N[5], N[6]], step=STEP, tr="Üç", fr="trois"), 8, "crossfade", 0.6),
        P(Refrain(G, tr="Hep beraber", fr="tous ensemble", step=STEP), 6, "kilim", 0.8),
        P(Walk([N[0], N[1], N[2], N[4]], step=STEP, fr="en marche"), 6, "crossfade", 0.6),
        P(PhotoBooth([N[5], N[6], N[7], N[9]], step=STEP, tr="Foto", fr="le photomaton"), 6, "crossfade", 0.6),
    ]
    two = [
        P(Turn(N[10], step=STEP, tr="Çömlek", fr="le tour du potier"), 6),
        P(Dance(N[9], step=STEP, notches=(1.0, 1.1), fr="la danse"), 4, "slap", 0.4),
        P(Grid(N[:6], N[6], step=STEP, tr="Hepsi", fr="tous"), 8, "crossfade", 0.6),
        P(Album([N[0], N[2], N[4]], tr="Güle güle", fr="au revoir", step=STEP, subtitle="2009"), 8, "crossfade", 0.6),
        P(
            MapOfFriends(
                STAGES,
                mounts=[("Hasan Dağı", (38.13, 34.17), 0.9, 0.12), (None, (38.53, 35.45), 1.0, 0.14)],
                rivers=[("Kızılırmak", [(38.84, 34.20), (38.76, 34.50), (38.72, 34.86), (38.80, 35.30)])],
                labels=[("KAPADOKYA", (38.50, 34.50), 0.08, (150, 170, 190))],
                views=[(0, (38.35, 34.55), 1.6), (2, (38.55, 34.78), 2.2), (3, (38.66, 34.83), 2.6)],
                decor=[("chimneys", (38.60, 34.95), 1.0, 2), ("balloon", (38.70, 34.70), 1.0, 0)],
                cities=[("Nevşehir", (38.62, 34.71), "l")],
                tr="Yol",
                fr="la route",
                step=STEP,
                intro=2,
                end=2,
            ),
            12,
            "crossfade",
            0.6,
        ),
        P(Loop([(N[0], 2), (N[1], 2), (N[0], 1), (N[1], 1), (N[2], 1)], step=STEP), 4, "spin", 0.8),
        P(Portrait(N[3], tr="Rehber", fr="le guide", side="l", height=0.8), 4, "crossfade", 0.6),
    ]
    return [Chapter("colour_plates", "DEMO", 0, one, end=0.5), Chapter("colour_plates 2", "DEMO", 0, two, end=1.0)]
