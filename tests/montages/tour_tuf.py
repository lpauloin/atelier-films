"""The tuf style: the film carved in the rock, with the views it borrows from tropique under its own grading.

It enhances the photos 7, 8 and 9 only; its other photos are declared BRUT (see tour_roc: roc, tuf and mini share
the folder of their enhanced photos).
"""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.rock_windows import *

N = [f"DEMO_{i:04d}" for i in range(7, 13)]
BRUT.update(N[3:])


def film():
    un = [
        P(Grave("TAŞ", N[0], fr="la pierre"), 8),
        P(Vue(N[1], tr="Vadi", fr="la vallée"), 4, "ebru", 1.0),
        P(Vue(N[2], fr="le soir", pan=(0.3, 0.7)), 4, "fondu", 0.6),
        P(Fenetre(N[3], N[4]), 6, "fondu", 0.6),
        P(Niches(N[5], [N[0], N[1], N[3]], pas=0.5, tr="Güvercinlik", fr="les niches"), 6, "ebru", 1.0),
        P(Niches(N[5], [N[2], N[4]], pas=0.5, zooms={N[2]: 1.3}, ancres={N[4]: (0.5, 0.5)}), 4, "fondu", 0.6),
        P(Karagoz([N[0], N[3], N[5]], tr="Karagöz", fr="les ombres"), 8, "fondu", 0.6),
        P(Karagoz([N[1], N[4]], pas=0.25, haut=0.5, gardes={N[4]: (0.0, 0.6)}), 4, "fondu", 0.6),
    ]
    deux = [  # two of the views borrowed from tropique, here under the grading of tuf (the others are in tour_tropique)
        P(Tirages([N[2]], lieu="Debout"), 4),
        P(Coup(N[4]), 4, "fondu", 0.6),
    ]
    return [Chapter("tuf", "DEMO", 0, un, fin=0.5), Chapter("tuf 2", "DEMO", 0, deux, fin=1.0)]
