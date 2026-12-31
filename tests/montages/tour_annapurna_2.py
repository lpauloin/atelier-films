"""The annapurna style, second part: replayed 3D frames (Suite), the elevation profile, the other camera drifts."""

import math

import projet
import _assets

_assets.suite("visuels/suites/demo_vol", 70)
# The profile reads the trek from donnees/annapurna/trace.json: a drawn trek, kept in the film folder, stands in for it.
_PAS = [(k * 300.0, 4000 * math.sin(k / 30), 1000 + 3100 * (k / 200) ** 1.5 + 150 * math.sin(k / 7)) for k in range(201)]
_assets.donnees(
    "work/donnees/annapurna/trace.json",
    dict(jours=[dict(trace=_PAS[:101]), dict(trace=_PAS[101:])], lieux={"Le village": _PAS[40], "Le col": _PAS[120], "Le camp": _PAS[195]}, sommets={}),
)
projet.DONNEES = projet.DATA = projet.D + "/work/donnees"  # both the French and the English name

from montage import P, Chapitre
from annapurna import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def _heure(o, t):
    return poser(o, f"{t:.1f} s", 0.5, 0.2, 0.08, (255, 255, 255), 1.0, "c")


def film():
    plans = [
        P(Suite("demo_vol"), 4),
        P(Suite("demo_vol", debut=0.5, texte=_heure), 4, "fondu", 0.6),
        P(Profil(Vue(N[4]), 5.0, [("Le village", 0.10), ("Le col", 0.16), ("Le camp", 0.10)]), 10, "nuage", 0.8),
        P(Vue(N[5], "gauche"), 4, "fondu", 0.6, dessus=lieu("LE COL", "5 416 m", cote="d")),
        P(Vue(N[6], "droite", force=1.5), 4, "moulin", 0.8),
        P(Vue(N[8], "monte"), 4, "fondu", 0.6),
        P(Large(N[9], sens=-1, x0=0.2, x1=0.9), 4, "fondu", 0.6),
        P(Cote(N[8], N[3], debut=0.5), 4, "fondu", 0.6),
    ]
    return [Chapitre("annapurna 2", "DEMO", 0, plans, fin=1.0)]
