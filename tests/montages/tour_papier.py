"""Les styles banquise (papier blanc) puis grimoire (parchemin) : pages de titre, fiches, planches."""

import projet, sys
from montage import P, Chapitre

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
STYLE = "banquise"


def film():
    import importlib

    s = importlib.import_module(STYLE)
    plans = [
        P(s.Titre("DÉMONSTRATION", "un essai", N[0]), 6),
        P(s.Plein(N[1], bandeau=("LE LAC", "au matin")), 4, "fondu", 0.6),
        P(s.Fiche(N[2], "LE BALLON", "espèce rare", "vu le 3 mai"), 6, "fondu", 0.6),
        P(s.Pose(N[5], "LE BALLON", "de face"), 6, "fondu", 0.6),
        P((s.Eclats if STYLE == "banquise" else s.Planches)(N[6:9]), 6, "fondu", 0.6),
    ]
    return [Chapitre(STYLE, "DEMO", 0, plans, fin=1.0)]
