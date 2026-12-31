"""Les cartes de trajet : carte claire sur papier, puis itinéraire en pointillés."""

import projet
from montage import P, Chapitre
from carte_claire import CarteClaire
from itineraire import Itineraire

ETAPES = [
    ("Lyon", (45.76, 4.84), None, False),
    ("Marseille", (43.30, 5.37), None, False),
    ("Nice", (43.70, 7.27), None, False),
    ("Ajaccio", (41.93, 8.74), None, True),
]
JOURS = [("MARSEILLE", "le port", "3 mai", 0, 1), ("NICE", "la baie", "4 mai", 1, 2), ("AJACCIO", "l'île", "5 mai", 2, 3)]


def film():
    plans = [
        P(CarteClaire(ETAPES, "Vers le sud", papier=True), 16),
        P(Itineraire(ETAPES, JOURS, 0), 10, "fondu", 0.8),
        P(Itineraire(ETAPES, JOURS, "tout"), 14, "fondu", 0.8),
    ]
    return [Chapitre("cartes", "DEMO", 0, plans, fin=1.0)]
