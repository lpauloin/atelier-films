"""The tropique style, second part: the views that need more than photos (panorama, faces, computed frames, video)."""

from atelier import project
import _assets

_assets.panorama("visuels/demo_pano.jpg")
_assets.suite("visuels/demo_seq", 70)
_assets.video("DEMO_0002", 0, 2)
_assets.visages("DEMO_0012", [(0.20, 0.42, 0.08, 0.12), (0.48, 0.38, 0.08, 0.12), (0.74, 0.44, 0.08, 0.12)])

from atelier.core.montage import P, Chapter
from atelier.themes.bright import *


def film():
    plans = [
        P(Pano("demo_pano.jpg", lieu="La crête"), 6),
        P(Poursuite("DEMO_0012", dit=["Les trois amis"]), 8, "fondu", 0.6),
        P(Poursuite("DEMO_0012", sauf=(1,), lieu="Sans celui du milieu", haut=True), 6, "luma", 0.6),
        P(Sequence("demo_seq", lieu="La scène"), 4, "flash", 0.4),
        P(Film("DEMO_0002", 0, 2, dit=["Un extrait", "sur deux lignes"]), 4, "fondu", 0.6),
        P(Pano("demo_pano.jpg", x=(1.0, 0.3)), 4, "iris", 0.6),
    ]
    return [Chapter("tropique 2", "DEMO", 0, plans, fin=1.0)]
