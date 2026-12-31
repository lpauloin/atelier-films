"""The viet_c style: the pop-up book. Its two-dimensional views and paper transitions; the 3D scenes are replaced by drawn frames."""

from atelier import project
import _assets

_assets.suite("visuels/demo_livre", 70, graine=7, nom="{:04d}.jpg", debut=0)  # a scene rendered by Blender, numbered from 0000
_assets.image("visuels/herbier.png", 1344, 756, 15)  # the page of rice paper
_assets.image("visuels/demo_rond.png", 512, 512, 16)  # the round image blended in the middle of the kaleidoscope

from atelier.core.montage import P, Chapter
from atelier.themes.popup_paper import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    arrivee = Tirage(N[1], (1.003, 1.05))
    plans = [
        P(Suite("demo_livre"), 4),
        P(Suite("demo_livre", arrivee), 6, "fondu", 0.6),
        P(arrivee, 4),
        P(Tirage(N[2], z=(1.055, 1.003), d=(0.03, 0), lieu=("Chợ nổi", "le marché flottant, 17 mai"), coin="hg"), 4, "plie", 0.7),
        P(Tirage(N[4], c=(0.45, 0.5), lieu=("Đà Lạt", "la ville, 20 mai"), coin="bd"), 4, "trou", 0.8),
        P(Herbier([N[3]]), 4, "languette", 0.8),
        P(Herbier([N[8], N[3], N[5]], onde=0.012, sens=-1), 8, "fondu", 0.6),
        P(Ondule(N[6], 0.02, proteger=[(0.4, 0.3, 0.2, 0.3)], lieu=("Biệt thự", "la maison folle"), coin="hd"), 4, "fondu", 0.6),
        P(Kaleido(N[7], N[9], "V_demo_rond"), 10, "fondu", 0.6),
        P(Kaleido(N[9], N[10], petit=0.5), 6),
    ]
    return [Chapter("viet_c", "DEMO", 0, plans, fin=1.0)]
