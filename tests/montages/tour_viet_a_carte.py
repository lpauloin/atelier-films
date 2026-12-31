"""The viet_a style, its embroidered map: the land is filled with stitches inside the real coastline (donnees/cotes, as
tour_cartes), the red thread is sewn from stop to stop. The silk and the sheet of motifs are drawn stand-ins."""

from atelier import project
import _assets

_assets.image("visuels/soie.png", 1344, 756, 12)  # the silk of the map
_assets.planche("visuels/motifs.png")  # nine motifs on white, three per row

from atelier.core.montage import P, Chapter
from atelier.themes.lacquer_silk import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]

E = [
    dict(vi="Hồ Chí Minh", court="Hồ Chí Minh", pos=(10.776, 106.700), loupe=True, deux=True, nom=(124, 38), noml=(-22, -24), motifs=[(1, 1035, 462, 104)]),
    dict(vi="Cái Bè", pos=(10.336, 106.033), loupe=True, noml=(60, -16)),
    dict(vi="Cần Thơ", pos=(10.034, 105.787), loupe=True, noml=(80, 2), motifs=[(0, 392, 534, 84)]),
    dict(vi="Đà Lạt", pos=(11.940, 108.440), nom=(76, 16), motifs=[(3, 1112, 330, 104)]),
    dict(vi="Côn Đảo", pos=(8.690, 106.605), nom=(84, 4), motifs=[(7, 1010, 566, 92)]),
]
SUD = Carte(
    E,
    [0, 1, 2, 0, 3, 0, 4],
    vols={(0, 4)},
    loupe=(10.36, 106.20, 218.0, 318, 432, 174),
    fleuves=[[(10.95, 105.08), (10.38, 105.44), (9.80, 106.05), (9.55, 106.30)]],
    relief=[([(12.9, 108.4), (12.0, 108.5), (11.6, 108.0)], 0.95, 0.42)],
)


def film():
    plans = [
        P(Vue(N[0]), 4),
        P(CarteSoie(SUD, 0, 3, coudre=True, titres=[("Miền Tây", "le delta")] * 3), 10, "coudre", 0.7),
        P(CarteSoie(SUD, 3, 6, titres=[("Tây Nguyên", "les plateaux")] * 3), 6, "fondu", 0.6),
        P(Vue(N[1]), 4, "fondu", 0.6),
    ]
    return [Chapter("viet_a carte", "DEMO", 0, plans, fin=1.0)]
