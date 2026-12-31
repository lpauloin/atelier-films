"""The brousse style and its lamba building blocks: printed cloth, cut-out stickers, painted lettering, prepared clips."""

from atelier import project
import _assets

_assets.motif("visuels/motifs/motif_lamba1.png")
for _i, _n in enumerate(("demo_ballon", "planche1_0")):  # cut-out illustrations
    _assets.image(f"visuels/el/{_n}.png", 400, 400, 20 + _i, alpha="sujet")
_assets.image("visuels/faits/madagascar.png", 1300, 2300, 9, alpha="ovale")  # the island of the route map
_assets.film("work/clips/demo_clip.mp4", 3.0, graine=3)  # a prepared clip: Vid cuts it into frames itself

import cv2
from atelier.core.montage import P, Chapter
from atelier.themes.printed_cloth import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def _lac(o, t, reste):
    return bandeau(o, "LE LAC", t, reste)


class Fixe:
    """a still composition of lamba: f(W, H) -> image"""

    def __init__(s, f):
        s.f = f

    def image(s, t, d, W, H, dessous=None):
        return cloth_motifs.finir(s.f(W, H))


def _photo(n):
    return cv2.imread(f"{D}/originaux/{n}.jpg")


def _etoffe(W, H):
    o = cloth_motifs.fond(W, H, motif=1)
    o = cloth_motifs.tirage(o, _photo(N[6]), 0.35, 0.5, 0.45, -3.0)
    b = W // 2
    o[H - H // 8 :, :b] = cloth_motifs.frise(b, H // 8, LAT, IND, MAN, 2)
    return cloth_motifs.peint(o, "TISSU", 0.72, 0.4, 0.14, contour=NOI, angle=4.0)


def _autocollants(W, H):
    st = cloth_motifs.autocollant(_photo(N[7]), cv2.imread(f"{D}/work/masques/{N[7]}.png", 0))
    return cloth_motifs.collage(W, H, LAG, [(st, 0.3, 0.5, 0.7, -2.0), (st, 0.72, 0.52, 0.5, 3.0)], ("COLLÉS", 0.72, 0.12, 0.10))


def film():
    un = [
        P(Carton(LAT, "BROUSSE", "un essai", [("demo_ballon", 0.78, 0.52, 0.5, -4)]), 6),
        P(Carton(IND, "UN TITRE PLUS LONG", k=1, ctitre=PAP), 4, "frise", 0.8),
        P(Collage(LAG, [(N[0], 0.28, 0.5, 0.6, -3), (N[1], 0.7, 0.52, 0.5, 4)], "LES BALLONS", pas=0.5), 6, "frise-", 0.8),
        P(Tirages([N[3], N[8]], pas=0.5), 4, "eclair", 0.5),
        P(Tirages([N[2]], FEU, 2), 4, "eclair2", 0.5),
        P(Vedette(F(N[11])), 4, "tombe", 0.6, dessus=_lac),
        P(Vid("demo_clip"), 4, "fondu", 0.6),
        P(Souvenir("demo_clip", 0.5, 0.8, legende="SOUVENIR"), 6, "glisse", 0.6),
    ]
    deux = [
        P(Route("ITASY", vehicule="demo_ballon"), 6),
        P(Route("TSINGY", MAN, "demo_ballon", zoom=3.0), 6, "fondu", 0.6),
        P(mur([(n, *f) for n, f in zip(N[5:8], FORMES["1+2"])], pas=0.5), 6, "monte", 0.6),
        P(Mosaique(N[:5] + [None], 3, 2, pas=0.25, titre="TOUS"), 6, "fondu", 0.6),
        P(Fixe(lambda W, H: cloth_motifs.carton(W, H, MAN, "LAMBA", "le tissu", [("demo_ballon", 0.8, 0.52, 0.6, 0)], 2, IND)), 2, "fondu", 0.4),
        P(Fixe(lambda W, H: cloth_motifs.plein(_photo(N[9]), W, H, "SUR LA PISTE")), 2, "fondu", 0.4),
        P(Fixe(_autocollants), 2, "fondu", 0.4),
        P(Fixe(_etoffe), 4, "fondu", 0.4),
    ]
    return [Chapter("brousse", "DEMO", 0, un, fin=0.5), Chapter("brousse 2", "DEMO", 0, deux, fin=1.0)]
