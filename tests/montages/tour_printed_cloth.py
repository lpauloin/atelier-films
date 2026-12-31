"""The printed_cloth theme and its cloth_motifs building blocks: printed cloth, cut-out stickers, painted lettering, prepared clips."""

from atelier import project
import _assets

_assets.motif("visuals/motifs/motif_lamba1.png")
for _i, _n in enumerate(("demo_balloon", "sheet1_0")):  # cut-out illustrations
    _assets.image(f"visuals/el/{_n}.png", 400, 400, 20 + _i, alpha="subject")
_assets.image("visuals/made/madagascar.png", 1300, 2300, 9, alpha="oval")  # the island of the route map
_assets.film("work/clips/demo_clip.mp4", 3.0, seed=3)  # a prepared clip: Vid cuts it into frames itself

import cv2
from atelier.core.montage import P, Chapter
from atelier.themes.printed_cloth import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def _lake(o, t, remaining):
    return banner(o, "LE LAC", t, remaining)


class Still:
    """a still composition of cloth_motifs: f(W, H) -> image"""

    def __init__(s, f):
        s.f = f

    def image(s, t, d, W, H, under=None):
        return cloth_motifs.finish(s.f(W, H))


def _photo(n):
    return cv2.imread(f"{D}/originals/{n}.jpg")


def _fabric(W, H):
    o = cloth_motifs.background(W, H, motif=1)
    o = cloth_motifs.photo_print(o, _photo(N[6]), 0.35, 0.5, 0.45, -3.0)
    b = W // 2
    o[H - H // 8 :, :b] = cloth_motifs.frieze(b, H // 8, LATERITE, IND, MANGO, 2)
    return cloth_motifs.painted(o, "TISSU", 0.72, 0.4, 0.14, contour=BLK, angle=4.0)


def _stickers(W, H):
    st = cloth_motifs.sticker(_photo(N[7]), cv2.imread(f"{D}/work/masks/{N[7]}.png", 0))
    return cloth_motifs.collage(W, H, LAGOON, [(st, 0.3, 0.5, 0.7, -2.0), (st, 0.72, 0.52, 0.5, 3.0)], ("COLLÉS", 0.72, 0.12, 0.10))


def film():
    one = [
        P(TitleCard(LATERITE, "BROUSSE", "un essai", [("demo_balloon", 0.78, 0.52, 0.5, -4)]), 6),
        P(TitleCard(IND, "UN TITRE PLUS LONG", k=1, title_colour=PAP), 4, "frieze", 0.8),
        P(Collage(LAGOON, [(N[0], 0.28, 0.5, 0.6, -3), (N[1], 0.7, 0.52, 0.5, 4)], "LES BALLONS", step=0.5), 6, "frieze-", 0.8),
        P(Prints([N[3], N[8]], step=0.5), 4, "lightning", 0.5),
        P(Prints([N[2]], LEAF_GREEN, 2), 4, "lightning2", 0.5),
        P(Star(F(N[11])), 4, "drop", 0.6, over=_lake),
        P(Vid("demo_clip"), 4, "crossfade", 0.6),
        P(Souvenir("demo_clip", 0.5, 0.8, legend="SOUVENIR"), 6, "slide", 0.6),
    ]
    two = [
        P(Route("ITASY", vehicle="demo_balloon"), 6),
        P(Route("TSINGY", MANGO, "demo_balloon", zoom=3.0), 6, "crossfade", 0.6),
        P(wall([(n, *f) for n, f in zip(N[5:8], FORMS["1+2"])], step=0.5), 6, "rise", 0.6),
        P(Mosaic(N[:5] + [None], 3, 2, step=0.25, title="TOUS"), 6, "crossfade", 0.6),
        P(Still(lambda W, H: cloth_motifs.title_card(W, H, MANGO, "LAMBA", "le tissu", [("demo_balloon", 0.8, 0.52, 0.6, 0)], 2, IND)), 2, "crossfade", 0.4),
        P(Still(lambda W, H: cloth_motifs.full(_photo(N[9]), W, H, "SUR LA PISTE")), 2, "crossfade", 0.4),
        P(Still(_stickers), 2, "crossfade", 0.4),
        P(Still(_fabric), 4, "crossfade", 0.4),
    ]
    return [Chapter("printed_cloth", "DEMO", 0, one, end=0.5), Chapter("printed_cloth 2", "DEMO", 0, two, end=1.0)]
