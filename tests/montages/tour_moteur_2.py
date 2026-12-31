"""The engine alone, second part: illustration with depth, video excerpt, panorama, diorama, relief map, light and labels."""

from atelier import project
import _assets

_assets.image("visuels/demo_illus_4k.jpg", 960, 540, 3)
_assets.video("9001", 0, 2)  # stands for originaux/DSCF9001.MOV, already cut into frames
_assets.panorama("visuels/demo_pano.jpg")
_assets.image("work/decor/demo_brut.jpg", 960, 600, 5)  # diorama: the photo, the mask of its subject, then a decor behind it
_assets.masque("work/decor/demo_m.png", 960, 600, 5)
_assets.image("work/decor/demo_nuit_fg.jpg", 960, 600, 5)
_assets.gris("work/decor/demo_nuit_k.png", 960, 600, 5, "bas")
_assets.image("work/decor/demo_nuit_bg.jpg", 1200, 750, 6)
_assets.suite("blender/demo_carte", 40, 480, 270, 8)  # relief map: frames and the screen position of each name on each frame
_assets.donnees(
    "blender/demo_carte/etapes.json", dict(ecran=dict(depart=[[0.25 + 0.002 * i, 0.6] for i in range(40)], col=[[0.7 - 0.003 * i, 0.4] for i in range(40)]))
)

from atelier.core import engine
from atelier.core.montage import P, Chapter
from atelier.core.engine import Photo, Slide, Pano, Split, Burst, Dolly, Black, Visual, Video, Diorama, ReliefMap

A, B, C, D_, V = "DEMO_0006.jpg", "DEMO_0007.jpg", "DEMO_0008.jpg", "DEMO_0010.jpg", "DEMO_0009.jpg"


def _titre(o, t, reste):
    return engine.write_text(o, "DERRIÈRE", 0.5, 0.5, 0.2, "gros", t=t, sortie=reste)


def _lieu(o, t, reste):
    o = engine.pin(o, "LE COL", 0.3, 0.5, min(1.0, t / 0.4), sous="JOUR 2")
    return engine.write_text(o, "le soir", 0.06, 0.9, 0.05, "ital", t=t, sortie=reste, centre=False, ombre=0.5)


class Lumiere:
    """a photo under the real-light helpers of the engine: glow of the highlights, rays from the sun"""

    def __init__(s, n):
        s.v = Photo(n, plat=True)

    def image(s, t, d, W, H, dessous=None):
        o = engine.bloom(s.v.image(t, d, W, H), 0.8)
        return engine.rays(o, force=0.9, t=t)


def film():
    un = [
        P(Visual("demo_illus"), 4),
        P(Visual("demo_illus", horizon=0.5, sens="gauche", force=1.5), 4, "fondu", 0.6),
        P(Visual("demo_illus", sens="arriere"), 4, "zoom", 0.6),
        P(Video("9001", 0, 2), 4, "glisse", 0.6),
        P(Video("9001", 0, 2, vitesse=0.5, lum=0.5, chaud=1.0), 4, "soleil", 0.8, nom="AU RALENTI", cote="d"),
        P(Pano("visuels/demo_pano.jpg"), 4, "fondu", 0.6),
        P(Pano("visuels/demo_pano.jpg", "gauche", 0.2, 0.8), 4, "monte", 0.6),
        P(Photo(A, cadre=(0.2, 0.2, 0.6), sens="gauche", force=1.5, prof=1.5, lum=0.45, chaud=0.5), 4, "fondu", 0.6, texte=_titre),
        P(Photo(B, sens="haut", ancre=(0.5, 0.5)), 4, "fondu", 0.6, dessus=_lieu, halo=(0.7, 0.2, 0.6), grains=0.8),
    ]
    deux = [
        P(Diorama("demo", None), 4),
        P(Diorama("demo", None, "gauche", file=0.3), 4, "fondu", 0.6),
        P(Diorama("demo", "nuit", "arriere", cy=0.5), 4, "fondu", 0.6),
        P(Diorama("demo", "nuit", "haut", file=-0.2), 4, "fondu", 0.6),
        P(ReliefMap("demo_carte", 1, 40, [("depart", "DÉPART", 0.0, 0.5, None), ("col", "LE COL", 0.3, 1.0, "JOUR 2")]), 6, "fondu", 0.6),
        P(Dolly(C, sens="avant", horizon=0.5), 4, "fondu", 0.6),
        P(Slide(V, "haut"), 4, "glisse-", 0.6),
        P(Slide(D_, "avant", cx=0.3, cy=0.6), 4, "fondu", 0.6),
        P(
            Split(
                [
                    (Photo(A, plat=True), 0, 0, 1, 0.5, 0.0, "h"),
                    (Photo(B, plat=True), 0, 0.5, 0.5, 0.5, 0.3, "b"),
                    (Black((40, 60, 200)), 0.5, 0.5, 0.5, 0.5, 0.6, ""),
                ]
            ),
            4,
            "fondu",
            0.6,
        ),
        P(Lumiere(C), 4, "fondu", 0.6),
    ]
    return [Chapter("moteur 2", "DEMO", 0, un, fin=0.5), Chapter("moteur 3", "DEMO", 0, deux, fin=1.0)]
