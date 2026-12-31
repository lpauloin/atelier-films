"""The temps_c style: the suspended instant. Real photos, writing with light, strips, lanterns, water mirror.
The set image, the 3D sequence, the video and the burst of one scene are drawn stand-ins."""

from atelier import project
import _assets

_assets.image("visuels/demo_decor.png", 1344, 756, 18)  # a set image
_assets.suite("visuels/demo_bulle", 70, graine=11, nom="{:04d}.jpg", debut=0)  # a computed sequence, numbered from 0000
_assets.film("visuels/demo_clip.mov", 3.0, graine=9)
POSES = _assets.poses("visuels/demo_pose{}.png", 3)  # a burst: three poses of one scene

from atelier.core.montage import P, Chapter
from atelier.themes.light_writing import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


class ExtraitVisuel(Extrait):
    """an Extrait whose video sits in visuels/.

    Extrait picks its file among originaux/; the demo film must keep its twelve photos there and nothing else
    (other tests count them): the search is skipped, the rest of the view is the real one.
    """

    def __init__(s, f, debut, duree, cadre=None, reel=False, fige=0.0, lum=1.0, lieu=None, coin="bg", larg=1920):
        s.f = "../visuels/" + f
        s.d0, s.du, s.c, s.reel, s.fi, s.hlg, s.lum, s.lieu, s.coin, s.larg = debut, duree, cadre, reel, fige, False, lum, lieu, coin, larg
        s.n = None


def film():
    jour = Plein(N[1], lieu=("Hà Nội", "10 mai"))
    un = [
        P(Titre(N[0], "Thời gian", sous="le temps suspendu", ecrire=2.0), 8),
        P(jour, 4, "lueur", 0.8),
        P(Plein(N[2], z=(1.05, 1.003), c=(0.45, 0.5), d=(0.03, 0), lieu=("Sông", "le fleuve"), coin="hd", bleu=True), 4, "noir", 0.8),
        P(Vivante(POSES, tenue=0.8, lieu=("Sống", "la rafale"), L=960), 6, "fondu", 0.6),
        P(Decor("demo_decor.png", lieu=("Cảnh", "le décor")), 4, "fondu", 0.6),
        P(TitreSuite("demo_bulle", "Bong bóng", t0=0.3, ecrire=1.2, fin=2.2), 6, "fondu", 0.6),
        P(Crepuscule(Plein(N[4]), Plein(N[4], bleu=True)), 6, "fondu", 0.6),
        P(Suite("demo_bulle", debut=Plein(N[5]), fin=Plein(N[6]), lieu=("Bay", "le vol")), 6, "fondu", 0.6),
        P(File([N[7], (N[3], (0.5, 0.4)), N[9]], pas=0.9, vol=0.4), 6, "fondu", 0.6),
        P(Volets([N[3], N[8], (N[10], (0.5, 0.5)), N[11]], pas=0.25), 4, "fondu", 0.6),
    ]
    clip = ExtraitVisuel("demo_clip.mov", 0.5, 2.0, lieu=("Phim", "le film"))
    deux = [
        P(Bulles([(N[0], (0.5, 0.5), 1.0), (N[1], (0.5, 0.5), 1.2), (N[2], (0.5, 0.5), 1.0)]), 6),
        P(Bulles([(N[4], (0.5, 0.5), 1.0), (N[5], (0.4, 0.5), 1.0)], graine=5), 4, "fondu", 0.6),
        P(clip, 4, "fondu", 0.6),
        P(ExtraitVisuel("demo_clip.mov", 0.5, 2.0, cadre=(0.2, 0.2, 0.6), fige=0.5, lum=1.2), 4, "fondu", 0.6),
        P(Tenue("demo_bulle", [(0.3, 1.0, Plein(N[6])), (1.0, 1.6, clip)]), 6, "fondu", 0.6),
        P(TitreChapitre("demo_bulle", "Chương|một", "le premier chapitre", "mai 2024", t0=0.3, fin=2.2), 6, "fondu", 0.6),
        P(Retour("demo_bulle", debut=Plein(N[7])), 4, "fondu", 0.6),
        P(Miroir([([N[0], N[1]], "1984"), ([N[2], (N[3], None, (0.5, 0.4))], "1986")], pas=1.2, vers=Plein(N[5]), suite=1.2), 8, "fondu", 0.6),
        P(Gel(N[9], avant=(N[10], N[11]), lance=0.4), 4, "fondu", 0.6),
        P(Fige(Plein(N[10])), 2, "fondu", 0.6),
        P(Noir(), 1),
    ]
    return [Chapter("temps_c", "DEMO", 0, un, fin=0.5), Chapter("temps_c 2", "DEMO", 0, deux, fin=1.0)]
