"""The fil_briques style: the thread draws, the bricks build, the real photo arrives. Its own four views, with those
of its three parents (brique_b, fil_a, temps_c) around them. The 3D scene and the filmed speech are drawn stand-ins."""

from atelier import project
import _assets

_assets.suite("visuels/demo_scene", 70, graine=12, nom="{:04d}.jpg", debut=0)  # a 3D scene, numbered from 0000
_assets.film("visuels/demo_parole.mov", 4.0, graine=13, son=True)  # the filmed speech, with its sound
SOIE = _assets.image("visuels/demo_soie.png", 1344, 756, 17)

from atelier.core.montage import P, Chapter
from atelier.themes import bricks as B
from atelier.themes import thread as A
from atelier.themes import light_writing as C
from atelier.themes.thread_bricks import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
PAROLE = "../visuels/demo_parole.mov"  # named from originaux/


def film():
    duel = B.Duel([(N[0], 1.0, None), (N[1], 1.0, None)], [(N[2], 1.0, None), (N[4], 1.0, None)], B.Plein(N[5]), pas=0.5, tenue=1.0)
    parole = Parole(PAROLE, 0.5, 3.0, [(0.0, None), (0.8, 2.0), (1.4, ("demo_scene", 0.5)), (1.9, B.Plein(N[6]))])
    for _, _, v in parole.segs:  # the excerpts of the speech are cut into frames beforehand (the film does it in its preparation)
        v = getattr(v, "v", v)
        if isinstance(v, A.Film):
            v.prep()
    plans = [
        P(Morceau("demo_scene", fin=A.Tirage(N[0])), 6),
        P(A.Tirage(N[0], lieu=("Sợi chỉ", "le fil")), 4),
        P(Morceau("demo_scene", 10, 50, debut=B.Plein(N[1]), v=0.5), 4, "fil", 0.8),
        P(DeuxDates(duel, "1984", "1986", t0=0.3, tenue=2.5), 12, "briques", 0.8),
        son(P(parole, 6, "fondu", 0.6), "parole", PAROLE, 0.5, 2.5),
        P(Calee("demo_scene", 0.2, 0.5), 4, "fondu", 0.6),
        P(C.Plein(N[7], lieu=("Khoảnh khắc", "l'instant")), 4, "lueur", 0.8),
        P(A.Cordee([N[8], N[9]], [1.0, 1.0], SOIE), 4, "tisse", 0.8),
    ]
    return [Chapter("fil_briques", "DEMO", 0, plans, fin=1.0)]
