"""The fil_a style: the red thread. Prints and scrolls hanging from the thread, labels drawn with it, re-edited video,
the voice that makes it vibrate. The silk backdrop, the 3D scene and the video excerpt are drawn stand-ins."""

from atelier import project
import _assets

SOIE = _assets.image("visuels/demo_soie.png", 1344, 756, 17)  # the silk behind the prints
_assets.suite("visuels/demo_boite", 70, graine=8, nom="{:04d}.jpg", debut=0)  # a 3D scene, numbered from 0000
# the frames of Film("demo_clip.mov", 0, 2), as its preparation leaves them
_assets.suite("work/film/demo_clip_0.00_2.00_0.000_0.000_1.000_1.000_1920_m", 75, graine=9, nom="{:05d}.jpg", temoin="ok")
VOIX = "../musique/DEMO.wav"  # the speech: any sound file, named from originaux/

from atelier.core.montage import P, Chapter
from atelier.themes.thread import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    clip = Film("demo_clip.mov", 0, 2, lieu=("Phim", "le film"), coin="hg", z=(1.0, 1.05))
    miroir = Miroir([(N[5], N[6], 0.5, 0.5), (N[7], N[9], 0.45, 0.55)], [2.0, 2.0], SOIE, ("1984", "1986"))
    un = [
        P(Titre(Suite("demo_boite"), "Sợi chỉ đỏ", "le fil rouge", 0.3, 1.8), 6),
        P(Tirage(N[0], lieu=("Hà Nội", "la ville"), coin="bg"), 4, "fil", 0.8),
        P(Tirage(N[1], z=(1.05, 1.003), d=(0.03, 0), lieu=("Sông", "le fleuve"), coin="hd"), 4, "fil_g", 0.8),
        P(Rouleaux([N[3], N[8]], SOIE), 6, "tisse", 0.8),
        P(Cordee([N[0], N[1], N[2]], [1.0, 1.0, 1.0], SOIE), 6, "fondu", 0.6),
        P(Cordee([N[4], N[3]], [1.0, 1.0], SOIE, sens=-1, haut=0.7), 4, "fondu", 0.6),
        P(clip, 4, "fondu", 0.6),
        P(Toile("demo_boite", clip, 0.0, 1.3), 4),
    ]
    deux = [
        P(Voix(Tirage(N[4]), VOIX, 1.0, (0.5, 3.0)), 6),
        P(Legende(Suite("demo_boite"), ("Lễ cưới", "le mariage"), 0.5, "hd"), 4, "fondu", 0.6),
        P(Recul(Suite("demo_boite"), 0.3, 1.0), 4, "fondu", 0.6),
        P(miroir, 8, "fondu", 0.6),
        P(Noue(miroir, Tirage(N[10])), 8),
    ]
    return [Chapter("fil_a", "DEMO", 0, un, fin=0.5), Chapter("fil_a 2", "DEMO", 0, deux, fin=1.0)]
