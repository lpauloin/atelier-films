"""The brique_b style: everything is built in bricks before it becomes real. The 3D scene, the towed car, the video
and the poses of one scene are drawn stand-ins."""

from atelier import project
import _assets

_assets.suite("visuels/demo_briques", 70, graine=10, nom="{:04d}.jpg", debut=0)  # a 3D scene, numbered from 0000
_assets.image("visuels/remorque/0000.png", 600, 400, 21, alpha="sujet")  # the brick car of the "remorque" transition
_assets.film("visuels/demo_clip.mov", 3.0, graine=9)  # a video, named from originaux/ as "../visuels/demo_clip.mov"
_assets.dossier("work/bl")  # where Mosaique keeps its sheet of bricks: the folder normally exists once a 3D scene has been prepared
POSES = _assets.poses("visuels/demo_pose{}.png", 3)[:2]  # two registered poses of one scene

import cv2
from atelier.core.montage import P, Chapter
from atelier.themes.bricks import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
CLIP = "../visuels/demo_clip.mov"


def _photo(n):
    return cv2.imread(f"{D}/originaux/{n}.jpg")


def _masque(n):
    return cv2.imread(f"{D}/work/masques/{n}.png", 0)


def film():
    # the group of the line-up: the balloon of the photo, cut in two by a vertical line through its middle
    x, y, w, h = IDX[N[6]]["obj"][0]
    milieu = [(x + w / 2, y - 0.05), (x + w / 2, y + h + 0.05)]
    scene = Decor(_photo, _masque, lambda: _photo(N[0]), (100, 1100))
    video = Video("demo", CLIP, 0.5, 2.0, lieu=("Phim", "le film"))
    un = [
        P(Plein(N[0], lieu=("Viên gạch", "la brique")), 4),
        P(Plein(N[1], z=(1.05, 1.0), c=(0.4, 0.5), lieu=("Ở trên", "en haut"), coin="hd"), 4, "briques", 0.8),
        P(Suite("demo_briques", fin=Plein(N[2]), lieu=("Cảnh", "la scène")), 6, "fondu_b", 0.6),
        P(Vive(POSES, pas=0.5, lieu=("Sống", "vivante")), 4, "remorque", 1.0),
        P(
            Mur([(N[3], 0.08, 0.1, 0.25, 0.8, 0.2, 1.0, None), (N[4], 0.4, 0.15, 0.5, 0.5, 0.6, 1.1, (0.5, 0.5))], lieu=("Bức tường", "le mur")),
            6,
            "fondu",
            0.6,
        ),
        P(Arche(scene, [(N[1], N[2]), ((N[4], N[5]), 0.5, 0.8), (N[6],)], pas=0.5, va=0.8), 8, "fondu", 0.6),
        P(Mosaique(Plein(N[7]), Plein(N[9]), [N[0], N[1], N[2], N[4]], N, n=17, recul=2.5, attente=0.3, net=1.0), 8, "fondu", 0.6),
    ]
    deux = [
        P(video, 4),
        P(Coupes([(0.0, Plein(N[10]), 0.0), (1.0, Video("demo", CLIP, 0.5, 2.0), 1.0), (2.0, Plein(N[11]), 0.0)]), 6, "fondu", 0.6),
        P(Alignement(N[6], lambda: _masque(N[6]) / 255.0, [milieu], [1, 0], pas=0.3, debut=0.3, tenue=1.0, nx=24), 8, "fondu", 0.6),
        P(
            Duel([(N[0], 1.0, None), (N[1], 1.1, None)], [(N[2], 1.0, None), (N[4], 1.0, (0.5, 0.5))], Plein(N[5]), pas=0.5, dates=("1984", "1986"), tenue=1.0),
            12,
            "fondu",
            0.6,
        ),
    ]
    return [Chapter("brique_b", "DEMO", 0, un, fin=0.5), Chapter("brique_b 2", "DEMO", 0, deux, fin=1.0)]
