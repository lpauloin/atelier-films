"""The bricks theme: everything is built in bricks before it becomes real. The 3D scene, the towed car, the video
and the poses of one scene are drawn stand-ins."""

from atelier import project
import _assets

_assets.frame_sequence("visuals/demo_briques", 70, seed=10, name="{:04d}.jpg", start=0)  # a 3D scene, numbered from 0000
_assets.image("visuals/trailer/0000.png", 600, 400, 21, alpha="subject")  # the brick car of the "tow" transition
_assets.film("visuals/demo_clip.mov", 3.0, seed=9)  # a video, named from originals/ as "../visuals/demo_clip.mov"
_assets.folder("work/bl")  # where Mosaic keeps its sheet of bricks: the folder normally exists once a 3D scene has been prepared
POSES = _assets.poses("visuals/demo_pose{}.png", 3)[:2]  # two registered poses of one scene

import cv2
from atelier.core.montage import P, Chapter
from atelier.themes.bricks import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
CLIP = "../visuals/demo_clip.mov"


def _photo(n):
    return cv2.imread(f"{D}/originals/{n}.jpg")


def _mask(n):
    return cv2.imread(f"{D}/work/masks/{n}.png", 0)


def film():
    # the group of the line-up: the balloon of the photo, cut in two by a vertical line through its middle
    x, y, w, h = IDX[N[6]]["obj"][0]
    middle = [(x + w / 2, y - 0.05), (x + w / 2, y + h + 0.05)]
    scene = Decor(_photo, _mask, lambda: _photo(N[0]), (100, 1100))
    video = Video("demo", CLIP, 0.5, 2.0, place=("Phim", "le film"))
    one = [
        P(FullFrame(N[0], place=("Viên gạch", "la brique")), 4),
        P(FullFrame(N[1], z=(1.05, 1.0), c=(0.4, 0.5), place=("Ở trên", "en haut"), corner="hd"), 4, "bricks", 0.8),
        P(Sequence("demo_briques", end=FullFrame(N[2]), place=("Cảnh", "la scène")), 6, "crossfade_b", 0.6),
        P(Alive(POSES, step=0.5, place=("Sống", "vivante")), 4, "tow", 1.0),
        P(
            Wall([(N[3], 0.08, 0.1, 0.25, 0.8, 0.2, 1.0, None), (N[4], 0.4, 0.15, 0.5, 0.5, 0.6, 1.1, (0.5, 0.5))], place=("Bức tường", "le mur")),
            6,
            "crossfade",
            0.6,
        ),
        P(Arch(scene, [(N[1], N[2]), ((N[4], N[5]), 0.5, 0.8), (N[6],)], step=0.5, va=0.8), 8, "crossfade", 0.6),
        P(Mosaic(FullFrame(N[7]), FullFrame(N[9]), [N[0], N[1], N[2], N[4]], N, n=17, pullback=2.5, waiting=0.3, sharp=1.0), 8, "crossfade", 0.6),
    ]
    two = [
        P(video, 4),
        P(Cuts([(0.0, FullFrame(N[10]), 0.0), (1.0, Video("demo", CLIP, 0.5, 2.0), 1.0), (2.0, FullFrame(N[11]), 0.0)]), 6, "crossfade", 0.6),
        P(LineUp(N[6], lambda: _mask(N[6]) / 255.0, [middle], [1, 0], step=0.3, start=0.3, hold=1.0, nx=24), 8, "crossfade", 0.6),
        P(
            Duel(
                [(N[0], 1.0, None), (N[1], 1.1, None)],
                [(N[2], 1.0, None), (N[4], 1.0, (0.5, 0.5))],
                FullFrame(N[5]),
                step=0.5,
                dates=("1984", "1986"),
                hold=1.0,
            ),
            12,
            "crossfade",
            0.6,
        ),
    ]
    return [Chapter("brique_b", "DEMO", 0, one, end=0.5), Chapter("brique_b 2", "DEMO", 0, two, end=1.0)]
