"""The thread_bricks theme: the thread draws, the bricks build, the real photo arrives. Its own four views, with those
of its three parents (bricks, thread, light_writing) around them. The 3D scene and the filmed speech are drawn stand-ins."""

from atelier import project
import _assets

_assets.frame_sequence("visuals/demo_scene", 70, seed=12, name="{:04d}.jpg", start=0)  # a 3D scene, numbered from 0000
_assets.film("visuals/demo_speech.mov", 4.0, seed=13, sound=True)  # the filmed speech, with its sound
SILK = _assets.image("visuals/demo_silk.png", 1344, 756, 17)

from atelier.core.montage import P, Chapter
from atelier.themes import bricks as B
from atelier.themes import thread as A
from atelier.themes import light_writing as C
from atelier.themes.thread_bricks import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
SPEECH = "../visuals/demo_speech.mov"  # named from originals/


def film():
    duel = B.Duel([(N[0], 1.0, None), (N[1], 1.0, None)], [(N[2], 1.0, None), (N[4], 1.0, None)], B.FullFrame(N[5]), step=0.5, hold=1.0)
    speech = Speech(SPEECH, 0.5, 3.0, [(0.0, None), (0.8, 2.0), (1.4, ("demo_scene", 0.5)), (1.9, B.FullFrame(N[6]))])
    for _, _, v in speech.segs:  # the excerpts of the speech are cut into frames beforehand (the film does it in its preparation)
        v = getattr(v, "v", v)
        if isinstance(v, A.Film):
            v.prep()
    shots = [
        P(Piece("demo_scene", end=A.Print(N[0])), 6),
        P(A.Print(N[0], place=("Sợi chỉ", "le fil")), 4),
        P(Piece("demo_scene", 10, 50, start=B.FullFrame(N[1]), v=0.5), 4, "thread", 0.8),
        P(TwoDates(duel, "1984", "1986", t0=0.3, hold=2.5), 12, "bricks", 0.8),
        mark_sound(P(speech, 6, "crossfade", 0.6), "speech", SPEECH, 0.5, 2.5),
        P(LockedScene("demo_scene", 0.2, 0.5), 4, "crossfade", 0.6),
        P(C.FullFrame(N[7], place=("Khoảnh khắc", "l'instant")), 4, "glow", 0.8),
        P(A.RopedPrints([N[8], N[9]], [1.0, 1.0], SILK), 4, "weave", 0.8),
    ]
    return [Chapter("thread_bricks", "DEMO", 0, shots, end=1.0)]
