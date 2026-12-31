"""The thread theme: the red thread. Prints and scrolls hanging from the thread, labels drawn with it, re-edited video,
the voice that makes it vibrate. The silk backdrop, the 3D scene and the video excerpt are drawn stand-ins."""

from atelier import project
import _assets

SILK = _assets.image("visuals/demo_soie.png", 1344, 756, 17)  # the silk behind the prints
_assets.frame_sequence("visuals/demo_boite", 70, seed=8, name="{:04d}.jpg", start=0)  # a 3D scene, numbered from 0000
# the frames of Film("demo_clip.mov", 0, 2), as its preparation leaves them
_assets.frame_sequence("work/film/demo_clip_0.00_2.00_0.000_0.000_1.000_1.000_1920_m", 75, seed=9, name="{:05d}.jpg", marker="ok")
VOICE = "../music/DEMO.wav"  # the speech: any sound file, named from originals/

from atelier.core.montage import P, Chapter
from atelier.themes.thread import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    clip = Film("demo_clip.mov", 0, 2, place=("Phim", "le film"), corner="hg", z=(1.0, 1.05))
    mirror = Mirror([(N[5], N[6], 0.5, 0.5), (N[7], N[9], 0.45, 0.55)], [2.0, 2.0], SILK, ("1984", "1986"))
    one = [
        P(Title(Sequence("demo_boite"), "Sợi chỉ đỏ", "le fil rouge", 0.3, 1.8), 6),
        P(Print(N[0], place=("Hà Nội", "la ville"), corner="bg"), 4, "thread", 0.8),
        P(Print(N[1], z=(1.05, 1.003), d=(0.03, 0), place=("Sông", "le fleuve"), corner="hd"), 4, "thread_left", 0.8),
        P(Scrolls([N[3], N[8]], SILK), 6, "weave", 0.8),
        P(RopedPrints([N[0], N[1], N[2]], [1.0, 1.0, 1.0], SILK), 6, "crossfade", 0.6),
        P(RopedPrints([N[4], N[3]], [1.0, 1.0], SILK, direction=-1, height=0.7), 4, "crossfade", 0.6),
        P(clip, 4, "crossfade", 0.6),
        P(Canvas("demo_boite", clip, 0.0, 1.3), 4),
    ]
    two = [
        P(Voice(Print(N[4]), VOICE, 1.0, (0.5, 3.0)), 6),
        P(Legend(Sequence("demo_boite"), ("Lễ cưới", "le mariage"), 0.5, "hd"), 4, "crossfade", 0.6),
        P(PulledBack(Sequence("demo_boite"), 0.3, 1.0), 4, "crossfade", 0.6),
        P(mirror, 8, "crossfade", 0.6),
        P(Knotted(mirror, Print(N[10])), 8),
    ]
    return [Chapter("fil_a", "DEMO", 0, one, end=0.5), Chapter("fil_a 2", "DEMO", 0, two, end=1.0)]
