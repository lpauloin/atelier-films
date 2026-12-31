"""The light_writing theme: the suspended instant. Real photos, writing with light, strips, lanterns, water mirror.
The set image, the 3D sequence, the video and the burst of one scene are drawn stand-ins."""

from atelier import project
import _assets

_assets.image("visuals/demo_decor.png", 1344, 756, 18)  # a set image
_assets.frame_sequence("visuals/demo_bubble", 70, seed=11, name="{:04d}.jpg", start=0)  # a computed sequence, numbered from 0000
_assets.film("visuals/demo_clip.mov", 3.0, seed=9)
POSES = _assets.poses("visuals/demo_pose{}.png", 3)  # a burst: three poses of one scene

from atelier.core.montage import P, Chapter
from atelier.themes.light_writing import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


class VisualExcerpt(Excerpt):
    """an Excerpt whose video sits in visuals/.

    Excerpt picks its file among originals/; the demo film must keep its twelve photos there and nothing else
    (other tests count them): the search is skipped, the rest of the view is the real one.
    """

    def __init__(s, f, start, duration, frame=None, real=False, hold=0.0, lum=1.0, place=None, corner="bl", width=1920):
        s.f = "../visuals/" + f
        s.d0, s.du, s.c, s.real, s.fi, s.hlg, s.lum, s.place, s.corner, s.width = start, duration, frame, real, hold, False, lum, place, corner, width
        s.n = None


def film():
    day = FullFrame(N[1], place=("Hà Nội", "10 mai"))
    one = [
        P(Title(N[0], "Thời gian", subtitle="le temps suspendu", writing=2.0), 8),
        P(day, 4, "glow", 0.8),
        P(FullFrame(N[2], z=(1.05, 1.003), c=(0.45, 0.5), d=(0.03, 0), place=("Sông", "le fleuve"), corner="tr", blue=True), 4, "black", 0.8),
        P(Living(POSES, hold=0.8, place=("Sống", "la rafale"), L=960), 6, "crossfade", 0.6),
        P(Decor("demo_decor.png", place=("Cảnh", "le décor")), 4, "crossfade", 0.6),
        P(SequenceTitle("demo_bubble", "Bong bóng", t0=0.3, writing=1.2, end=2.2), 6, "crossfade", 0.6),
        P(Twilight(FullFrame(N[4]), FullFrame(N[4], blue=True)), 6, "crossfade", 0.6),
        P(Sequence("demo_bubble", start=FullFrame(N[5]), end=FullFrame(N[6]), place=("Bay", "le vol")), 6, "crossfade", 0.6),
        P(Streak([N[7], (N[3], (0.5, 0.4)), N[9]], step=0.9, flight=0.4), 6, "crossfade", 0.6),
        P(Shutters([N[3], N[8], (N[10], (0.5, 0.5)), N[11]], step=0.25), 4, "crossfade", 0.6),
    ]
    clip = VisualExcerpt("demo_clip.mov", 0.5, 2.0, place=("Phim", "le film"))
    two = [
        P(Bubbles([(N[0], (0.5, 0.5), 1.0), (N[1], (0.5, 0.5), 1.2), (N[2], (0.5, 0.5), 1.0)]), 6),
        P(Bubbles([(N[4], (0.5, 0.5), 1.0), (N[5], (0.4, 0.5), 1.0)], seed=5), 4, "crossfade", 0.6),
        P(clip, 4, "crossfade", 0.6),
        P(VisualExcerpt("demo_clip.mov", 0.5, 2.0, frame=(0.2, 0.2, 0.6), hold=0.5, lum=1.2), 4, "crossfade", 0.6),
        P(Sustained("demo_bubble", [(0.3, 1.0, FullFrame(N[6])), (1.0, 1.6, clip)]), 6, "crossfade", 0.6),
        P(ChapterTitle("demo_bubble", "Chương|một", "le premier chapitre", "mai 2024", t0=0.3, end=2.2), 6, "crossfade", 0.6),
        P(Reversed("demo_bubble", start=FullFrame(N[7])), 4, "crossfade", 0.6),
        P(
            Mirror([([N[0], N[1]], "1984"), ([N[2], (N[3], None, (0.5, 0.4))], "1986")], step=1.2, towards=FullFrame(N[5]), continuation=1.2),
            8,
            "crossfade",
            0.6,
        ),
        P(Freeze(N[9], before=(N[10], N[11]), run_up=0.4), 4, "crossfade", 0.6),
        P(Frozen(FullFrame(N[10])), 2, "crossfade", 0.6),
        P(Black(), 1),
    ]
    return [Chapter("light_writing", "DEMO", 0, one, end=0.5), Chapter("light_writing 2", "DEMO", 0, two, end=1.0)]
