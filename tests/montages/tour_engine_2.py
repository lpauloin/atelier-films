"""The engine alone, second part: illustration with depth, video excerpt, panorama, diorama, relief map, light and labels."""

from atelier import project
import _assets

_assets.image("visuals/demo_illus_4k.jpg", 960, 540, 3)
_assets.video("9001", 0, 2)  # stands for originals/DSCF9001.MOV, already cut into frames
_assets.panorama("visuals/demo_pano.jpg")
_assets.image("work/backdrop/demo_raw.jpg", 960, 600, 5)  # diorama: the photo, the mask of its subject, then a decor behind it
_assets.mask("work/backdrop/demo_m.png", 960, 600, 5)
_assets.image("work/backdrop/demo_nuit_fg.jpg", 960, 600, 5)
_assets.grey("work/backdrop/demo_nuit_k.png", 960, 600, 5, "down")
_assets.image("work/backdrop/demo_nuit_bg.jpg", 1200, 750, 6)
_assets.frame_sequence("blender/demo_carte", 40, 480, 270, 8)  # relief map: frames and the screen position of each name on each frame
_assets.data(
    "blender/demo_carte/stages.json", dict(screen=dict(departure=[[0.25 + 0.002 * i, 0.6] for i in range(40)], col=[[0.7 - 0.003 * i, 0.4] for i in range(40)]))
)

from atelier.core import engine
from atelier.core.montage import P, Chapter
from atelier.core.engine import Photo, Slide, Pano, Split, Burst, Dolly, Black, Visual, Video, Diorama, ReliefMap

A, B, C, D_, V = "DEMO_0006.jpg", "DEMO_0007.jpg", "DEMO_0008.jpg", "DEMO_0010.jpg", "DEMO_0009.jpg"


def _title(o, t, remaining):
    return engine.write_text(o, "DERRIÈRE", 0.5, 0.5, 0.2, "big", t=t, out=remaining)


def _place(o, t, remaining):
    o = engine.pin(o, "LE COL", 0.3, 0.5, min(1.0, t / 0.4), subtitle="JOUR 2")
    return engine.write_text(o, "le soir", 0.06, 0.9, 0.05, "ital", t=t, out=remaining, centre=False, shadow=0.5)


class Light:
    """a photo under the real-light helpers of the engine: glow of the highlights, rays from the sun"""

    def __init__(s, n):
        s.v = Photo(n, flat=True)

    def image(s, t, d, W, H, under=None):
        o = engine.bloom(s.v.image(t, d, W, H), 0.8)
        return engine.rays(o, strength=0.9, t=t)


def film():
    one = [
        P(Visual("demo_illus"), 4),
        P(Visual("demo_illus", horizon=0.5, direction="left", strength=1.5), 4, "crossfade", 0.6),
        P(Visual("demo_illus", direction="back"), 4, "zoom", 0.6),
        P(Video("9001", 0, 2), 4, "slide", 0.6),
        P(Video("9001", 0, 2, speed=0.5, lum=0.5, warmth=1.0), 4, "sun", 0.8, name="AU RALENTI", side="d"),
        P(Pano("visuals/demo_pano.jpg"), 4, "crossfade", 0.6),
        P(Pano("visuals/demo_pano.jpg", "left", 0.2, 0.8), 4, "rise", 0.6),
        P(Photo(A, frame=(0.2, 0.2, 0.6), direction="left", strength=1.5, depth=1.5, lum=0.45, warmth=0.5), 4, "crossfade", 0.6, text=_title),
        P(Photo(B, direction="up", anchor=(0.5, 0.5)), 4, "crossfade", 0.6, over=_place, halo=(0.7, 0.2, 0.6), specks=0.8),
    ]
    two = [
        P(Diorama("demo", None), 4),
        P(Diorama("demo", None, "left", scroll_speed=0.3), 4, "crossfade", 0.6),
        P(Diorama("demo", "nuit", "back", cy=0.5), 4, "crossfade", 0.6),
        P(Diorama("demo", "nuit", "up", scroll_speed=-0.2), 4, "crossfade", 0.6),
        P(ReliefMap("demo_carte", 1, 40, [("departure", "DÉPART", 0.0, 0.5, None), ("col", "LE COL", 0.3, 1.0, "JOUR 2")]), 6, "crossfade", 0.6),
        P(Dolly(C, direction="forward", horizon=0.5), 4, "crossfade", 0.6),
        P(Slide(V, "up"), 4, "slide-", 0.6),
        P(Slide(D_, "forward", cx=0.3, cy=0.6), 4, "crossfade", 0.6),
        P(
            Split(
                [
                    (Photo(A, flat=True), 0, 0, 1, 0.5, 0.0, "h"),
                    (Photo(B, flat=True), 0, 0.5, 0.5, 0.5, 0.3, "b"),
                    (Black((40, 60, 200)), 0.5, 0.5, 0.5, 0.5, 0.6, ""),
                ]
            ),
            4,
            "crossfade",
            0.6,
        ),
        P(Light(C), 4, "crossfade", 0.6),
    ]
    return [Chapter("moteur 2", "DEMO", 0, one, end=0.5), Chapter("moteur 3", "DEMO", 0, two, end=1.0)]
