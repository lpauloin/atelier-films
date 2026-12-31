"""The engine alone, without a theme: every basic view and every transition."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.core.engine import Photo, Slide, Pano, Split, Burst, Dolly, Black

A, B, C, D_, V = "DEMO_0001.jpg", "DEMO_0002.jpg", "DEMO_0003.jpg", "DEMO_0005.jpg", "DEMO_0004.jpg"


def film():
    shots = [
        P(Photo(A), 4),
        P(Photo(B, direction="back"), 4, "crossfade", 0.8),
        P(Slide(C, "right"), 4, "slide", 0.6),
        P(Slide(D_, "left", cy=0.4), 4, "rise", 0.6),
        P(Dolly(A, direction="left"), 4, "zoom", 0.6),
        P(Split([(Photo(B, flat=True), 0, 0, 0.5, 1, 0.0, "g"), (Photo(C, flat=True), 0.5, 0, 0.5, 1, 0.5, "d")]), 4, "slide-", 0.6),
        P(Burst([Photo(A, flat=True), Photo(B, flat=True), Photo(C, flat=True)], [0, 1, 2]), 6, "sun", 0.8),
        P(Black(), 2, "crossfade", 0.5),
        P(Photo(V), 4, "rise-", 0.6, name="LE BALLON"),
    ]
    return [Chapter("moteur", "DEMO", 0, shots, end=1.0)]
