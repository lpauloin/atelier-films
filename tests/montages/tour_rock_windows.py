"""The rock_windows theme: the film carved in the rock, with the views it borrows from bright under its own grading.

It enhances the photos 7, 8 and 9 only; its other photos are declared RAW (see tour_carved_stone: carved_stone, rock_windows and illuminated share
the folder of their enhanced photos).
"""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.rock_windows import *

N = [f"DEMO_{i:04d}" for i in range(7, 13)]
RAW.update(N[3:])


def film():
    one = [
        P(Engraved("TAŞ", N[0], fr="la pierre"), 8),
        P(View(N[1], tr="Vadi", fr="la vallée"), 4, "ebru", 1.0),
        P(View(N[2], fr="le soir", pan=(0.3, 0.7)), 4, "crossfade", 0.6),
        P(Window(N[3], N[4]), 6, "crossfade", 0.6),
        P(Niches(N[5], [N[0], N[1], N[3]], step=0.5, tr="Güvercinlik", fr="les niches"), 6, "ebru", 1.0),
        P(Niches(N[5], [N[2], N[4]], step=0.5, zooms={N[2]: 1.3}, anchors={N[4]: (0.5, 0.5)}), 4, "crossfade", 0.6),
        P(Karagoz([N[0], N[3], N[5]], tr="Karagöz", fr="les ombres"), 8, "crossfade", 0.6),
        P(Karagoz([N[1], N[4]], step=0.25, height=0.5, guards={N[4]: (0.0, 0.6)}), 4, "crossfade", 0.6),
    ]
    two = [  # two of the views borrowed from bright, here under the grading of rock_windows (the others are in tour_bright)
        P(Prints([N[2]], place="Debout"), 4),
        P(Punch(N[4]), 4, "crossfade", 0.6),
    ]
    return [Chapter("rock_windows", "DEMO", 0, one, end=0.5), Chapter("rock_windows 2", "DEMO", 0, two, end=1.0)]
