"""The settings of the engine, shared by the whole process: what a theme plugs in, and what every view reads.

One film, one process, one set of settings. A theme sets them through the engine:

    engine.BANDS = 2.35                                   wide format, black bars
    engine.FINISH = function(frame, t) -> frame             a finish of its own, instead of `finishing.finish`
    engine.CINE = True; engine.RATIO = 2.39                the cinema finish, and the ratio of its frame
    engine.FONTS["name"] = (file, index, weight or None) one more font for `typeset`
    engine.EXTRA["kind"] = function(A, B, e) -> frame      one more transition for `blends.transition`
    engine.OVERLAY = function(frame, shots, duration, t, W, H) -> frame
                                                           a drawing laid over every finished frame of the film

`engine.NAME` and `settings.NAME` are the same variable (see `engine`): assigning one is seen through the other.
The modules of the engine read them as `settings.NAME` at the moment they draw, never `from settings import NAME`,
which would keep the value of the day of the import.

Every theme and many montages assign them: FONTS, BANDS (bars), FINISH, CINE (cinema), EXTRA, RATIO, FPS, D;
OVERLAY is for what must never move while the shots change under it (a corner marker: maps/thread_marker.py).
"""

from atelier import project

FPS = 30  # frames per second of the film
D = project.D  # the folder of the film
FONTS = {  # short name -> (file, index of the face in the file, weight of a variable font or None)
    "big": ("/System/Library/Fonts/Avenir Next Condensed.ttc", 8, None),
    "demi": ("/System/Library/Fonts/Avenir Next Condensed.ttc", 2, None),
    "thin": ("/System/Library/Fonts/Avenir Next.ttc", 5, None),
    "rounded": ("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf", 0, None),
    "lum": (project.A + "/fonts/Cinzel.ttf", 0, 700),
    "deco": (project.A + "/fonts/CinzelDecorative-Bold.ttf", 0, None),
    "bask": (project.A + "/fonts/CormorantGaramond.ttf", 0, 600),
    "ital": (project.A + "/fonts/CormorantGaramond-Italic.ttf", 0, 560),
    "rune": (project.A + "/fonts/NotoSansRunic.ttf", 0, None),
}
EXTRA = {}  # transitions added by a theme: EXTRA["kind"] = function(A, B, e) -> frame
BANDS = None  # wide format (2.35...) with thin black bars: leaves room for the sky
FINISH = None  # final finish specific to a theme: FINISH(frame, t) -> frame
CINE = False  # True: the cinema finish of `finish` (vignette, anamorphic streaks, halation, grain, bars)
RATIO = 2.0  # ratio of the frame between the bars, in cinema mode
OVERLAY = None  # drawn over every finished frame, after the transitions, the finish and the fades: OVERLAY(frame, shots, duration, t, W, H) -> frame

HOOKS = ("FPS", "D", "FONTS", "EXTRA", "BANDS", "FINISH", "CINE", "RATIO", "OVERLAY")  # the names `engine` forwards here
