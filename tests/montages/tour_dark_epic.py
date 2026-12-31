"""The dark_epic theme (dark tale, wide format)."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    shots = [
        P(Title(N[0], "LA DÉMONSTRATION", "un film d'essai"), 8),
        P(ChapterCard(N[1], "Premier chapitre", "les montagnes", "I"), 6, "luma", 0.8),
        P(FullFrame(N[2], place="LE LAC"), 4, "shattering", 0.8),
        P(FullFrame(N[4], said="une légende", pan=(0.3, 0.7)), 4, "wing", 0.8),
        P(Hero(N[5], "LE BALLON", "espèce rare"), 6, "black", 0.8),
        P(Narration(N[6], ["Il était une fois", "un ballon rouge."]), 6, "crossfade", 0.8),
        P(FullFrame(N[3], top=True), 4, "zoom", 0.6),
        P(FullFrame(N[7], tilt=(0.3, 0.7)), 4, "slide", 0.6),
    ]
    return [Chapter("dark_epic", "DEMO", 0, shots, end=1.0)]
