"""mountain.py: version 1. The scale model opens, becomes the real mountain, the flyover goes on; everything ends on the Eiffel towers."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *
from atelier.themes import bare

R = json.load(open(project.D + "/work/rhythm.json"))
WHITE, RED = (255, 255, 255), (70, 80, 255)
thousands = lambda z: f"{z:,} m".replace(",", " ")


def counter(o, t):  # 0-6.2 s: the mountain grows; the figure follows the real height of the plates
    n = t * 30
    z = 8091 if n >= 180 else int(round(np.interp(n, [0, 185], [2900, 8200]) / 10) * 10)
    return lay(o.copy(), thousands(min(z, 8091)), 0.045, 0.06, 0.16, WHITE, min(1, t / 0.5) * smooth((8.6 - t) / 0.8)) if t < 8.6 else o


def towers(o, t):  # towers: frame 200, one every 10 frames
    n = t * 30
    k = int(np.clip((n - 200) // 10 + 1, 0, 12))
    o = o.copy()
    if k:
        a = smooth((n - 200) / 8)
        o = lay(o, str(k), 0.045, 0.05, 0.21, RED, a)
        o = lay(o, "TOURS EIFFEL" if k > 1 else "TOUR EIFFEL", 0.045 + (0.052 if k < 10 else 0.098), 0.066, 0.085, WHITE, a)
    z = smooth((n - 330) / 16)
    return lay(lay(o, "ANNAPURNA  8 091 m", 0.955, 0.06, 0.085, WHITE, z, "r"), "CAMP DE BASE  4 130 m", 0.955, 0.86, 0.085, WHITE, z, "r")


def ph(n, T, tr="cut", dt=0.5, direction="forward", l=None, **k):
    return P(View(n, direction, **k), T, tr, dt, over=place(*l) if l else None)


def film():
    A = [P(Sequence("opening", text=counter), 34)]  # 23.7 s
    B = [
        ph("L_DSCF8752", 8, "cloud", 1.6, "rise", ("KATMANDOU",)),
        ph("L_DSCF8708", 7),
        ph("L_DSCF8760", 7, "cut", 0.5, "back"),
        ph("L_DSCF8767", 7, "slide", 0.5),
        ph("L_DSCF8712", 7),
        P(TallScan("L_DSCF8773"), 9, "rise", 0.7),
        ph("L_DSCF8784", 7, "crossfade", 0.7, "right"),
        ph("S_P1070052", 7),
        ph("S_P1070080", 7),
        ph("L_DSCF8806", 8, "cloud", 1.4, "forward", ("AUSTRALIAN CAMP", "2 055 m")),
        ph("L_DSCF8849", 7),
        ph("L_DSCF8847", 7, "slide", 0.5),
        P(Sequence("south"), 17, "cloud", 1.4),
        ph("L_DSCF8897", 8, "crossfade", 1.0, "back", ("LANDRUK", "1 648 m")),
        ph("L_DSCF8872", 7, "cut", 0.5, "right"),
        ph("L_DSCF8882", 7),
        ph("L_DSCF8893", 7),
        ph("L_DSCF8919", 7, "zoom", 0.6),
        ph("S_P1070221", 7, "cut", 0.5, "back", ("JHINU",)),
        P(TallScan("L_DSCF8920"), 9, "rise", 0.7),
        ph("L_DSCF8971", 8, "crossfade", 0.8, "forward", ("CHHOMRONG", "2 197 m")),
        ph("S_P1070243", 7),
        ph("L_DSCF8973", 7, "cut", 0.5, "rise"),
        ph("L_DSCF8975", 8),
    ]
    C = [
        ph("L_DSCF8993", 4, "cloud", 1.6),
        ph("L_DSCF9001", 4, "crossfade", 0.8),
        ph("L_DSCF9011", 4),
        P(Sequence("gorge"), 9, "cloud", 1.6),
        ph("L_DSCF9051", 4, "cloud", 1.4, "forward", ("HIMALAYA", "2 842 m", bare.DIN, (255, 255, 255), "r")),
        ph("L_DSCF9064", 4, "crossfade", 1.0, "right"),
        ph("L_DSCF9047", 4, "cut"),
        ph("L_DSCF9080", 4, "cloud", 1.4, "forward", ("DEURALI", "3 178 m")),
        ph("L_DSCF9088", 4, "crossfade", 1.0, "left"),
        ph("L_DSCF9115", 4, "crossfade", 0.8),
        ph("L_DSCF9140", 4, "cloud", 1.6),
        P(SideBySide("L_DSCF9141", "L_DSCF9144", "L_DSCF9147"), 5, "crossfade", 0.6),
        ph("S_P1070344", 5, "cut", 0.5, "forward", cy=0.38, strength=0.4),
    ]
    E = [
        ph("L_DSCF9151", 7, "cloud", 2.2, "right"),
        P(Sequence("rock_wall"), 10, "cloud", 1.6),
        P(Wide("L_DSCF9170"), 8, "crossfade", 0.8),
        ph("L_DSCF9160", 5),
        ph("L_DSCF9180", 5, "cut", 0.5, "back"),
        ph("L_DSCF9159", 5),
        ph("L_DSCF9185", 5, "crossfade", 0.7, "rise"),
        ph("L_DSCF9190", 5),
        ph("L_DSCF9192", 6),
    ]
    F = [
        P(Sequence("end"), 19, "cloud", 1.6),
        ph("L_DSCF9197", 6),
        ph("L_DSCF9200", 6, "crossfade", 0.6),
        ph("L_DSCF9217", 6),
        ph("L_DSCF9218", 6, "slide", 0.5),
        ph("L_DSCF9228", 6, "crossfade", 0.7, "rise"),
        ph("L_DSCF9249", 6),
        ph("L_DSCF9251", 6, "cut", 0.5, "right"),
        ph("L_DSCF9263", 6, "rise", 0.6),
        ph("S_P1070481", 6, cy=0.0),
        ph("L_DSCF9287", 6),
        ph("L_DSCF9295", 6, "crossfade", 0.7, "forward", ("GHANDRUK", "2 022 m")),
        ph("L_DSCF9291", 6),
        ph("S_P1070565", 6),
        ph("L_DSCF9307", 6, "crossfade", 0.7, "right"),
        ph("L_DSCF9311", 6),
        P(
            Profile(
                View("L_DSCF9309", "left"),
                11.0,
                [
                    ("Australian Camp", 0.12),
                    ("Landruk", 0.12),
                    ("Chhomrong", 0.12),
                    ("Bamboo", 0.20),
                    ("Deurali", 0.12),
                    ("Annapurna Base Camp", 0.12),
                    ("Ghandruk", 0.12),
                    ("Birethanti", 0.12),
                ],
            ),
            20,
            "crossfade",
            0.7,
        ),
        ph("L_DSCF9346", 7, "cloud", 1.4, "forward", ("POKHARA",)),
        ph("L_DSCF9333", 6),
        ph("S_P1070629", 6),
        ph("L_DSCF9341", 7, "crossfade", 0.8, "right"),
    ]
    G = [P(Sequence("towers", text=towers), 25, "cloud", 2.0)]
    return [
        Chapter("opening", "NP1a", 0, A, 0.8),
        Chapter("road", "NP2a", 2, B, 1.2),
        Chapter("mist", "NP3a", 2, C, 2.0, 0.6),
        Chapter("wall", "NP1b", 38, E, 1.4, 0.3),
        Chapter("return", "NP7a", 1, F, 1.6, 0.2),
        Chapter("towers", "NP1a", 56, G, 2.5, 0.2),
    ]
