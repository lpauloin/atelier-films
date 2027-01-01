"""temple.py: version 2. The pilgrimage: a temple above the clouds, the photos turn on the prayer wheels; behind the gate, the mountain."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *

GOLD = (120, 205, 255)


def title(o, t):
    return lay(o.copy(), "NÉPAL", 0.5, 0.70, 0.17, GOLD, smooth((t - 1.2) / 1.2) * smooth((6.2 - t) / 0.9), "c", CIN) if 1.2 < t < 6.2 else o


def ph(n, T, tr="cut", dt=0.5, direction="forward", l=None, **k):
    return P(View(n, direction, **k), T, tr, dt, over=place(l, None, CIN, GOLD) if l else None)


def film():
    A = [
        P(Sequence("arrival", text=title), 15),
        ph("L_DSCF8720", 6, "prayer_wheel", 1.1, "rise", "SWAYAMBHUNATH"),
        ph("L_DSCF8738", 5),
        ph("L_DSCF8731", 5, "prayer_wheel", 0.9),
        P(TallScan("L_DSCF8755"), 7, "crossfade", 0.6),
        ph("L_DSCF8762", 5, cy=0.6),
        ph("L_DSCF8777", 5, "prayer_wheel", 0.9, cy=0.0),
        P(Sequence("wheel1"), 12, "crossfade", 0.8),
        ph("L_DSCF9137", 6, "prayer_wheel", 1.0),
        ph("L_DSCF9124", 5),
        ph("S_P1070263", 5, "prayer_wheel", 0.9),
        ph("L_DSCF9067", 5),
        ph("S_P1070037", 5, "prayer_wheel", 0.9),
        ph("L_DSCF9244", 6),
    ]
    B = [
        P(Sequence("climb"), 13, "crossfade", 0.8),
        ph("S_P1070668", 6, "prayer_wheel", 1.0, "forward", "PATAN"),
        ph("S_P1070693", 6),
        ph("S_P1070539", 6, "prayer_wheel", 0.9),
        ph("S_P1070531", 6),
        ph("S_P1070071", 6, "prayer_wheel", 0.9),
        ph("L_DSCF9267", 6),
        ph("L_DSCF9258", 6, "prayer_wheel", 0.9),
        ph("L_DSCF9272", 6, "crossfade", 0.6),
        ph("L_DSCF9275", 6),
        P(SideBySide("L_DSCF9437", "S_IMG_1886", "L_DSCF9282"), 8, "crossfade", 0.5),
        P(Sequence("wheel2"), 13, "crossfade", 0.8),
        ph("L_DSCF9402", 7, "prayer_wheel", 1.0, "forward", "BODNATH"),
        ph("L_DSCF9394", 6),
        ph("L_DSCF9397", 6, "prayer_wheel", 0.9),
        P(SideBySide("L_DSCF9362", "L_DSCF9360", "L_DSCF9363"), 8, "crossfade", 0.5),
        ph("L_DSCF9431", 7, "prayer_wheel", 1.0, "right", "PASHUPATINATH"),
        ph("L_DSCF9410", 6),
        ph("L_DSCF9421", 6, "crossfade", 0.6),
        ph("L_DSCF9448", 6, "prayer_wheel", 0.9, "forward", "PATAN"),
        ph("L_DSCF9455", 6, "crossfade", 0.6, "back"),
        ph("L_DSCF9466", 7),
    ]
    C = [
        P(Sequence("flags"), 9, "crossfade", 0.9),
        ph("L_DSCF9406", 5, "prayer_wheel", 1.0),
        P(TallScan("L_DSCF9099"), 6, "rise", 0.7),
        ph("L_DSCF9081", 5, "crossfade", 0.8),
        ph("L_DSCF8938", 5, "prayer_wheel", 1.0),
        ph("L_DSCF9094", 5, "crossfade", 0.8, "right"),
        ph("L_DSCF9326", 6, "crossfade", 0.7),
        P(Sequence("door"), 19, "crossfade", 0.8),
        ph("L_DSCF9155", 8, "crossfade", 1.2, "rise"),
        P(Wide("L_DSCF9182"), 9, "crossfade", 0.8),
        ph("L_DSCF9186", 6, "crossfade", 0.8),
        ph("L_DSCF9382", 9, "crossfade", 1.2, "back"),
    ]
    return [Chapter("temple", "NP6b", 1, A, 1.4), Chapter("faces", "NP5a", 1, B, 1.6, 0.2), Chapter("door", "NP6b", 62, C, 3.0, 0.3)]
