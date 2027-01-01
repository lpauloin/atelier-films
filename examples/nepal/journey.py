"""journey.py: a single journey, a single camera. Each place is a giant photo standing at the edge of the trail: we enter it, move from photo to photo, come out at the same spot and set off again.
The thread: the mountain (we see it) -> the city (the gate opens onto it) -> the trail -> the mist (it hides) -> dawn (there it is) -> the way back -> the city -> its true size."""

import os

os.environ.setdefault("ATELIER_REGION", "annapurna")  # the region of this journey: examples/regions/annapurna, copied into data/
import colours
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *
from atelier.core.transitions import Through, Neighbor
from atelier.terrain.flight import Flight
from atelier.terrain.scroll import Scroll, Align
from atelier.core.gags import Jumps, Bridge
from mountain import counter, towers


def flight(n, T, **k):
    return P(Flight("V_" + n, **k), T)


def ph(n, T, tr="cut", dt=1.8, direction="forward", l=None, **k):
    return P(View(n, direction, **k), T, tr, dt, over=place(*l) if l else None)


def tv(f=1.0):
    return Through(f)


def d(s, f):
    return Neighbor(s, f)


WALL = """L_DSCF8748 L_DSCF8706 L_DSCF9377 L_DSCF9399 L_DSCF9405 L_DSCF9417
L_DSCF8726 L_DSCF9446 L_DSCF9459 L_DSCF9376 L_DSCF9475 L_DSCF9429
L_DSCF9366 L_DSCF9438 L_DSCF8753 L_DSCF9398 L_DSCF9365 L_DSCF9387
L_DSCF9408 L_DSCF9441 L_DSCF9454 L_DSCF9443 L_DSCF9420 L_DSCF9379
L_DSCF9458 L_DSCF8751 L_DSCF9485 L_DSCF9445 L_DSCF8766 L_DSCF9395
L_DSCF9439 S_P1070674 L_DSCF9433 L_DSCF9460 L_DSCF9471 L_DSCF9382""".split()


def film():
    A = [flight("town", 38, text=counter)]
    K1 = [
        ph("L_DSCF8744", 7),
        ph("L_DSCF9371", 6, d("down", "town")),
        ph("L_DSCF8712", 7, d("right", "town")),
        ph("L_DSCF8731", 7, d("right", "town"), l=("SWAYAMBHUNATH",)),
        P(Scroll("R_climb"), 13),
        ph("L_DSCF8752", 6, direction="rise"),
        ph("L_DSCF8738", 6, d("up", "town")),
        ph("L_DSCF8714", 6, tv()),
        P(Scroll("R_town"), 12),
        ph("L_DSCF8760", 6),
        ph("L_DSCF8762", 6, d("right", "town"), cy=0.6),
        ph("L_DSCF8767", 6, tv()),
        ph("L_DSCF8755", 7, d("up", "town"), direction="rise"),
        ph("L_DSCF9326", 6, d("down", "town")),
        P(Scroll("R_door"), 14),
    ]
    B = [
        flight("bus1", 22),
        ph("L_DSCF8784", 7),
        ph("S_P1070022", 7, tv()),
        ph("S_P1070037", 7, d("right", "bus1")),
        flight("bus2", 22),
        ph("L_DSCF8806", 8),
        ph("S_P1070052", 7, tv()),
        ph("S_P1070080", 7, d("right", "camp")),
        ph("L_DSCF8849", 7, tv()),
        P(Bridge("L_DSCF8942"), 15),
        ph("L_DSCF8847", 7),
        flight("landrukb", 20),
        ph("L_DSCF8897", 8, Align(), 1.8, "back", ("LANDRUK", "1 648 m")),
        ph("L_DSCF8872", 7, tv(), direction="right"),
        ph("L_DSCF8882", 7, tv()),
        ph("L_DSCF8893", 8, d("right", "landruk")),
        ph("S_P1070105", 7, tv()),
        ph("L_DSCF8919", 7, d("left", "landruk")),
        flight("chhomrongb", 19),
        ph("L_DSCF8971", 7),
        ph("S_P1070243", 8, tv()),
        ph("S_P1070221", 8, d("down", "chhomrong"), l=("JHINU",)),
        ph("L_DSCF8938", 7, d("right", "chhomrong")),
        ph("L_DSCF8973", 7, d("up", "chhomrong"), direction="rise"),
        ph("L_DSCF8975", 8, tv()),
    ]
    C = [
        flight("himalayab", 10),
        ph("L_DSCF9051", 4),
        ph("L_DSCF9011", 4, tv(), 2.0),
        ph("L_DSCF9047", 4, d("right", "himalaya"), 2.0),
        ph("L_DSCF9067", 4, tv(), 2.0),
        ph("L_DSCF9064", 4, tv(), 2.0, "right"),
        ph("L_DSCF9080", 4, tv(), 2.0, l=("DEURALI", "3 178 m")),
        ph("L_DSCF9094", 4, tv(), 2.0, "left"),
        ph("L_DSCF9124", 4, d("right", "himalaya"), 2.0),
        flight("abcb", 10),
        ph("L_DSCF9140", 4),
        P(Jumps(("L_DSCF9141", "L_DSCF9144", "L_DSCF9147"), "L_DSCF9185"), 7),
        ph("S_P1070346", 3),
        ph("S_P1070344", 5, tv(), 2.0, cy=0.38, strength=0.4),
    ]
    M = [
        ph("L_DSCF9151", 7, tv(), 2.0, "right"),
        ph("L_DSCF9155", 6, tv(), 2.0),
        P(Sequence("rock_wall"), 10, Align(), 2.0),
        P(Wide("L_DSCF9170"), 9, d("right", "wall"), 1.8),
        ph("L_DSCF9160", 6, tv()),
        ph("L_DSCF9180", 6, d("right", "wall"), direction="back"),
        ph("L_DSCF9159", 6, tv()),
        ph("L_DSCF9185", 6, d("up", "wall"), direction="rise"),
        ph("L_DSCF9190", 6, tv()),
        ph("L_DSCF9192", 6, tv()),
    ]
    F = [
        ph("L_DSCF9197", 7, d("left", "wall")),
        ph("L_DSCF9217", 7, d("down", "wall")),
        ph("L_DSCF9218", 7, d("left", "descent")),
        ph("L_DSCF9228", 6, tv(), direction="rise"),
        ph("L_DSCF9249", 7, tv()),
        ph("L_DSCF9251", 7, d("left", "descent"), direction="right"),
        flight("ghandrukb", 16),
        ph("L_DSCF9295", 7),
        ph("L_DSCF9263", 7, d("down", "ghandruk")),
        ph("L_DSCF9287", 7, tv()),
        ph("S_P1070539", 7, d("left", "ghandruk")),
        ph("S_P1070565", 7, tv()),
        ph("L_DSCF9307", 6, d("left", "ghandruk"), direction="right"),
        ph("L_DSCF9311", 7, tv()),
        flight("pokharab", 15),
        ph("L_DSCF9346", 7),
        ph("L_DSCF9333", 7, d("left", "lake")),
        ph("S_P1070629", 7, d("left", "lake")),
        ph("L_DSCF9341", 7, tv(), direction="right"),
    ]
    K2 = [
        flight("town2b", 15),
        ph("L_DSCF9402", 7, l=("BODNATH",)),
        ph("L_DSCF9394", 6, tv()),
        ph("L_DSCF9403", 6, d("up", "temples"), direction="rise"),
        ph("L_DSCF9397", 6, tv()),
        P(Scroll("R_wheel2"), 12),
        ph("L_DSCF9431", 7, direction="right", l=("PASHUPATINATH",)),
        ph("L_DSCF9410", 6, d("right", "temples")),
        ph("L_DSCF9421", 6, tv()),
        ph("L_DSCF9372", 7, d("right", "temples"), l=("DURBAR SQUARE",)),
        ph("L_DSCF9370", 6, tv()),
        ph("L_DSCF9444", 7, d("right", "temples"), l=("PATAN",)),
        ph("L_DSCF9448", 6, tv()),
        ph("S_P1070668", 7, d("right", "temples")),
        ph("S_P1070693", 6, tv()),
        P(Scroll("R_wheel1"), 12),
        ph("S_P1070650", 7),
        P(Wall(WALL, 6, 16, 35), 17, d("up", "temples"), 1.8),
    ]
    G = [flight("end", 29, text=lambda o, t: towers(o, t - 42 / 30))]
    for c, k in ((K1, 1), (B, 2), (M, 1), (F, 1), (K2, 1)):  # enough time to look at each photo between two transitions
        for p in c:
            p.beats += k if isinstance(p.view, (View, Wide)) else 0
    return [
        Chapter("mountain", "NP1a", 0, A),
        Chapter("town", "NP6b", 2, K1, crossfade=4.5),
        Chapter("trail", "NP2a", 2, B, crossfade=4.0),
        Chapter("mist", "NP3a", 2, C, crossfade=5.0),
        Chapter("wall", "NP1b", 36, M, crossfade=5.0),
        Chapter("return", "NP7a", 2, F, crossfade=4.5),
        Chapter("temples", "NP6a", 2, K2, crossfade=4.0),
        Chapter("towers", "NP1a", 53, G, 3.0, crossfade=5.0),
    ]
