"""nepal.py: the complete film. The scale model opens, the flyover goes on; Kathmandu is the temple, its gate opens onto the mountain; the trek, the mist, the wall at dawn, the way back, Kathmandu again, and the Eiffel towers."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *
from mountain import counter, towers

GOLD = (120, 205, 255)


def ph(n, T, tr="cut", dt=0.5, direction="forward", l=None, **k):
    return P(View(n, direction, **k), T, tr, dt, over=place(*l) if l else None)


def seq(n, T, tr="crossfade", dt=0.8, **k):
    return P(Sequence(n, **k), T, tr, dt)


def tall(n, T, tr="rise", dt=0.7, l=None):
    return P(TallScan(n), T, tr, dt, over=place(*l) if l else None)


def title(o, t):
    return lay(o.copy(), "KATMANDOU", 0.5, 0.72, 0.15, GOLD, smooth((t - 1.4) / 1.1) * smooth((6.4 - t) / 0.9), "c", CIN) if 1.4 < t < 6.4 else o


def kt(n):
    return (n, None, CIN, GOLD)


WALL = """L_DSCF8748 L_DSCF9371 L_DSCF9377 L_DSCF9399 L_DSCF9405 L_DSCF9417 L_DSCF8726
L_DSCF9446 L_DSCF9459 L_DSCF9376 L_DSCF9475 L_DSCF9429 L_DSCF9366 L_DSCF9438
L_DSCF8753 L_DSCF9398 L_DSCF9365 L_DSCF9387 L_DSCF9441 L_DSCF9454 L_DSCF9408
L_DSCF9443 L_DSCF9420 L_DSCF9379 L_DSCF9458 L_DSCF8751 L_DSCF9485 L_DSCF9445
L_DSCF8766 L_DSCF9395 L_DSCF9439 S_P1070674 L_DSCF9433 L_DSCF9460 L_DSCF9471 L_DSCF9382""".split()


def film():
    A = [seq("opening", 34, "cut", text=counter)]
    K1 = [
        seq("arrival", 15, "cloud", 2.0, text=title),
        ph("L_DSCF8708", 5, "prayer_wheel", 1.0),
        ph("L_DSCF8706", 5),
        ph("L_DSCF8712", 6, "prayer_wheel", 0.9),
        ph("L_DSCF8731", 6, "crossfade", 0.6, "forward", kt("SWAYAMBHUNATH")),
        ph("L_DSCF8720", 5, "prayer_wheel", 0.9, "rise"),
        ph("L_DSCF8714", 5),
        tall("L_DSCF8773", 7),
        ph("L_DSCF8752", 5, "prayer_wheel", 0.9, "rise"),
        ph("L_DSCF8738", 5),
        seq("town", 12),
        ph("L_DSCF8760", 5, "prayer_wheel", 0.9, "back"),
        ph("L_DSCF8762", 5, cy=0.6),
        ph("L_DSCF8777", 5, "prayer_wheel", 0.9, cy=0.0),
        ph("L_DSCF8767", 6),
        P(SideBySide("L_DSCF8755", "L_DSCF8733", "L_DSCF8727"), 7, "crossfade", 0.5),
        P(Wide("L_DSCF8744"), 8, "prayer_wheel", 1.0),
        seq("climb", 12),
        ph("L_DSCF9326", 5, "crossfade", 0.6),
        seq("door", 18),
    ]
    B = [
        ph("L_DSCF8784", 8, "cloud", 1.6, "right"),
        ph("S_P1070037", 7),
        ph("S_P1070052", 7),
        ph("S_P1070080", 7),
        ph("S_P1070071", 7, "slide", 0.5),
        ph("L_DSCF8806", 8, "cloud", 1.4, "forward", ("AUSTRALIAN CAMP", "2 055 m")),
        ph("L_DSCF8849", 7),
        ph("L_DSCF8847", 7, "slide", 0.5),
        ph("L_DSCF8862", 7, "crossfade", 0.6, "left"),
        seq("south", 17, "cloud", 1.4),
        ph("L_DSCF8897", 8, "crossfade", 1.0, "back", ("LANDRUK", "1 648 m")),
        ph("L_DSCF8872", 7, "cut", 0.5, "right"),
        ph("L_DSCF8882", 7),
        ph("L_DSCF8893", 7),
        ph("S_P1070105", 7),
        ph("L_DSCF8919", 7, "zoom", 0.6),
        ph("L_DSCF8938", 7),
        ph("S_P1070221", 7, "cut", 0.5, "back", ("JHINU",)),
        tall("L_DSCF8920", 9),
        ph("L_DSCF8949", 7, "crossfade", 0.6),
        ph("L_DSCF8971", 8, "crossfade", 0.8, "forward", ("CHHOMRONG", "2 197 m")),
        ph("S_P1070243", 7),
        ph("L_DSCF8973", 7, "cut", 0.5, "rise"),
        ph("L_DSCF8975", 8),
    ]
    C = [
        ph("L_DSCF8993", 4, "cloud", 1.6),
        ph("L_DSCF9001", 4, "crossfade", 0.8),
        ph("L_DSCF9011", 4),
        ph("S_P1070263", 4),
        seq("gorge", 9, "cloud", 1.6),
        ph("L_DSCF9051", 4, "cloud", 1.4, "forward", ("HIMALAYA", "2 842 m", DIN, (255, 255, 255), "r")),
        ph("L_DSCF9064", 4, "crossfade", 1.0, "right"),
        ph("L_DSCF9047", 4),
        ph("L_DSCF9067", 4),
        ph("L_DSCF9080", 4, "cloud", 1.4, "forward", ("DEURALI", "3 178 m")),
        ph("L_DSCF9081", 4),
        ph("L_DSCF9094", 4, "crossfade", 1.0, "left"),
        ph("L_DSCF9115", 4, "crossfade", 0.8),
        ph("L_DSCF9124", 4),
        ph("L_DSCF9137", 4),
        ph("L_DSCF9140", 4, "cloud", 1.6),
        P(SideBySide("L_DSCF9141", "L_DSCF9144", "L_DSCF9147"), 5, "crossfade", 0.6),
        ph("S_P1070344", 5, cy=0.38, strength=0.4),
    ]
    E = [
        ph("L_DSCF9151", 7, "cloud", 2.2, "right", ("CAMP DE BASE", "4 130 m")),
        seq("rock_wall", 10, "cloud", 1.6),
        P(Wide("L_DSCF9170"), 8, "crossfade", 0.8),
        ph("L_DSCF9160", 5),
        ph("L_DSCF9180", 5, "cut", 0.5, "back"),
        ph("L_DSCF9159", 5),
        ph("L_DSCF9185", 5, "crossfade", 0.7, "rise"),
        ph("L_DSCF9190", 5),
        ph("L_DSCF9192", 6),
    ]
    F = [
        seq("end", 19, "cloud", 1.6),
        ph("L_DSCF9197", 6),
        ph("L_DSCF9200", 6, "crossfade", 0.6),
        ph("L_DSCF9217", 6),
        ph("L_DSCF9218", 6, "slide", 0.5),
        ph("L_DSCF9228", 6, "crossfade", 0.7, "rise"),
        ph("L_DSCF9244", 6),
        ph("L_DSCF9249", 6),
        ph("L_DSCF9251", 6, "cut", 0.5, "right"),
        ph("L_DSCF9263", 6, "rise", 0.6),
        ph("L_DSCF9272", 6, "crossfade", 0.6),
        ph("S_P1070481", 6, cy=0.0),
        ph("L_DSCF9287", 6),
        ph("L_DSCF9295", 6, "crossfade", 0.7, "forward", ("GHANDRUK", "2 022 m")),
        ph("S_P1070539", 6),
        ph("L_DSCF9275", 6),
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
    K2 = [
        seq("wheel2", 12, "cloud", 1.6),
        P(SideBySide("L_DSCF9362", "L_DSCF9360", "L_DSCF9363"), 7, "crossfade", 0.5),
        ph("L_DSCF9402", 6, "prayer_wheel", 1.0, "forward", kt("BODNATH")),
        ph("L_DSCF9394", 5),
        tall("L_DSCF9392", 7),
        ph("L_DSCF9403", 5, "prayer_wheel", 0.9, "rise"),
        ph("L_DSCF9397", 5),
        ph("S_P1070668", 5, "prayer_wheel", 0.9),
        ph("L_DSCF9431", 6, "prayer_wheel", 1.0, "right", kt("PASHUPATINATH")),
        ph("L_DSCF9422", 5),
        ph("L_DSCF9410", 5, "prayer_wheel", 0.9),
        ph("L_DSCF9421", 5),
        ph("L_DSCF9372", 6, "prayer_wheel", 1.0, "forward", kt("DURBAR SQUARE")),
        ph("L_DSCF9370", 5),
        ph("L_DSCF9378", 5, "prayer_wheel", 0.9),
        P(SideBySide("L_DSCF9437", "S_IMG_1886", "L_DSCF9457"), 7, "crossfade", 0.5),
        ph("L_DSCF9444", 6, "prayer_wheel", 1.0, "forward", kt("PATAN")),
        ph("L_DSCF9448", 5),
        ph("S_P1070693", 5),
        ph("L_DSCF9455", 5, "prayer_wheel", 0.9, "back"),
        ph("L_DSCF9466", 5),
        ph("L_DSCF9468", 5, "prayer_wheel", 0.9),
        P(Wall(WALL, 6, 16, 35), 17, "crossfade", 0.8),
        seq("wheel1", 12),
        ph("S_P1070650", 6, "prayer_wheel", 0.9),
        seq("flags", 9),
        ph("L_DSCF9406", 6, "rise", 0.7, "rise"),
    ]
    G = [seq("towers", 25, "cloud", 2.0, text=towers)]
    return [
        Chapter("opening", "NP1a", 0, A, 1.2),
        Chapter("kathmandu", "NP6b", 1, K1, 1.6, 0.3),
        Chapter("road", "NP2a", 2, B, 1.2),
        Chapter("mist", "NP3a", 2, C, 2.0, 0.6),
        Chapter("wall", "NP1b", 38, E, 1.4, 0.3),
        Chapter("return", "NP7a", 1, F, 1.6, 0.2),
        Chapter("temples", "NP6a", 1, K2, 1.6, 0.3),
        Chapter("towers", "NP1a", 56, G, 2.5, 0.2),
    ]
