"""story.py: Colombia, September 2013. An expedition among friends, no narration: only the place names.
The stars: nature, the animals, the people of the Sierra. The laughs: the gang. Music: later (silent rhythm at 100 bpm)."""

import json
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes import bright
from atelier.themes.bright import *
from atelier.core import photos
from atelier.maps import light_map

bright.LEAF = "IMG_1555"
R = json.load(open(project.D + "/work/rhythm.json"))
STEP = [0.6]
M = sorted(R)[0]


def n_(x):
    return next(k for k in photos.FILES if k.endswith(f"_{x}") and not k.startswith("MVI"))  # IMG_, or STA_/STB_ (photos used for stitching)


def pl(x, T=6, tr="cut", dt=0.6, **k):
    """photo: full screen when it is landscape, shown as a print when it is portrait"""
    n = n_(x)
    return P(Prints(n, **{a: b for a, b in k.items() if a in ("place", "said", "top", "background")}) if bright.upright(n) else FullFrame(n, **k), T, tr, dt)


def pg(x, T=8, tr="crossfade", dt=0.8, **k):
    return P(FullFrame(n_(x), z=(1.0, 1.02), **k), T, tr, dt)  # full frame even when the photo is portrait: for the portraits of the local people


def ti(xs, T=8, tr="cut", dt=0.6, **k):
    return P(Prints([n_(x) for x in xs], step=STEP[0], **k), T, tr, dt)


def vi(x, start, T, tr="cut", dt=0.6, speed=1.0, gain=0.0, **k):
    return P(Film(f"MVI_{x}", start, round(T * STEP[0] * speed + 1.4, 1), speed, **k), T, tr, dt)  # silent videos: no sound effects wanted on this film


def le(word, x, subtitle="", T=10, tr="leaves", dt=1.1, **k):
    return [
        P(Letters(word, n_(x), subtitle, **k), T, tr, dt),
        P(FullFrame(n_(x), anchor=(0.54, 0.5), z=(1.03, 1.08)), 3, "crossfade", 0.8),
    ]  # the title ends on the photo at (.54, .5, 1.03): the next shot starts from there


YELLOW, BLUE, RED = effects.YELLOW, effects.BLUE, effects.RED
GREEN = (70, 130, 40)
SAND = (150, 205, 235)
OCHRE = (40, 120, 215)

STAGES = [
    ("Bogotá", (4.71, -74.07)),
    ("Salento", (4.64, -75.57), "IMG_1677"),
    ("Otún Quimbaya", (4.73, -75.58), "IMG_1865"),
    ("Santa Marta", (11.24, -74.20), "plane", True),
    ("la Cité perdue", (11.04, -73.93), "IMG_1886"),
    ("Tayrona", (11.31, -73.92), "IMG_1886"),
    ("Cartagena", (10.39, -75.51), "IMG_1865"),
]
LABELS = [
    ("COLOMBIE", (6.6, -73.4)),
    ("mer des Caraïbes", (12.6, -76.8), "sea"),
    ("océan Pacifique", (5.4, -80.2), "sea"),
    ("les Andes", (3.3, -75.2)),
    ("Sierra Nevada", (10.3, -73.55)),
]
DECOR = [
    ("church", (5.5, -73.35), 0.085, 0),
    ("palm", (5.25, -75.85), 0.10, 1),
    ("coffee", (4.15, -75.95), 0.07, 1),
    ("toucan", (5.75, -74.85), 0.075, 2),  # drawings generated with Gemini (AI), in the palette of the map: (name, (lat, lon), size, stage at which it pops up)
    ("terraces", (10.6, -73.25), 0.075, 4),
    ("hammock", (11.72, -73.75), 0.08, 5),
    ("sailboat", (12.0, -75.0), 0.07, 5),
    ("tower", (10.85, -76.25), 0.085, 6),
]
RELIEF = [
    ([(1.0, -77.6), (2.5, -76.9), (4.0, -76.4), (5.5, -76.05), (7.0, -76.1), (7.8, -76.0)], 0.62, 0.30),  # Western cordillera
    ([(1.2, -77.0), (2.3, -76.3), (3.5, -75.9), (4.8, -75.4), (6.0, -75.3), (7.3, -75.2), (8.0, -74.9)], 0.95, 0.34),  # Central cordillera
    (
        [(1.5, -76.2), (2.8, -75.0), (4.0, -74.2), (5.2, -73.6), (6.4, -72.9), (7.3, -72.6), (8.6, -73.0), (10.0, -73.0), (10.8, -72.8)],
        0.85,
        0.42,
    ),  # Eastern cordillera, then Perijá
    ([(7.3, -72.6), (8.5, -71.2), (9.5, -70.2)], 0.8, 0.35),
    ([(1.0, -77.5), (-1.0, -78.5), (-3.0, -79.0)], 0.9, 0.5),  # Mérida; Andes of Ecuador
    ([(8.4, -82.5), (8.6, -80.8), (9.1, -79.3), (8.6, -77.8)], 0.4, 0.22),  # Panama
    ([(10.83, -73.7), (10.9, -73.45)], 1.25, 0.26),
]  # Sierra Nevada de Santa Marta


def bu(xs, T=2, tr="flash", dt=0.3):
    return [
        P(FullFrame(n_(x), z=(1.09, 1.0)), T, tr if i == 0 else "flash", dt if i == 0 else 0.3) for i, x in enumerate(xs)
    ]  # burst: one photo per strong beat


def co(x, T=6, tr="cut", dt=0.5, **k):
    return P(Punch(n_(x), **k), T, tr, dt)  # push-in in steps


def mo(xs, g=None, T=7, tr="cut", dt=0.5, **k):
    return P(Mosaic([n_(x) for x in xs], g, every=1, **k), T, tr, dt)  # split screen


def fs(xs, T=12, tr="cut", dt=0.5, **k):
    return P(Filmstrip([n_(x) for x in xs], **k), T, tr, dt)  # film strip


def sc(xs, T=10, tr="cut", dt=0.5, **k):
    return P(Scatter([n_(x) for x in xs], every=1, **k), T, tr, dt)  # prints thrown on the table


def film():
    C = []
    # Opening follow-spot: on a photo that shows only the men
    C.append(
        Chapter(
            "Opening",
            M,
            0,
            [
                P(Letters("COLOMBIE", n_(1705), "septembre 2013"), 12, "crossfade", 1.0),
                P(FullFrame(n_(1705), anchor=(0.54, 0.5), z=(1.03, 1.07)), 3, "crossfade", 0.8),
                P(Sequence("takeoff"), 17, "zoom", 0.6),
                P(FullFrame(n_(1701), z=(1.0, 1.05)), 3),  # Blender: the camera rushes down a corridor of prints and lands on the valley
                P(FollowSpot(n_(1896)), 8, "iris", 0.7),
                P(light_map.LightMap(STAGES, "Le voyage", labels=LABELS, relief=RELIEF, decor=DECOR, paper=True, max_zoom=6.5), 30, "crossfade", 1.0),
            ],
        )
    )
    C.append(
        Chapter(
            "Bogota",
            M,
            0,
            [
                *le("BOGOTÁ", 1437, "", bands=(RED, BLUE)),
                mo([1440, 1435, 1431], "3c", 6, "slide"),
                *bu([1462, 1449], 3),
                pl(1489, 3, "iris", 0.6),
                vi(1493, 44, 6, "crossfade", 0.4, gain=-4.0),
                pl(1490, 3, "zoom", 0.5),
                pl(1421, 4, "laid_print", 0.6),
            ],
        )
    )
    C.append(
        Chapter(
            "Garden",
            M,
            0,
            [
                *le("JARDIN", 1558, "le jardin botanique du Quindío", background=GREEN, bands=(YELLOW, RED)),
                mo([1555, 1561, 1576], "3c", 6, "rise"),
                mo([1626, 1622, 1625], "3c", 6, "slide-"),
                *bu([1631, 1634, 1573, 1605], 2, "zoom", 0.5),
                ti([1583], 4, "laid_print", 0.6),
            ],
        )
    )
    C.append(
        Chapter(
            "Coffee",
            M,
            0,
            [
                *le("SALENTO", 1644, "", background=OCHRE, bands=(BLUE, YELLOW)),
                *bu([1647, 1645, 1650]),
                co(1649, 6, "zoom"),
                mo([1652, 1651, 1661], "3c", 6, "rise-"),
                pl(1677, 4, "slide"),
                *bu([1679, 1680], 3, "rise", 0.5),
            ],
        )
    )
    C.append(
        Chapter(
            "Cocora",
            M,
            0,
            [
                *le("COCORA", 1707, "la vallée des palmiers de cire", background=YELLOW, bands=(GREEN, BLUE)),
                P(Pano("pano_cocora.jpg", x=(0.15, 0.9), ref="IMG_1705"), 7, "crossfade", 0.6),
                mo([1708, 1716, 1706, 1720], "4c", 7, "slide"),
                pl(1714, 4, "zoom"),
                pl(1698, 4, "slide"),
                pl(1699, 3),
                P(OutOfFrame(n_(1725), background=GREEN), 5, "leaves", 1.0),
                pl(1713, 3, "slide-"),
                co(1738, 6, "laid_print", 0.6),
                *bu([1736, 1737], 2, "rise"),
                pl(1741, 5, "luma", 0.8),
            ],
        )
    )
    C.append(
        Chapter(
            "Forest",
            M,
            0,
            [
                *le("FORÊT", 1774, "", background=GREEN, bands=(YELLOW, OCHRE)),
                pl(1763, 4),
                mo([1759, 1776], "2", 5, "bands", 0.7),
                pl(1783, 3, "zoom"),
                fs([1855, 1850, 1842, 1845, 1846, 1847], 12, "rise"),
                pl(1865, 4, "leaves", 1.0),
                vi(1869, 6, 7, "iris", 0.6, speed=2.0, gain=-6.0),
                pl(1876, 4, "slide"),
            ],
        )
    )
    C.append(
        Chapter(
            "Sierra",
            M,
            0,
            [
                *le("SIERRA", 1909, "", background=BLUE, bands=(GREEN, YELLOW)),
                pl(1880, 3, anchor=(0.36, 0.52), z=(1.22, 1.28)),
                pl(1885, 4, "slide"),
                *bu([1886, 1889]),
                pl(1890, 4, "zoom"),
                sc([1898, 1906, 1913, 1935, 1939], 10, "laid_print", 0.6),
                pl(2002, 3, "rise"),
                vi(2048, 2, 8, "slide", speed=1.4, gain=-4.0),
                mo([2009, 2013], "2", 5, "bands", 0.7),
            ],
        )
    )
    C.append(
        Chapter(
            "Guardians",
            M,
            0,
            [
                # the people who live here: no title, no effect on them; straight cuts, each one shown whole, alternating portrait, landscape and gesture
                pl(1999, 5, "luma", 0.8),
                pl(2000, 4),
                pg(1964, 5, "cut"),
                pl(1966, 5),
                pl(1981, 4),
                pl(1986, 3),
                pg(1985, 5, "cut"),
                pl(1977, 5),
                pl(2022, 5, "luma", 0.8),
                pg(1987, 5, "cut"),
                pl(2016, 3),
                pg(1994, 5, "cut"),
                pl(1969, 4),
            ],
        )
    )
    C.append(
        Chapter(
            "LostCity",
            M,
            0,
            [
                *le("TEYUNA", 2094, "la Cité perdue", background=GREEN, bands=(OCHRE, YELLOW)),
                mo([2057, 2087, 2032], "3c", 7, "rise"),
                *bu([2090, 2108, 2121], 2, "zoom"),
                pl(2124, 5),
                pl(2127, 3),
                vi(2068, 14, 7, "cut", gain=12.0),
                pl(2119, 3),
                pl(2128, 3),
            ],
        )
    )
    C.append(
        Chapter(
            "Tayrona",
            M,
            0,
            [
                *le("TAYRONA", 2181, "", background=SAND, bands=(BLUE, YELLOW)),
                pl(2140, 4),
                ti([2096], 4, "laid_print", 0.6),
                fs([2179, 2180, 2178, 2164, 2165, 2155], 12, "slide"),
                ti([2163], 4, "laid_print", 0.6),
                pl(2192, 4, "zoom"),
                pl(2166, 4, "slide-"),
                co(2154, 6, "iris", 0.6),
            ],
        )
    )
    C.append(
        Chapter(
            "Cartagena",
            M,
            0,
            [
                *le("CARTAGENA", 2217, "", background=OCHRE, bands=(YELLOW, RED)),
                mo([2216, 2252, 2246, 2254], "4", 7, "bands", 0.7),
                pl(2251, 3, "slide"),
                mo([2206, 2255, 2268], "3c", 6, "rise"),
                pl(2272, 3, "slide-"),
                co(2264, 6, "zoom"),
                pl(1785, 6, "crossfade", 0.8),
                P(Sequence("return"), 15, "zoom", 0.6),
                P(FullFrame(n_(1882), z=(1.0, 1.08)), 8),
            ],
            end=3.0,
        )
    )
    # one piece of music per large block, played straight through; no more pan flute (dropped after review): only "Les Copains" until the cumbia and the salsa are ready
    B = [("CO3a", 4), ("CO2a", 2), ("CO3b", 3), ("CO4a", 2)]
    G = []
    i = 0  # the whistled song (Les Copains) in small doses, never as the opening
    for m, n in B:
        pp = [p for c in C[i : i + n] for p in c.shots]
        i += n
        for p in pp:
            if hasattr(p.view, "step"):
                p.view.step = 60 / R[m]["bpm"]
        G.append(Chapter(m + str(i), m, 0, pp, end=3.0))
    return G
