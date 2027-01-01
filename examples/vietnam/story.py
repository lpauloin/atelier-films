"""story.py: Vietnam, May 2024, final film: the best of the three trial versions (25 Dec 2026).
Thread: the pop-up book. At each stage: embroidered map or pop-up page, dive into the photo, photos held 3 to 5 s, ONE gag only. Three transitions: fold (page fold), sew (map stitching), crossfade. No theatre, no flickering.
Durations are given in seconds and rounded to the nearest even number of beats; numbers = the photo selection (Vietnam-NNN), f6213 = DSCF6213."""

import json, math, os
from atelier import project
from atelier.core import photos
from atelier.core import engine
from atelier.core.montage import P, Chapter
from atelier.themes import lacquer_silk as a
from atelier.themes import painted_poster as b
from atelier.themes import popup_paper as c
from atelier.themes.popup_paper import Print, Herbarium, Waving, place_label
from map_vn import SOUTH
from scenes import END, DURATIONS, name as _name

R = json.load(open(project.D + "/work/rhythm.json"))
M = ["VN13a"]
JAZZ = ["DSCF6610", "DSCF6607", "DSCF6608", "DSCF6609"]
photos.FILES["nas237"] = "../nas/Vietnam selection/Vietnam-237.jpg"
b.ADJUSTMENTS.update({n: (0.86, 0.86, (1.42, 1.10, 0.92)) for n in JAZZ})
b.ANCHORS.update({"MOI_20240521_111417": (0.5, 0.487), "MOI_20240518_090423": (0.5, 0.425)})
HEADS = [
    ((900 + x / 0.42) / 6240, (1500 + y / 0.42) / 4160, 0.135)
    for x, y in (
        (178, 105),
        (385, 175),
        (547, 145),
        (727, 90),
        (1390, 95),
        (1527, 150),
        (237, 440),
        (512, 340),
        (692, 335),
        (865, 330),
        (1050, 355),
        (1203, 335),
        (1382, 335),
        (1642, 325),
        (1800, 375),
    )
]
EXT = [
    (0.145, 0.155),
    (0.165, 0.137),
    (0.2, 0.132),
    (0.86, 0.177),
    (0.895, 0.186),
    (0.912, 0.212),
    (0.855, 0.70),
    (0.832, 0.855),
    (0.81, 0.878),
    (0.20, 0.895),
    (0.155, 0.885),
    (0.137, 0.86),
    (0.140, 0.6),
]
HOLE = [(0.21, 0.19), (0.75, 0.225), (0.70, 0.38), (0.83, 0.42), (0.80, 0.72), (0.72, 0.78), (0.43, 0.77), (0.42, 0.66), (0.25, 0.645), (0.20, 0.67)]
CORNERS = ((0.140, 0.127), (0.917, 0.182), (0.829, 0.886), (0.137, 0.898))
Z1 = [
    ([(0, 0.11), (0.93, 0.04), (0.965, 0.1), (1, 0.95), (1, 1), (0.16, 1), (0, 0.2)], 255),
    ([(0.09, 0.17), (0.72, 0.125), (0.76, 0.2), (0.76, 0.35), (0.9, 0.42), (0.96, 0.75), (0.88, 0.85), (0.55, 0.87), (0.50, 0.73), (0.3, 0.74), (0.2, 0.8)], 0),
]
Z2 = [
    ([(0, 0.06), (0.85, 0), (1, 0), (1, 1), (0.17, 1), (0, 0.3)], 255),
    ([(0.09, 0.125), (0.8, 0.05), (0.8, 0.2), (0.92, 0.37), (1, 0.36), (1, 0.82), (0.62, 0.88), (0.58, 0.73), (0.3, 0.74), (0.22, 0.80)], 0),
]


def name(x):
    return "DSCF" + x[1:] if x[0] == "f" and x[1:].isdigit() else _name(x)


def mus(m):
    M[0] = m
    return m


def step():
    return 60 / R[M[0]]["bpm"]


def T(s, pair=2):
    return max(pair, pair * round(s / step() / pair))  # seconds -> beats


def TT(s):
    return math.ceil(s / step() - 0.15)  # at least this duration (3D scenes)


DIRECTIONS = [0]
BRISK = 0.82  # photos shortened after review: 3 s, 4 s at most for groups


def TP(s):
    return T(min(4.1, max(2.9, s * BRISK)), 1 if step() > 0.6 else 2)


def ph(x, s=4.0, tr="cut", dt=0.6, z=None, **k):
    """full-frame photo; we move in, then pull back, gently; place = (Vietnamese, French)"""
    DIRECTIONS[0] += 1
    z = z or ((1.003, 1.055) if DIRECTIONS[0] % 2 else (1.055, 1.003))
    return P(Print(name(x), z, **k), TP(s), tr, dt)


def he(xs, s=6.0, tr="cut", dt=0.6, **k):
    return P(Herbarium([name(x) for x in xs], **k), T(max(3.2 if len(xs) == 1 else 0, s * 0.8)), tr, dt)  # whole portrait photos, on the page of the book


class Page(c.Sequence):
    """pop-up page; in 4K, the frames from visuals/<name>_4k, never an upscale"""

    def image(s, t, d, W, H, under=None):
        if W > 1920 and not s.name.endswith("_4k"):
            assert c._nb(s.name + "_4k") == c._nb(s.name), s.name
            q = Page(s.name + "_4k", s.end)
            return q.image(t, d, W, H)
        return super().image(t, d, W, H)


def pop(n, tr="crossfade", dt=0.5):
    return P(Page(n, END.get(n)), TT(DURATIONS[n]), tr, dt)


def end_(n, s=4.4, z=1.05, d=(0, 0), **k):
    v = END[n]
    return P(Print(v.n, (1.003, z), d, c=v.c, **k), TP(s))  # the photo the camera has just entered


def mp(i0, i1, titles, s, tr="sew", dt=0.8, **k):
    return P(a.SilkMap(SOUTH, i0, i1, titles=[titles] * max(1, i1 - i0), **k), T(s), tr, dt)


GAIN = {
    "Title": 0,
    "Saigon": 0,
    "Mekong": -2,
    "Floating market": 0.9,
    "Sa Đéc": 0,
    "The waterfall": 0.5,
    "Đà Lạt": 0.2,
    "Rice paddies": 0,
    "The falls": 0.2,
    "Côn Đảo": 0.7,
    "The sea": 2,
    "Return": 0.3,
    "Farewell": 3,
}  # dB per chapter: lively ones equal, calm ones a little softer


def film():
    DIRECTIONS[0] = 0
    L = []
    add = lambda n, m0, l, **k: L.append(Chapter(n, M[0], m0, l, gain=GAIN[n], **k))
    mus("VN13a")
    p = step()
    add(
        "Title",
        0,
        [
            P(a.Lacquer("lacquer", "Việt Nam", "tháng 5 năm 2024 · mai 2024"), T(9)),
            *[P(b.Credits(JAZZ, HEADS[i : i + 5], p, shift=i // 5, per=4, every=2), 14, "crossfade" if i == 0 else "cut", 0.6) for i in (0, 5, 10)],
        ],
        end=1.2,
    )
    mus("VN14b")
    p = step()
    add(
        "Saigon",
        2,
        [
            pop("cover", "crossfade", 0.8),
            end_("cover", 4.6, place=("Thành phố Hồ Chí Minh", "Saigon, 10 au 15 mai"), corner="bl"),
            ph("004", 4.6),
            ph("f6010"),
            ph("012", 3.7),
            ph("056"),
            he(("032", "147", "118"), 6.5, "fold", 0.8),
            ph("084", 3.7, "fold", 0.8),
            ph("f6092"),
            ph("091", 3.7, d=(0.03, 0)),
            ph("078"),
            ph("107", 4.6),
            ph("f6044", 4.0),
            ph("156", 4.6),
        ],
        end=1.6,
    )
    mus("VN18a")
    p = step()
    add(
        "Mekong",
        0,
        [
            mp(0, 5, ("Miền Tây", "le delta du Mékong"), 11.5, sew=True),
            pop("mekong"),
            end_("mekong", 4.8),
            ph("170"),
            ph("f6183", 4.4),
            ph("f6197", 3.6),
            ph("f6226", 4.4),
            he(("190", "195", "191"), 6.4, "fold", 0.8),
            ph("f6237", 4.0, "fold", 0.8),
            ph("f6273", 4.4),
        ],
        entry=0.8,
        end=2.0,
    )
    mus("VN17a")
    p = step()
    add(
        "Floating market",
        4,
        [
            ph("f6348", 4.8, "crossfade", 0.8, place=("Chợ nổi Cái Răng", "le marché flottant, 17 mai"), corner="tl"),
            ph("f6352"),
            ph("f6357", 3.6),
            ph("f6368", 3.6),
            P(a.BambooGrove(name("249"), anchor=(0.5, 0.30)), T(8), "crossfade", 0.6),
            ph("f6397"),
            ph("353", 5.6, "crossfade", 0.8, c=(0.485, 0.5), z=(1.0, 1.02), place=("Cần Thơ", "17 et 18 mai"), corner="br"),
            ph("f6420", 4.0),
            P(b.Duel(name("334"), p * 2, (0, 0.46, 0.40), (0.452, 1.0, 0.60)), 20),
            pop("flaps"),
            end_("flaps", 5.2),
        ],
        end=1.6,
    )
    mus("VN18b")
    p = step()
    add(
        "Sa Đéc",
        0,
        [
            ph("f6508", 4.8, "fold", 0.8, place=("Sa Đéc", "la maison de l’Amant, 19 mai"), corner="tl", d=(0.03, 0)),
            ph("380", 3.6),
            P(b.Seesaw([name("400"), name("401"), name("402")], p, fall=6.5, height=0.67), 12),
            ph("f6550"),
            he(("406", "f6554"), 5.4, "fold", 0.8),
            he(("410",), 4.4, "fold", 0.8),
            P(b.Piano([[name(x)] for x in ("f6565", "f6566", "f6567", "f6568")], p, [(0, 0), (1, 2), (2, 1), (3, 3)], black=0.17, head=0.52), 10),
            ph("f6580"),
            ph("414", 4.4, "crossfade", 0.8),
            ph("f6595", 4.4),
            ph("f6591"),
            pop("folio"),
            ph("f6598", 4.6, "crossfade", 0.6),
        ],
        entry=0.8,
        end=2.0,
    )
    mus("VN13b")
    add(
        "The waterfall",
        8,
        [
            mp(5, 9, ("Tây Nguyên", "les hauts plateaux"), 14),
            pop("cascade"),
            end_("cascade", 5.2),
            ph("435", 4.0, d=(0.02, 0)),
            he(("438", "437"), 5.6, "fold", 0.8),
        ],
        end=1.6,
    )
    mus("VN14a")
    p = step()
    add(
        "Đà Lạt",
        8,
        [
            ph("461", 4.6, "fold", 0.8, place=("Đà Lạt", "Dalat, 20 et 21 mai"), corner="tr"),
            ph("458"),
            ph("460"),
            P(b.Living([name("476"), "DAN_IMG_20240521_103044", name("477"), "DAN_IMG_20240521_103051"], p, per=3, pattern=[0, 1, 2, 3], z=(1.0, 1.03)), 10),
            pop("station"),
            end_("station", 4.6),
            ph("489", 3.7),
            P(b.Convoy([name(x) for x in ("485", "495", "541", "543")], p * 2, trials=3, every=2, size=0.80), 20),
            ph("501", 4.8, "fold", 0.8, place=("Chùa Linh Phước", "la pagode en mosaïque"), corner="tr"),
            ph("531"),
            ph("520"),
            ph("533"),
            ph("540", 4.8, "crossfade", 0.8, place=("Biệt thự Hằng Nga", "la Maison folle"), corner="br"),
            P(Waving(name("574"), 0.010), TP(4.4)),
            he(("562", "566"), 5.6),
            ph("593", 4.4, "fold", 0.8),
        ],
        end=1.6,
    )
    mus("VN16a")
    p = step()
    add(
        "Rice paddies",
        0,
        [
            ph("631", 4.4, "crossfade", 0.8, d=(0.03, 0)),
            P(a.Sequence("rice_paddy"), TT(7.25), "crossfade", 0.8),
            P(a.View(name("621"), z=(1.0753, 1.10), anchor=(0.50, 0.42)), TP(4.2), "crossfade", 0.4),
            pop("lake"),
            end_("lake", 4.6),
            ph("616", 4.4),
            ph("628", 3.6),
            ph("629", 4.4),
            he(("642",), 4.4),
            ph("641", 4.8),
            ph("646", 4.4),
        ],
        entry=0.8,
        end=2.0,
    )
    mus("VN15a")
    p = step()
    add(
        "The falls",
        8,
        [
            ph("684", 4.8, "crossfade", 0.8, place=("Thác Dray Nur", "les chutes, 23 mai"), corner="tr"),
            pop("wheel"),
            end_("wheel", 5.2, d=(0.05, 0)),
            he(("694", "705"), 5.6),
            P(
                b.FixedFrame(
                    ["MOI_20240524_092620", "MOI_20240524_092637", "MOI_20240524_092732"],
                    p,
                    (Z1, Z2, [(EXT, 255), (HOLE, 0)]),
                    CORNERS,
                    HOLE,
                    ref=2,
                    per=6,
                    fallback=[0, 2, 1],
                    excluded={2: (((0.76, 0.725), (0.90, 0.725), (0.90, 0.83), (0.76, 0.83)), ((0.08, 0.70), (0.19, 0.70), (0.19, 0.83), (0.08, 0.83)))},
                ),
                18,
                "crossfade",
                0.5,
            ),
            he(("609", "726", "732"), 6.4),
            ph("742", 3.6),
            ph("661", 4.0),
            ph("780", 5.2),
        ],
        end=1.6,
    )
    mus("VN16b")
    add(
        "Côn Đảo",
        0,
        [
            mp(9, 11, ("Côn Đảo", "l’archipel"), 10),
            pop("islands"),
            end_("islands", 4.8),
            ph("799", 4.8, "crossfade", 1.0),
            ph("822", 5.6, "crossfade", 1.0, place=("Nhà tù Côn Đảo", "l’ancien bagne"), corner="tr"),
            ph("829", 4.8, "crossfade", 1.0),
            ph("811", 4.8, "crossfade", 1.0, z=(1.0, 1.03)),
            ph("817", 5.6, "crossfade", 1.0, z=(1.0, 1.02)),
        ],
        entry=0.8,
        end=2.5,
    )
    mus("VN15b")
    p = step()
    add(
        "The sea",
        4,
        [
            ph("865", 4.4, "crossfade", 1.0, d=(0.03, 0)),
            ph("858"),
            ph("859", 3.6),
            P(a.LacquerBox([name(x) for x in ("860", "861", "862", "846")], step=p * 2, dive=0.56), T(9), "fold", 0.8),
            he(("872", "875", "878"), 6.4, "fold", 0.8),
            ph("847"),
            ph("788", 3.6),
            ph("840", 4.4),
            ph("841"),
            ph("842", 5.2, c=(0.455, 0.5), z=(1.0, 1.02)),
            ph("891", 3.6),
            he(("890",), 4.4),
            ph("893", 6.0, "crossfade", 1.0, z=(1.0, 1.06)),
        ],
        end=5.0,
    )
    mus("VN17b")
    add(
        "Return",
        4,
        [
            mp(11, 12, ("Sài Gòn", "Saigon"), 7),
            ph("902", 4.8, "crossfade", 0.8, place=("Thành phố Hồ Chí Minh", "Saigon, 28 au 30 mai"), corner="tl"),
            ph("903"),
            ph("906", 3.7),
            he(("967", "968", "969"), 6.4, "fold", 0.8),
            ph("972", 4.4, "fold", 0.8),
            ph("896", 4.8),
            ph("982", 3.7),
            ph("995", 3.7),
            ph("992", 4.4),
        ],
        end=2.0,
    )
    mus("VN16a")
    add(
        "Farewell",
        56,
        [
            P(a.Sequence("lanterns", start=28), TT(9.9), "crossfade", 1.2),
            P(b.Living(JAZZ, step(), per=3, pattern=[0, 1, 2, 3], z=(1.0, 1.04)), T(9.6), "crossfade", 1.2),
            pop("closed", "crossfade", 1.0),
        ],
        entry=0.8,
        end=5.0,
    )
    return L
