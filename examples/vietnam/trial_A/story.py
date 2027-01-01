"""story.py: Vietnam, May 2024, film A "silk, lacquer and lanterns" (25 Dec 2026), theme atelier/themes/lacquer_silk.py.
No narration: the place names in Vietnamese and in French, the dates. Four pieces of music in four blocks. Numbers = the photo selection (Vietnam-NNN, table ../Vietnam/work/selection.tsv) or the short Fuji name (f6213 = DSCF6213)."""

import json, os
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes import lacquer_silk
from atelier.themes.lacquer_silk import View, Lacquer, SilkMap, BambooGrove, KeoQuan, Reflection, Silk, LacquerBox, FoldingScreen, Sequence, End, Black, place
from map_vn import SOUTH

R = json.load(open(project.D + "/work/rhythm.json"))
SEL = {l.split("\t")[0].replace("Vietnam-", ""): l.split("\t")[1].strip() for l in open(project.D + "/../Vietnam/work/selection.tsv") if "\t" in l}
GAINS = [0.0, 0.8, -1.3, 0.0]  # same loudness for the four blocks (dB), measured on the preview


def n_(c):
    return "DSCF" + c[1:] if c[0] == "f" else SEL[c]


DIRECTIONS = [0]


def vw(c, T=3, tr="cut", dt=0.5, **k):
    """full-frame photo; the move alternates: we move in, we pull back"""
    DIRECTIONS[0] += 1
    k.setdefault("z", (1.0, 1.07) if DIRECTIONS[0] % 2 else (1.07, 1.0))
    return P(View(n_(c), **k), T, tr, dt)


def tv(c, T=3, tr="cut", dt=0.5, downward=False):
    """slow vertical tracking move: a landscape or a monument scanned from sky to ground, or the reverse (never on close faces)"""
    return P(View(n_(c), z=(1.02, 1.02), tilt=(0.62, 0.38) if downward else (0.38, 0.62)), T, tr, dt)


def fs(cs, T=8, tr="cut", dt=0.5):
    return P(FoldingScreen([n_(c) for c in cs]), T, tr, dt)


def sk(cs, T=8, tr="cut", dt=0.5, **k):
    return P(Silk([n_(c) for c in cs], **k), T, tr, dt)


def bx(cs, mus, T=10, tr="cut", dt=0.5, **k):
    """lacquer box: one lid per beat, then the last photo full frame"""
    return P(LacquerBox([n_(c) for c in cs], step=60 / R[mus]["bpm"], **k), T, tr, dt)


def mp(i0, i1, titles, T=11, tr="cut", dt=0.6, **k):
    return P(SilkMap(SOUTH, i0, i1, titles=titles, **k), T, tr, dt)


def film():
    DIRECTIONS[0] = 0
    one = [
        P(Lacquer("lacquer", "Việt Nam", "tháng 5 năm 2024 · mai 2024"), 12),
        *place("Thành phố Hồ Chí Minh", "Hồ Chí Minh-Ville · 10 – 15 mai 2024", [tv("042", 4, "sanded", 0.7), vw("f6010", 3)]),
        vw("078", 3),
        fs(["032", "147", "015"], 8, "blind", 0.7),
        vw("055", 3),
        vw("f6092", 3),
        vw("f6044", 3),
        bx(["005", "f6121", "162", "f6130"], "VN1a", 10, "sanded", 0.7, dive=0.56),
        vw("107", 4),
        vw("156", 4),
        mp(0, 5, [("Miền Tây", "le delta du Mékong")] * 5, 11, "sew", 0.7, sew=True),
    ]
    two = [
        *place("Sông Mê Kông · Cái Bè", "le Mékong · 16 mai", [vw("f6197", 3, "blind", 0.7), vw("192", 4)]),
        vw("f6183", 3),
        P(Reflection(n_("f6226")), 8, "bamboo", 0.7),
        vw("f6237", 3),
        vw("170", 3),
        bx(["f6182", "f6262", "f6260", "f6263"], "VN4b", 10, "nacre", 0.9),
        vw("f6273", 4),
        fs(["190", "195", "191"], 8, "sew", 0.7),
        *place("Chợ nổi Cái Răng", "le marché flottant · 17 mai", [vw("f6352", 3, "bamboo", 0.7), vw("f6368", 3)]),
        vw("f6397", 3),
        P(BambooGrove(n_("249")), 9, "crossfade", 0.5),
        *place("Cần Thơ", "Can Tho · 17 – 18 mai", [vw("f6476", 3, z=(1.14, 1.17), anchor=(0.0, 0.45)), vw("356", 3)]),
        vw("348", 3),
        sk(["325", "377", "327"], 9, "sanded", 0.7),
        vw("376", 4),
        *place("Sa Đéc", "la maison de l’Amant · 19 mai", [vw("f6508", 3, "nacre", 0.9), vw("f6541", 3, z=(1.0, 1.02), anchor=(0.98, 0.40))]),
        fs(["400", "406", "401"], 8, "sew", 0.7),
        vw("f6576", 3),
        bx(["f6565", "f6566", "f6567", "f6568"], "VN4b", 10, "nacre", 0.9, anchors={n_(c): (0.5, 0.40) for c in ("f6565", "f6566", "f6568")}),
        vw("f6580", 3),
        P(KeoQuan([n_(c) for c in ("f6586", "f6591", "f6595", "f6598")], step=60 / R["VN4b"]["bpm"], every=4), 15, "bamboo", 0.7),
        sk(["419", "420", "f6611"], 8, "crossfade", 0.6, direction=-1),
    ]
    three = [
        mp(5, 9, [("Tây Nguyên", "les hauts plateaux")] * 4, 15, "sew", 0.7),
        *place("Thác Đam B’ri", "la cascade · 20 mai", [tv("434", 4, "blind", 0.7), vw("439", 5)]),
        vw("454", 5),
        bx(["458", "452", "442", "460"], "VN7a", 12, "sanded", 0.7, dive=0.52),
        *place("Đà Lạt", "Dalat · 20 – 21 mai", [vw("477", 4), tv("484", 4)], side="l"),
        fs(["486", "498", "532"], 10, "blind", 0.7),
        vw("530", 4),
        vw("533", 4),
        vw("541", 4),
        sk(["554", "562", "566"], 10, "sanded", 0.7),
        P(Sequence("rice_paddy"), 14, "bamboo", 0.7),
        *place("Hồ Lắk", "le lac · 22 mai", [P(View(n_("621"), z=(1.0753, 1.10), anchor=(0.50, 0.42)), 4, "crossfade", 0.4), vw("616", 4)]),
        vw("623", 4),
        bx(["626", "629", "641", "646"], "VN7a", 13, "nacre", 0.9, dive=0.56),
        *place("Buôn Ma Thuột", "les chutes de Dray Nur · 22 – 24 mai", [vw("690", 4), vw("700", 4)]),
        fs(["694", "705", "732"], 9, "blind", 0.7),
        vw("780", 5),
    ]
    four = [
        mp(9, 12, [("Côn Đảo", "l’île au large")] * 3, 10, "sew", 0.7),
        *place("Côn Đảo", "l’ancien bagne · 25 – 28 mai", [vw("822", 3, "crossfade", 0.6), tv("829", 4)]),
        tv("858", 3, "crossfade", 0.8),
        fs(["872", "878", "874"], 8, "blind", 0.7),
        vw("860", 3),
        vw("847", 3),
        vw("891", 3),
        bx(["846", "861", "841", "842"], "VN8a", 10, "nacre", 0.9),
        vw("840", 3),
        vw("893", 3),
        vw("896", 3),
        sk(["967", "968", "969"], 8, "sanded", 0.7),
        *place("Thành phố Hồ Chí Minh", "Hồ Chí Minh-Ville · 28 – 30 mai", [vw("972", 3), vw("902", 4)]),
        tv("995", 3),
        P(Sequence("lanterns"), 13, "crossfade", 1.2),
        P(End(n_("f6610"), crossfade=6.0, z=(1.0, 1.05)), 14, "crossfade", 1.0),
    ]
    for n, l, a in (("one", one, 68), ("two", two, 139), ("three", three, 142), ("four", four, 101)):
        q = sum(p.beats for p in l)
        if q != a:
            print("!!", n, q, "beats instead of", a)
    B = [("VN1a", one, 9, 1.4, 0.05), ("VN4b", two, 15, 1.4, 0.1), ("VN7a", three, 43, 1.4, 0.1), ("VN8a", four, 28, 6.0, 0.3)]
    return [Chapter(["Lacquer", "Delta", "Highlands", "Lanterns"][i], m, m0, L, end=f, entry=e, gain=GAINS[i]) for i, (m, L, m0, f, e) in enumerate(B)]
