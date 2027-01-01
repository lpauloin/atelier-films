"""story.py: film C, "the animated book". Each shot lasts a number of music beats; the 3D scenes come from scenes.py (same duration, same photos at the joins)."""

import os, sys
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.popup_paper import Print, Sequence, Herbarium, Kaleido, Waving
from scenes import BEATS, END, name, D


def sc(n, tr="cut", dt=0.5):
    return P(Sequence(n, END.get(n)), BEATS[n][1], tr, dt)  # 3D scene


def end_(n, T, z=1.05, d=(0, 0)):
    v = END[n]
    return P(Print(v.n, (1.003, z), d, c=v.c), T)  # the photo the camera has just entered


def ph(n, T, tr="cut", dt=0.6, **k):
    return P(Print(name(n), **k), T, tr, dt)


def he(ns, T, tr="cut", dt=0.6, **k):
    return P(Herbarium([name(x) for x in ns], **k), T, tr, dt)


BACK, LEFT, RIGHT = (1.055, 1.003), (0.03, 0), (-0.03, 0)  # pull-back; slides


def film():
    saigon = [
        sc("cover"),
        end_("cover", 4),
        ph("004", 4),
        ph("009", 4, z=BACK),
        he(("056",), 4),
        he(("032", "147", "118"), 8, "fold", 0.7),
        ph("091", 4, d=LEFT),
        ph("084", 4, z=BACK),
        ph("060", 4),
    ]
    mekong = [
        sc("map1"),
        sc("mekong"),
        end_("mekong", 3),
        ph("DSCF6183", 3),
        ph("181", 3, z=BACK),
        he(("190", "196", "DSCF6353"), 6, "pull_tab", 0.8),
        ph("DSCF6237", 3),
        ph("DSCF6172", 3, z=BACK),
        ph("DSCF6348", 5, place=("Chợ nổi Cái Răng", "le marché flottant, 17 mai"), corner="tl"),
        he(("DSCF6357",), 3, direction=-1),
        ph("DSCF6397", 3),
        sc("flaps"),
        end_("flaps", 3),
        ph("353", 5, "hole", 0.8, c=(0.485, 0.5), z=(1.0, 1.02), place=("Cần Thơ", "à la maison ancienne"), corner="br"),
        ph("DSCF6508", 5, place=("Sa Đéc", "la maison de L'Amant, 19 mai"), corner="tl", d=LEFT),
        he(("400", "DSCF6554", "406"), 6),
        ph("DSCF6550", 3),
    ]
    evening = [
        ph("DSCF6580", 4, "fold", 0.7),
        he(("DSCF6576",), 4),
        ph("414", 4),
        ph("DSCF6595", 4, z=BACK),
        ph("DSCF6598", 4),
        sc("folio"),
        ph("DSCF6607", 6, z=(1.0, 1.08)),
    ]
    dalat = [
        sc("map2"),
        sc("cascade"),
        end_("cascade", 5),
        ph("434", 4, d=LEFT),
        he(("438",), 6),
        sc("station"),
        end_("station", 5),
        ph("489", 4, d=RIGHT),
        he(("476",), 5),
        ph("461", 4, z=BACK),
        ph("501", 8, "pull_tab", 0.8, place=("Chùa Linh Phước", "la pagode en mosaïque, Đà Lạt"), corner="tr"),
        P(Kaleido(name("518"), name("530"), "V_mosaic"), 15),
        ph("531", 4),
        ph("520", 4),
        ph("540", 8, "hole", 0.8, place=("Biệt thự Hằng Nga", "la Maison folle, Đà Lạt"), corner="br"),
        P(Waving(name("574"), 0.010), 6),
        he(("544", "538"), 9, wave=0.012),
        P(Waving(name("559"), 0.012), 6),
    ]
    uplands = [
        sc("lake"),
        end_("lake", 5),
        he(("616",), 5),
        ph("628", 5, z=BACK),
        ph("631", 4, d=LEFT),
        ph("641", 5),
        he(("646",), 4, direction=-1),
        ph("684", 4, "pull_tab", 0.8),
        ph("690", 5),
        sc("wheel"),
        end_("wheel", 5, d=(0.05, 0)),
        he(("609", "726", "732"), 8),
        ph("780", 6, "fold", 0.7),
    ]
    dao = [sc("map3"), sc("islands"), end_("islands", 4), ph("811", 4, z=(1.0, 1.03)), ph("817", 5, z=(1.0, 1.02))]
    sea = [
        he(("859",), 6, "hole", 0.8),
        ph("865", 4, d=LEFT),
        ph("860", 5),
        he(("872", "875", "878"), 10),
        ph("862", 5, z=BACK),
        ph("846", 5),
        he(("788",), 5, direction=-1),
        ph("841", 5, z=BACK),
        ph("842", 6, c=(0.455, 0.5), z=(1.0, 1.02)),
        he(("891",), 5),
    ]
    end = [ph("893", 5, z=(1.0, 1.06)), ph("903", 3), ph("972", 3, z=BACK), sc("leporello"), ph("983", 3), ph("992", 4), sc("closed")]
    return [
        Chapter("Saigon", "VN2a", 4, saigon),
        Chapter("Mekong", "VN1b", 0, mekong),
        Chapter("Evening", "VN2a", 33, evening),
        Chapter("Đà Lạt", "VN3b", 14, dalat),
        Chapter("Highlands", "VN7b", 4, uplands),
        Chapter("Côn Đảo", "VN8b", 8, dao, end=1.6),
        Chapter("The sea", "VN5b", 9, sea),
        Chapter("Farewell", "VN8b", 16, end, end=6.0),
    ]
