"""story.py: film C, "the animated book". Each shot lasts a number of music beats; the 3D scenes come from scenes.py (same duration, same photos at the joins)."""
import os, sys
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.popup_paper import Print, Sequence, Herbarium, Kaleido, Waving
from scenes import BEATS, END, name, D
def sc(n, tr="cut", dt=.5): return P(Sequence(n, END.get(n)), BEATS[n][1], tr, dt)                              # 3D scene
def fi(n, T, z=1.05, d=(0, 0)): v = END[n]; return P(Print(v.n, (1.003, z), d, c=v.c), T)                      # the photo the camera has just entered
def ph(n, T, tr="cut", dt=.6, **k): return P(Print(name(n), **k), T, tr, dt)
def he(ns, T, tr="cut", dt=.6, **k): return P(Herbarium([name(x) for x in ns], **k), T, tr, dt)
AR, GL, GR = (1.055, 1.003), (.03, 0), (-.03, 0)                                                   # pull-back; slides
def film():
    saigon = [sc("cover"), fi("cover", 4), ph("004", 4), ph("009", 4, z=AR), he(("056",), 4), he(("032", "147", "118"), 8, "fold", .7), ph("091", 4, d=GL), ph("084", 4, z=AR), ph("060", 4)]
    mekong = [sc("map1"), sc("mekong"), fi("mekong", 3), ph("DSCF6183", 3), ph("181", 3, z=AR), he(("190", "196", "DSCF6353"), 6, "pull_tab", .8), ph("DSCF6237", 3), ph("DSCF6172", 3, z=AR), ph("DSCF6348", 5, place=("Chợ nổi Cái Răng", "le marché flottant, 17 mai"), corner="hg"), he(("DSCF6357",), 3, direction=-1), ph("DSCF6397", 3), sc("flaps"), fi("flaps", 3), ph("353", 5, "hole", .8, c=(.485, .5), z=(1.0, 1.02), place=("Cần Thơ", "à la maison ancienne"), corner="bd"), ph("DSCF6508", 5, place=("Sa Đéc", "la maison de L'Amant, 19 mai"), corner="hg", d=GL), he(("400", "DSCF6554", "406"), 6), ph("DSCF6550", 3)]
    evening = [ph("DSCF6580", 4, "fold", .7), he(("DSCF6576",), 4), ph("414", 4), ph("DSCF6595", 4, z=AR), ph("DSCF6598", 4), sc("folio"), ph("DSCF6607", 6, z=(1.0, 1.08))]
    dalat = [sc("map2"), sc("cascade"), fi("cascade", 5), ph("434", 4, d=GL), he(("438",), 6), sc("station"), fi("station", 5), ph("489", 4, d=GR), he(("476",), 5), ph("461", 4, z=AR),
             ph("501", 8, "pull_tab", .8, place=("Chùa Linh Phước", "la pagode en mosaïque, Đà Lạt"), corner="hd"), P(Kaleido(name("518"), name("530"), "V_mosaique"), 15), ph("531", 4), ph("520", 4),
             ph("540", 8, "hole", .8, place=("Biệt thự Hằng Nga", "la Maison folle, Đà Lạt"), corner="bd"), P(Waving(name("574"), .010), 6), he(("544", "538"), 9, wave=.012), P(Waving(name("559"), .012), 6)]
    uplands = [sc("lake"), fi("lake", 5), he(("616",), 5), ph("628", 5, z=AR), ph("631", 4, d=GL), ph("641", 5), he(("646",), 4, direction=-1), ph("684", 4, "pull_tab", .8), ph("690", 5), sc("wheel"), fi("wheel", 5, d=(.05, 0)), he(("609", "726", "732"), 8), ph("780", 6, "fold", .7)]
    dao = [sc("map3"), sc("islands"), fi("islands", 4), ph("811", 4, z=(1.0, 1.03)), ph("817", 5, z=(1.0, 1.02))]
    sea = [he(("859",), 6, "hole", .8), ph("865", 4, d=GL), ph("860", 5), he(("872", "875", "878"), 10), ph("862", 5, z=AR), ph("846", 5), he(("788",), 5, direction=-1), ph("841", 5, z=AR), ph("842", 6, c=(.455, .5), z=(1.0, 1.02)), he(("891",), 5)]
    end = [ph("893", 5, z=(1.0, 1.06)), ph("903", 3), ph("972", 3, z=AR), sc("leporello"), ph("983", 3), ph("992", 4), sc("closed")]
    return [Chapter("Saïgon", "VN2a", 4, saigon), Chapter("Mékong", "VN1b", 0, mekong), Chapter("Soir", "VN2a", 33, evening), Chapter("Đà Lạt", "VN3b", 14, dalat), Chapter("Hauts plateaux", "VN7b", 4, uplands), Chapter("Côn Đảo", "VN8b", 8, dao, end=1.6), Chapter("La mer", "VN5b", 9, sea), Chapter("Adieux", "VN8b", 16, end, end=6.)]
