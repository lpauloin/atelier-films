"""histoire.py: film C, "the animated book". Each shot lasts a number of music beats; the 3D scenes come from scenes.py (same duration, same photos at the joins)."""
import os, sys
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.popup_paper import Tirage, Suite, Herbier, Kaleido, Ondule
from scenes import TEMPS, FIN, nom, D
def sc(n, tr="coupe", dt=.5): return P(Suite(n, FIN.get(n)), TEMPS[n][1], tr, dt)                              # 3D scene
def fi(n, T, z=1.05, d=(0, 0)): v = FIN[n]; return P(Tirage(v.n, (1.003, z), d, c=v.c), T)                      # the photo the camera has just entered
def ph(n, T, tr="coupe", dt=.6, **k): return P(Tirage(nom(n), **k), T, tr, dt)
def he(ns, T, tr="coupe", dt=.6, **k): return P(Herbier([nom(x) for x in ns], **k), T, tr, dt)
AR, GL, GR = (1.055, 1.003), (.03, 0), (-.03, 0)                                                   # pull-back; slides
def film():
    saigon = [sc("couv"), fi("couv", 4), ph("004", 4), ph("009", 4, z=AR), he(("056",), 4), he(("032", "147", "118"), 8, "plie", .7), ph("091", 4, d=GL), ph("084", 4, z=AR), ph("060", 4)]
    mekong = [sc("carte1"), sc("mekong"), fi("mekong", 3), ph("DSCF6183", 3), ph("181", 3, z=AR), he(("190", "196", "DSCF6353"), 6, "languette", .8), ph("DSCF6237", 3), ph("DSCF6172", 3, z=AR), ph("DSCF6348", 5, lieu=("Chợ nổi Cái Răng", "le marché flottant, 17 mai"), coin="hg"), he(("DSCF6357",), 3, sens=-1), ph("DSCF6397", 3), sc("volets"), fi("volets", 3), ph("353", 5, "trou", .8, c=(.485, .5), z=(1.0, 1.02), lieu=("Cần Thơ", "à la maison ancienne"), coin="bd"), ph("DSCF6508", 5, lieu=("Sa Đéc", "la maison de L'Amant, 19 mai"), coin="hg", d=GL), he(("400", "DSCF6554", "406"), 6), ph("DSCF6550", 3)]
    soir = [ph("DSCF6580", 4, "plie", .7), he(("DSCF6576",), 4), ph("414", 4), ph("DSCF6595", 4, z=AR), ph("DSCF6598", 4), sc("folio"), ph("DSCF6607", 6, z=(1.0, 1.08))]
    dalat = [sc("carte2"), sc("cascade"), fi("cascade", 5), ph("434", 4, d=GL), he(("438",), 6), sc("gare"), fi("gare", 5), ph("489", 4, d=GR), he(("476",), 5), ph("461", 4, z=AR),
             ph("501", 8, "languette", .8, lieu=("Chùa Linh Phước", "la pagode en mosaïque, Đà Lạt"), coin="hd"), P(Kaleido(nom("518"), nom("530"), "V_mosaique"), 15), ph("531", 4), ph("520", 4),
             ph("540", 8, "trou", .8, lieu=("Biệt thự Hằng Nga", "la Maison folle, Đà Lạt"), coin="bd"), P(Ondule(nom("574"), .010), 6), he(("544", "538"), 9, onde=.012), P(Ondule(nom("559"), .012), 6)]
    hauts = [sc("lac"), fi("lac", 5), he(("616",), 5), ph("628", 5, z=AR), ph("631", 4, d=GL), ph("641", 5), he(("646",), 4, sens=-1), ph("684", 4, "languette", .8), ph("690", 5), sc("roue"), fi("roue", 5, d=(.05, 0)), he(("609", "726", "732"), 8), ph("780", 6, "plie", .7)]
    dao = [sc("carte3"), sc("iles"), fi("iles", 4), ph("811", 4, z=(1.0, 1.03)), ph("817", 5, z=(1.0, 1.02))]
    mer = [he(("859",), 6, "trou", .8), ph("865", 4, d=GL), ph("860", 5), he(("872", "875", "878"), 10), ph("862", 5, z=AR), ph("846", 5), he(("788",), 5, sens=-1), ph("841", 5, z=AR), ph("842", 6, c=(.455, .5), z=(1.0, 1.02)), he(("891",), 5)]
    fin = [ph("893", 5, z=(1.0, 1.06)), ph("903", 3), ph("972", 3, z=AR), sc("leporello"), ph("983", 3), ph("992", 4), sc("ferme")]
    return [Chapter("Saïgon", "VN2a", 4, saigon), Chapter("Mékong", "VN1b", 0, mekong), Chapter("Soir", "VN2a", 33, soir), Chapter("Đà Lạt", "VN3b", 14, dalat), Chapter("Hauts plateaux", "VN7b", 4, hauts), Chapter("Côn Đảo", "VN8b", 8, dao, fin=1.6), Chapter("La mer", "VN5b", 9, mer), Chapter("Adieux", "VN8b", 16, fin, fin=6.)]
