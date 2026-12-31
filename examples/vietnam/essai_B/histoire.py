"""histoire.py: Vietnam B, "the old friends make their own movie". Four reels, one piece of music each. Durations are in music beats; the views come from atelier/styles/viet_b.py, the board from carte_oie.py."""
import json
from atelier import project
from atelier.core import photos
from atelier.themes import painted_poster as b
from atelier.core.montage import P, Chapter
from atelier.themes.painted_poster import *
for _n in ("180", "237", "248"): photos.FICH["nas" + _n] = f"../nas/Vietnam selection/Vietnam-{_n}.jpg"       # originals missing from the folder: the NAS version
R = json.load(open(project.D + "/work/rythme.json")); pas = lambda m: 60 / R[m]["bpm"]
JAZZ = ["DSCF6610", "DSCF6607", "DSCF6608", "DSCF6609"]
b.REGL.update({n: (.86, .86, (1.42, 1.10, .92)) for n in JAZZ})                                                                 # light of the jazz club, less orange
b.ANCRES.update({"MOI_20240521_111417": (.5, .487), "MOI_20240518_090423": (.5, .425)})
SALLE = dict(ecran=(.392, .283, .654, .4795), rideau=(.366, .292, .672, .475))
VILLE = [(0, .80), (.08, .82), (.14, .86), (.17, .845), (.212, .835), (.214, .765), (.245, .757), (.28, .77), (.282, .85), (.318, .845), (.32, .81), (.34, .81), (.342, .86), (.357, .862), (.359, .845), (.40, .83), (.432, .855), (.434, .90), (.47, .895), (.50, .915), (.55, .90), (.575, .90), (.62, .885), (.64, .87), (.66, .845), (.70, .845), (.72, .85), (.75, .86), (.80, .85), (.86, .86), (.90, .84), (1, .78)]
TETES = [((900 + x / .42) / 6240, (1500 + y / .42) / 4160, .135) for x, y in ((178, 105), (385, 175), (547, 145), (727, 90), (1390, 95), (1527, 150), (237, 440), (512, 340), (692, 335), (865, 330), (1050, 355), (1203, 335), (1382, 335), (1642, 325), (1800, 375))]
EXT = [(.145, .155), (.165, .137), (.2, .132), (.86, .177), (.895, .186), (.912, .212), (.855, .70), (.832, .855), (.81, .878), (.20, .895), (.155, .885), (.137, .86), (.140, .6)]; TROU = [(.21, .19), (.75, .225), (.70, .38), (.83, .42), (.80, .72), (.72, .78), (.43, .77), (.42, .66), (.25, .645), (.20, .67)]
COINS = ((.140, .127), (.917, .182), (.829, .886), (.137, .898))
Z1 = [([(0, .11), (.93, .04), (.965, .1), (1, .95), (1, 1), (.16, 1), (0, .2)], 255), ([(.09, .17), (.72, .125), (.76, .2), (.76, .35), (.9, .42), (.96, .75), (.88, .85), (.55, .87), (.50, .73), (.3, .74), (.2, .8)], 0)]; Z2 = [([(0, .06), (.85, 0), (1, 0), (1, 1), (.17, 1), (0, .3)], 255), ([(.09, .125), (.8, .05), (.8, .2), (.92, .37), (1, .36), (1, .82), (.62, .88), (.58, .73), (.3, .74), (.22, .80)], 0)]
pl = lambda n, T, tr="coupe", dt=.5, **k: P(Plein(n, **k), T, tr, dt)
oie = lambda k, T, tr="coupe", dt=.5: P(Plateau(f"{b.CACHE}/{k}_img"), T, tr, dt)
def bobine1():
    p = pas("VN5a"); vi = lambda ns, T, tr="coupe", dt=.5, **k: P(Vivante(ns, p, **k), T, tr, dt)
    af = Affiche("affiche", p, "Việt Nam", "mai 2024", VILLE, ("WA_IMG-20240518-WA0000", (.12, .22, .90, .90)), titre=5, surgit=9, largeur=.60, bas=.95, peint=4, decal=8)
    L = [P(Salle("MOI_20240529_110756", af, p, noir=(0, 4), ouvre=(4, 8), avance=(5, 12), **SALLE), 26)] + [P(Generique(JAZZ, TETES[i:i + 5], p, decal=i // 5), 8, "saute" if i == 0 else "coupe", .5) for i in (0, 5, 10)]
    L += suite([pl("MOI_20240512_101603", 4, "brosse", .7), pl("MOI_20240512_110642", 4), pl("MOI_20240511_104633", 5), pl("DSCF6113", 5)], "Thành phố Hồ Chí Minh", "Hô-Chi-Minh-Ville", "10–15")
    L += [vi(["MOI_20240512_081456", "MOI_20240512_081457"], 8), pl("MOI_20240513_095515", 4), pl("MOI_20240513_110130", 4), pl("DSCF6061", 6), pl("DSCF6121", 6)]
    L += [oie("p1", 15, "clap", .6)]
    L += suite([pl("MOI_20240516_123546", 5, "clap", .6), pl("MOI_20240516_162821", 5)], "Cái Bè", "le Mékong", "16") + [P(Debout(["nas180", "WA_IMG-20240517-WA0003", "nas248"], p, 1), 9)]
    L += suite([pl("nas237", 7), pl("MOI_20240517_080630", 5)], "Cái Răng", "le marché flottant", "17") + suite([pl("WA_IMG-20240517-WA0030", 5), vi(["MOI_20240517_213736", "MOI_20240517_213738", "MOI_20240517_213741", "MOI_20240517_213743"], 9)], "Cần Thơ", "", "17–18", coin="hg")
    L += [P(Duel("MOI_20240518_090423", p, (0, .46, .40), (.452, 1., .60)), 13), pl("WA_IMG-20240518-WA0000", 7, z=(1., 1.))]
    return Chapter("1 Saigon et le Mékong", "VN5a", 0, L, fin=1.6, entree=.3, gain=1.1)
def bobine2():
    p = pas("VN3a"); vi = lambda ns, T, tr="coupe", dt=.5, **k: P(Vivante(ns, p, **k), T, tr, dt)
    TO = [["DSCF6146", "MOI_20240521_124847"], ["WA_IMG-20240516-WA0026", "DAN_IMG_20240522_084612"], ["DAN_IMG_20240524_095153", "DAN_IMG_20240521_125158"], ["DAN_IMG_20240516_172758", "MOI_20240523_121938"], ["DAN_IMG_20240524_152935", "DAN_IMG_20240521_110557"], ["DAN_IMG_20240524_143706", "DAN_IMG-20240521-WA0095"]]
    NO = [(0, 0), (1, 2), (2, 4), (3, 1), (4, 3), (5, 5), (7, 0), (7.5, 1), (8, 2), (9, 3), (9.5, 4), (10, 5)]
    L = suite([pl("MOI_20240519_094401", 4, "saute", .5), pl("MOI_20240519_134154", 4)], "Sa Đéc", "", "19") + [P(Bascule(["MOI_20240519_134100", "DAN_IMG_20240519_135027", "MOI_20240519_134200"], p, chute=8.5, haut=.67), 10)]
    L += [P(Debout(["MOI_20240519_174515"], p), 4), P(Piano(TO, p, NO), 13), pl("MOI_20240519_193017", 4), vi(["DSCF6591", "DSCF6592"], 6, z=(1., 1.05))]
    ent = Salle("MOI_20240529_110756", Vivante(["DSCF6591", "DSCF6592"], p, z=(1.05, 1.05)), p, noir=(5, 9), ouvre=(4, 7), avance=(0, 6), sens=-1, sur=lambda o, k: enseigne(o, "Giờ nghỉ", "Entracte", (k - 7) * p, y=.40, T=.19, coulf=CREME) if k > 7 else o, **SALLE)
    L += [P(ent, 15), pl("DAN_IMG-20240521-WA0082", 3), pl("MOI_20240521_131327", 3), pl("MOI_20240521_201313", 3)]
    L += [oie("p2", 15, "clap", .6)]
    L += suite([pl("MOI_20240520_151228", 5, "clap", .6), P(Scope("WA_IMG-20240520-WA0038", p, (.5, .50), ferme=(0, 1.5)), 8)], "Đam B'ri", "la cascade", "20", coin="hg")
    L += [vi(["MOI_20240520_151638", "MOI_20240520_151640"], 7)] + suite([pl("MOI_20240520_200920", 4), pl("MOI_20240520_214655", 4)], "Đà Lạt", "", "20–21")
    L += [vi(["DAN_IMG_20240521_103041", "DAN_IMG_20240521_103042", "DAN_IMG_20240521_103044", "DAN_IMG_20240521_103047", "DAN_IMG_20240521_103051"], 9), P(Convoi(["MOI_20240521_111417", "DAN_IMG-20240521-WA0068", "MOI_20240521_151617", "MOI_20240521_151949"], p, essais=4, tous=3), 14)]
    L += [P(Calage(["DAN_IMG-20240521-WA0096", "DAN_IMG-20240521-WA0085", "DAN_IMG-20240521-WA0095"], [((.285, .425), (.765, .465)), ((.215, .30), (.765, .36)), ((.155, .445), (.69, .49))], p, par=2, ratio=1.12, cadre=(.53, .47, .84), coups=True), 8), P(Debout(["DAN_IMG_20240521_153426", "DAN_IMG_20240521_154420"], p, 1), 5)]
    return Chapter("2 Sa Đéc, Đà Lạt", "VN3a", 0, L, fin=1.6)
def bobine3():
    p = pas("VN6b"); vi = lambda ns, T, tr="coupe", dt=.5, **k: P(Vivante(ns, p, **k), T, tr, dt)
    L = [oie("p3", 11, "saute", .5)] + suite([pl("MOI_20240522_142514", 5, "brosse", .7), pl("MOI_20240522_143507", 5)], "Hồ Lắk", "le lac", "22") + [pl("MOI_20240522_151302", 5), P(Debout(["MOI_20240522_154802", "MOI_20240522_105603"], p, 1), 6), pl("DAN_IMG_20240522_160034", 5), pl("MOI_20240522_153148", 5)]
    L += suite([pl("MOI_20240523_110231", 5), pl("MOI_20240523_111010", 5)], "Buôn Ma Thuột", "", "22–24") + [pl("MOI_20240523_114528", 5), P(CadreFixe(["MOI_20240524_092620", "MOI_20240524_092637", "MOI_20240524_092732"], p, (Z1, Z2, [(EXT, 255), (TROU, 0)]), COINS, TROU, ref=2, par=3, secours=[0, 2, 1], sauf={2: (((.76, .725), (.90, .725), (.90, .83), (.76, .83)), ((.08, .70), (.19, .70), (.19, .83), (.08, .83)))}), 18), pl("MOI_20240522_211121", 5), pl("MOI_20240524_110651", 5), vi(["MOI_20240524_163252", "MOI_20240524_163254", "MOI_20240524_163255"], 9), pl("MOI_20240525_094810", 6)]
    return Chapter("3 les hauts plateaux", "VN6b", 53, L, fin=1.6, gain=-.7)
def bobine4():
    p = pas("VN2b"); vi = lambda ns, T, tr="coupe", dt=.5, **k: P(Vivante(ns, p, **k), T, tr, dt)
    L = [oie("p4", 13)] + suite([pl("MOI_20240526_104751", 6, "fondu", .8), pl("MOI_20240526_095924", 5)], "Côn Đảo", "", "25–28", coin="hd") + [pl("MOI_20240526_100410", 5)]
    L += [pl("MOI_20240526_080211", 5, "fondu", .9), pl("MOI_20240527_075558", 4), P(Plein("MOI_20240527_083655"), 5), P(Debout(["MOI_20240527_083828", "MOI_20240527_085047", "DAN_IMG_20240527_171450"], p, 1, tons=(TURQ, CREME, JAUNE)), 6), pl("DAN_IMG-20240526-WA0035", 5), pl("MOI_20240527_180628", 5)]
    L += [oie("p5", 10, "clap", .6)] + suite([pl("MOI_20240529_101739", 7)], "Thành phố Hồ Chí Minh", "Hô-Chi-Minh-Ville", "28–30", coin="bd", debut=.2) + [P(Calage(["DAN_IMG_20240529_122324", "DAN_IMG_20240529_122536", "DAN_IMG_20240529_122727"], [((.335, .235), (.335, .91)), ((.385, .26), (.35, .95)), ((.485, .235), (.415, .86))], p, par=2, ratio=.534, cadre=(.42, .5, .80), gamme=[0, 1, 2]), 6)]
    L += [P(Cinemur(Vivante(["MOI_20240528_200005", "MOI_20240528_200007"], p), p, avance=(3, 8)), 12), pl("MOI_20240529_204357", 4), pl("MOI_20240529_210250", 5)]
    fin = Salle("MOI_20240529_110756", Vivante(JAZZ, p, z=(1., 1.)), p, noir=(15, 20), ouvre=(13, 16), avance=(8, 14), sens=-1, sur=lambda o, k: enseigne(o, "Hết", "Fin", (k - 16) * p, y=.40, T=.24, coulf=CREME) if k > 16 else o, **SALLE)
    L += [P(fin, 26, "saute", .5)]
    return Chapter("4 Côn Đảo et la fin", "VN2b", 0, L, fin=6.)
def film(): return [bobine1(), bobine2(), bobine3(), bobine4()]
