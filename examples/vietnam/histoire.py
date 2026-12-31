"""histoire.py: Vietnam, May 2024, final film: the best of the three trial versions (25 Dec 2026).
Thread: the pop-up book. At each stage: embroidered map or pop-up page, dive into the photo, photos held 3 to 5 s, ONE gag only. Three transitions: plie (page fold), coudre (map stitching), fondu (crossfade). No theatre, no flickering.
Durations are given in seconds and rounded to the nearest even number of beats; numbers = the photo selection (Vietnam-NNN), f6213 = DSCF6213."""
import json, math, os
from atelier import project
from atelier.core import photos
from atelier.core import engine
from atelier.core.montage import P, Chapter
from atelier.themes import lacquer_silk as a
from atelier.themes import painted_poster as b
from atelier.themes import popup_paper as c
from atelier.themes.popup_paper import Tirage, Herbier, Ondule, etiquette
from carte_vn import SUD
from scenes import FIN, DUREES, nom as _nom
R = json.load(open(project.D + "/work/rythme.json")); M = ["VN13a"]
JAZZ = ["DSCF6610", "DSCF6607", "DSCF6608", "DSCF6609"]
photos.FICH["nas237"] = "../nas/Vietnam selection/Vietnam-237.jpg"
b.REGL.update({n: (.86, .86, (1.42, 1.10, .92)) for n in JAZZ})
b.ANCRES.update({"MOI_20240521_111417": (.5, .487), "MOI_20240518_090423": (.5, .425)})
TETES = [((900 + x / .42) / 6240, (1500 + y / .42) / 4160, .135) for x, y in ((178, 105), (385, 175), (547, 145), (727, 90), (1390, 95), (1527, 150), (237, 440), (512, 340), (692, 335), (865, 330), (1050, 355), (1203, 335), (1382, 335), (1642, 325), (1800, 375))]
EXT = [(.145, .155), (.165, .137), (.2, .132), (.86, .177), (.895, .186), (.912, .212), (.855, .70), (.832, .855), (.81, .878), (.20, .895), (.155, .885), (.137, .86), (.140, .6)]; TROU = [(.21, .19), (.75, .225), (.70, .38), (.83, .42), (.80, .72), (.72, .78), (.43, .77), (.42, .66), (.25, .645), (.20, .67)]
COINS = ((.140, .127), (.917, .182), (.829, .886), (.137, .898))
Z1 = [([(0, .11), (.93, .04), (.965, .1), (1, .95), (1, 1), (.16, 1), (0, .2)], 255), ([(.09, .17), (.72, .125), (.76, .2), (.76, .35), (.9, .42), (.96, .75), (.88, .85), (.55, .87), (.50, .73), (.3, .74), (.2, .8)], 0)]; Z2 = [([(0, .06), (.85, 0), (1, 0), (1, 1), (.17, 1), (0, .3)], 255), ([(.09, .125), (.8, .05), (.8, .2), (.92, .37), (1, .36), (1, .82), (.62, .88), (.58, .73), (.3, .74), (.22, .80)], 0)]

def nom(x): return "DSCF" + x[1:] if x[0] == "f" and x[1:].isdigit() else _nom(x)
def mus(m): M[0] = m; return m
def pas(): return 60 / R[M[0]]["bpm"]
def T(s, pair=2): return max(pair, pair * round(s / pas() / pair))                                      # seconds -> beats
def TT(s): return math.ceil(s / pas() - .15)                                                              # at least this duration (3D scenes)
SENS = [0]; VIF = .82                                                                                   # photos shortened after review: 3 s, 4 s at most for groups
def TP(s): return T(min(4.1, max(2.9, s * VIF)), 1 if pas() > .6 else 2)
def ph(x, s=4., tr="coupe", dt=.6, z=None, **k):
    """full-frame photo; we move in, then pull back, gently; lieu = (Vietnamese, French)"""
    SENS[0] += 1; z = z or ((1.003, 1.055) if SENS[0] % 2 else (1.055, 1.003)); return P(Tirage(nom(x), z, **k), TP(s), tr, dt)
def he(xs, s=6., tr="coupe", dt=.6, **k): return P(Herbier([nom(x) for x in xs], **k), T(max(3.2 if len(xs) == 1 else 0, s * .8)), tr, dt)      # whole portrait photos, on the page of the book
class Page(c.Suite):
    """pop-up page; in 4K, the frames from visuels/<name>_4k, never an upscale"""
    def image(s, t, d, W, H, dessous=None):
        if W > 1920 and not s.nom.endswith("_4k"):
            assert c._nb(s.nom + "_4k") == c._nb(s.nom), s.nom; q = Page(s.nom + "_4k", s.fin); return q.image(t, d, W, H)
        return super().image(t, d, W, H)
def pop(n, tr="fondu", dt=.5): return P(Page(n, FIN.get(n)), TT(DUREES[n]), tr, dt)
def fin_(n, s=4.4, z=1.05, d=(0, 0), **k): v = FIN[n]; return P(Tirage(v.n, (1.003, z), d, c=v.c, **k), TP(s))   # the photo the camera has just entered
def ca(de, a_, titres, s, tr="coudre", dt=.8, **k): return P(a.CarteSoie(SUD, de, a_, titres=[titres] * max(1, a_ - de), **k), T(s), tr, dt)
GAIN = {"Titre": 0, "Saigon": 0, "Mékong": -2, "Marché flottant": 0.9, "Sa Đéc": 0, "La cascade": 0.5, "Đà Lạt": 0.2, "Rizières": 0, "Les chutes": 0.2, "Côn Đảo": 0.7, "La mer": 2, "Retour": 0.3, "Adieux": 3}          # dB per chapter: lively ones equal, calm ones a little softer
def film():
    SENS[0] = 0; L = []; add = lambda n, m0, l, **k: L.append(Chapter(n, M[0], m0, l, gain=GAIN[n], **k))
    mus("VN13a"); p = pas()
    add("Titre", 0, [P(a.Laque("laque", "Việt Nam", "tháng 5 năm 2024 · mai 2024"), T(9)),
        *[P(b.Generique(JAZZ, TETES[i:i + 5], p, decal=i // 5, par=4, tous=2), 14, "fondu" if i == 0 else "coupe", .6) for i in (0, 5, 10)]], fin=1.2)
    mus("VN14b"); p = pas()
    add("Saigon", 2, [pop("couv", "fondu", .8), fin_("couv", 4.6, lieu=("Thành phố Hồ Chí Minh", "Saigon, 10 au 15 mai"), coin="bg"),
        ph("004", 4.6), ph("f6010"), ph("012", 3.7), ph("056"), he(("032", "147", "118"), 6.5, "plie", .8), ph("084", 3.7, "plie", .8), ph("f6092"), ph("091", 3.7, d=(.03, 0)), ph("078"), ph("107", 4.6), ph("f6044", 4.), ph("156", 4.6)], fin=1.6)
    mus("VN18a"); p = pas()
    add("Mékong", 0, [ca(0, 5, ("Miền Tây", "le delta du Mékong"), 11.5, coudre=True),
        pop("mekong"), fin_("mekong", 4.8), ph("170"), ph("f6183", 4.4), ph("f6197", 3.6), ph("f6226", 4.4), he(("190", "195", "191"), 6.4, "plie", .8), ph("f6237", 4., "plie", .8), ph("f6273", 4.4)], entree=.8, fin=2.)
    mus("VN17a"); p = pas()
    add("Marché flottant", 4, [ph("f6348", 4.8, "fondu", .8, lieu=("Chợ nổi Cái Răng", "le marché flottant, 17 mai"), coin="hg"), ph("f6352"), ph("f6357", 3.6), ph("f6368", 3.6), P(a.Bambouseraie(nom("249"), ancre=(.5, .30)), T(8), "fondu", .6), ph("f6397"),
        ph("353", 5.6, "fondu", .8, c=(.485, .5), z=(1.0, 1.02), lieu=("Cần Thơ", "17 et 18 mai"), coin="bd"), ph("f6420", 4.), P(b.Duel(nom("334"), p * 2, (0, .46, .40), (.452, 1., .60)), 20), pop("volets"), fin_("volets", 5.2)], fin=1.6)
    mus("VN18b"); p = pas()
    add("Sa Đéc", 0, [ph("f6508", 4.8, "plie", .8, lieu=("Sa Đéc", "la maison de l’Amant, 19 mai"), coin="hg", d=(.03, 0)), ph("380", 3.6), P(b.Bascule([nom("400"), nom("401"), nom("402")], p, chute=6.5, haut=.67), 12), ph("f6550"), he(("406", "f6554"), 5.4, "plie", .8),
        he(("410",), 4.4, "plie", .8), P(b.Piano([[nom(x)] for x in ("f6565", "f6566", "f6567", "f6568")], p, [(0, 0), (1, 2), (2, 1), (3, 3)], noir=.17, tete=.52), 10), ph("f6580"), ph("414", 4.4, "fondu", .8), ph("f6595", 4.4), ph("f6591"), pop("folio"), ph("f6598", 4.6, "fondu", .6)], entree=.8, fin=2.)
    mus("VN13b")
    add("La cascade", 8, [ca(5, 9, ("Tây Nguyên", "les hauts plateaux"), 14), pop("cascade"), fin_("cascade", 5.2), ph("435", 4., d=(.02, 0)), he(("438", "437"), 5.6, "plie", .8)], fin=1.6)
    mus("VN14a"); p = pas()
    add("Đà Lạt", 8, [ph("461", 4.6, "plie", .8, lieu=("Đà Lạt", "Dalat, 20 et 21 mai"), coin="hd"), ph("458"), ph("460"), P(b.Vivante([nom("476"), "DAN_IMG_20240521_103044", nom("477"), "DAN_IMG_20240521_103051"], p, par=3, gamme=[0, 1, 2, 3], z=(1., 1.03)), 10),
        pop("gare"), fin_("gare", 4.6), ph("489", 3.7), P(b.Convoi([nom(x) for x in ("485", "495", "541", "543")], p * 2, essais=3, tous=2, taille=.80), 20),
        ph("501", 4.8, "plie", .8, lieu=("Chùa Linh Phước", "la pagode en mosaïque"), coin="hd"), ph("531"), ph("520"), ph("533"),
        ph("540", 4.8, "fondu", .8, lieu=("Biệt thự Hằng Nga", "la Maison folle"), coin="bd"), P(Ondule(nom("574"), .010), TP(4.4)), he(("562", "566"), 5.6), ph("593", 4.4, "plie", .8)], fin=1.6)
    mus("VN16a"); p = pas()
    add("Rizières", 0, [ph("631", 4.4, "fondu", .8, d=(.03, 0)), P(a.Suite("riziere"), TT(7.25), "fondu", .8), P(a.Vue(nom("621"), z=(1.0753, 1.10), ancre=(.50, .42)), TP(4.2), "fondu", .4),
        pop("lac"), fin_("lac", 4.6), ph("616", 4.4), ph("628", 3.6), ph("629", 4.4), he(("642",), 4.4), ph("641", 4.8), ph("646", 4.4)], entree=.8, fin=2.)
    mus("VN15a"); p = pas()
    add("Les chutes", 8, [ph("684", 4.8, "fondu", .8, lieu=("Thác Dray Nur", "les chutes, 23 mai"), coin="hd"), pop("roue"), fin_("roue", 5.2, d=(.05, 0)), he(("694", "705"), 5.6),
        P(b.CadreFixe(["MOI_20240524_092620", "MOI_20240524_092637", "MOI_20240524_092732"], p, (Z1, Z2, [(EXT, 255), (TROU, 0)]), COINS, TROU, ref=2, par=6, secours=[0, 2, 1], sauf={2: (((.76, .725), (.90, .725), (.90, .83), (.76, .83)), ((.08, .70), (.19, .70), (.19, .83), (.08, .83)))}), 18, "fondu", .5),
        he(("609", "726", "732"), 6.4), ph("742", 3.6), ph("661", 4.), ph("780", 5.2)], fin=1.6)
    mus("VN16b")
    add("Côn Đảo", 0, [ca(9, 11, ("Côn Đảo", "l’archipel"), 10), pop("iles"), fin_("iles", 4.8), ph("799", 4.8, "fondu", 1.), ph("822", 5.6, "fondu", 1., lieu=("Nhà tù Côn Đảo", "l’ancien bagne"), coin="hd"), ph("829", 4.8, "fondu", 1.), ph("811", 4.8, "fondu", 1., z=(1., 1.03)), ph("817", 5.6, "fondu", 1., z=(1., 1.02))], entree=.8, fin=2.5)
    mus("VN15b"); p = pas()
    add("La mer", 4, [ph("865", 4.4, "fondu", 1., d=(.03, 0)), ph("858"), ph("859", 3.6), P(a.Coffret([nom(x) for x in ("860", "861", "862", "846")], pas=p * 2, plonge=.56), T(9), "plie", .8), he(("872", "875", "878"), 6.4, "plie", .8), ph("847"), ph("788", 3.6), ph("840", 4.4), ph("841"), ph("842", 5.2, c=(.455, .5), z=(1., 1.02)), ph("891", 3.6), he(("890",), 4.4), ph("893", 6., "fondu", 1., z=(1., 1.06))], fin=5.)
    mus("VN17b")
    add("Retour", 4, [ca(11, 12, ("Sài Gòn", "Saigon"), 7), ph("902", 4.8, "fondu", .8, lieu=("Thành phố Hồ Chí Minh", "Saigon, 28 au 30 mai"), coin="hg"), ph("903"), ph("906", 3.7), he(("967", "968", "969"), 6.4, "plie", .8), ph("972", 4.4, "plie", .8), ph("896", 4.8), ph("982", 3.7), ph("995", 3.7), ph("992", 4.4)], fin=2.)
    mus("VN16a")
    add("Adieux", 56, [P(a.Suite("lanternes", debut=28), TT(9.9), "fondu", 1.2), P(b.Vivante(JAZZ, pas(), par=3, gamme=[0, 1, 2, 3], z=(1., 1.04)), T(9.6), "fondu", 1.2), pop("ferme", "fondu", 1.)], entree=.8, fin=5.)
    return L
