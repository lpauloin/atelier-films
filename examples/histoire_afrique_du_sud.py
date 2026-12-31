"""histoire.py: the film, shot by shot. Durations in music beats (1 beat ~ 0.53 s)."""
from atelier.core.montage import *
BLANC = (245, 250, 255); OR = (70, 170, 255)
def soleil(o, t, re): return bloom(rays(o, t=t, force=.75), .45)
def titre(txt, y=.56, taille=.34, coul=BLANC, sous=None, retard=.3):
    def f(o, t, re):
        o = write_text(o, txt, .5, y, taille, "gros", coul, t=t - retard, sortie=re - .15, inter=.01)
        return write_text(o, sous, .5, y + taille * .42 + .05, .034, "demi", coul, t=t - retard - .7, sortie=re - .15, inter=.35, pas=.02) if sous else o
    return f
def titre2(o, t, re):
    o = write_text(o, "AFRIQUE", .735, .33, .21, "gros", BLANC, t=t - .3, sortie=re - .15, inter=.02); o = write_text(o, "DU SUD", .735, .53, .21, "gros", BLANC, t=t - .55, sortie=re - .15, inter=.045)
    return write_text(o, "PRÉNOM  &  PRÉNOM   ·   OCTOBRE 2022", .735, .625, .030, "demi", BLANC, t=t - 1.3, sortie=re - .15, inter=.22, pas=.02)
def carte(visuel, txt, sous, temps=8, hz=.64, tr="fondu"):
    def d(o, t, re):
        o = write_text(o, txt, .5, .30, .20, "gros", BLANC, t=t - .25, sortie=re - .2, inter=.02); return write_text(o, sous, .5, .43, .034, "demi", BLANC, t=t - .9, sortie=re - .2, inter=.35, pas=.02)
    return P(Visual(visuel, hz), temps, tr, dt=.7, dessus=d, grains=.25)
def ph(n, b=8, sens="avant", nom=None, tr="coupe", cadre=None, force=1., plat=False, cote="g", **k):
    v = Photo(n, cadre, sens, force, plat=True) if plat else Dolly(n, cadre, sens, force); return P(v, b, tr, nom=nom, cote=cote, **k)
def vid(n, debut, b=8, nom=None, tr="coupe", vitesse=1., **k): return P(Video(n, debut, b * .56 * vitesse + 1.2, vitesse), b, tr, nom=nom, **k)
def raf(ns, b, par=2, nom=None, tr="coupe", cadre=None, **k):
    """burst: same framing for all, one image every `par` beats"""
    return P(Burst([Photo(n, cadre, "avant", .5, plat=True) for n in ns], [i * par * .535 for i in range(len(ns))]), b, tr, nom=nom, **k)
def mur(cases, b=8, nom=None, tr="coupe", cadres=None, **k):
    """split screen: cases = [(n, x, y, w, h, entry (beats), direction)]"""
    return P(Split([(Photo(n, cadres(n, .24) if cadres else None, "avant", .6, plat=True), x, y, w, h, e * .535, s) for n, x, y, w, h, e, s in cases]), b, tr, nom=nom, **k)

def tel(n): return "Portable/" + n
def ouverture():
    return Chapter("Aube", "1_Aube_a", 0, [
        ph(2747, 12, plat=True, dessus=lambda o, t, re: write_text(soleil(o, t, re), "PARC KRUGER  ·  5 H 40", .5, .88, .030, "demi", BLANC, t=t - 2.2, sortie=re - .3, inter=.4, pas=.03, ombre=.3)),
        ph(2720, 8, "droite", tr="fondu", dt=1.0), ph(2725, 8, "avant", tr="fondu", dt=.8), ph(2727, 8, "gauche", tr="fondu", dt=.8, plat=True),
        ph(3728, 8, plat=True, tr="fondu", dt=.8, dessus=soleil), ph(2736, 8, "haut", tr="fondu", dt=.8), ph(3512, 12, plat=True, tr="fondu", dt=.8, dessus=soleil, grains=.3),
        ph(3093, 16, "arriere", tr="soleil", dt=.6, texte=titre2),
        ph(3808, 4, tr="zoom", dt=.3), ph(3335, 4, "droite"), ph(3689, 4), ph(3757, 4), ph(3081, 4, "gauche"), ph(3452, 4), ph(3525, 4), ph(2627, 4),
        ph(3738, 4, "droite"), ph(3792, 4, "gauche"), ph(3566, 4), ph(3837, 8)], fin=1.5)
def terre_rouge():
    return Chapter("Terre rouge", "2_Piste_a", 0, [
        carte("piste", "TERRE ROUGE", "MARLOTH PARK  ·  AUX PORTES DU KRUGER"), ph(tel("IMG-20221014-WA0013.jpeg"), 4, plat=True, tr="fondu", dt=.5),
        ph(2465, 8, "droite", "COBE À CROISSANT", tr="glisse"), ph(2469, 8, "gauche", "GRAND KOUDOU"), ph(2538, 8, "avant"),
        mur([(2595, 0, 0, .5, 1, 0, "b"), (2593, .5, 0, .5, .5, 1, "d"), (2836, .5, .5, .5, .5, 2, "d")], 12, "GUIB  ·  IMPALA"),
        ph(3081, 8, "droite", "ZÈBRE DE BURCHELL", tr="glisse-"), ph(3643, 8, "gauche"), ph(3755, 8, plat=True),
        ph(2668, 8, "avant", "GNOU BLEU"), ph(3987, 8, "droite", "PHACOCHÈRE"),
        ph(2627, 8, "avant", "GIRAFE", tr="monte"), ph(2656, 8, "droite"),
        mur([(3763, 0, 0, .34, 1, 0, "b"), (3776, .34, 0, .32, 1, 1, "h"), (3639, .66, 0, .34, 1, 2, "b")], 12), vid(3247, 6, 8),
        ph(2904, 4, "droite", "CHOUCADOR", tr="zoom", dt=.3), ph(2935, 4, "gauche"), vid(2526, 3, 8, "TISSERINS"),
        ph(2969, 8, "avant", "VERVET", tr="glisse"), ph(2740, 8), ph(3415, 4, "droite", "BABOUIN CHACMA"), ph(3429, 4), ph(3792, 8, "gauche"),
        ph(3738, 8, "droite", "CALAO TERRESTRE"), ph(3678, 8, "gauche", "TORTUE LÉOPARD"), ph(3109, 8, plat=True, tr="fondu", dt=.8)], fin=1.5)
def geants():
    return Chapter("Géants", "3_Geants_b", 0, [
        carte("riviere", "GÉANTS", "LE PEUPLE DES ÉLÉPHANTS", 16), ph(3511, 8, plat=True, tr="fondu", dt=.9, dessus=soleil), ph(2788, 8, "avant", tr="fondu", dt=.8),
        ph(2766, 8, "avant", "ÉLÉPHANT D'AFRIQUE", texte=None), ph(2855, 8, "droite"), vid(2854, 20, 16), ph(2804, 8, "avant"), ph(2807, 4), ph(2806, 4),
        ph(3053, 8, "droite", tr="glisse"), ph(3055, 8, "gauche"), vid(3873, 1, 8), ph(3405, 4), ph(3407, 4), vid(3412, 4, 12),
        raf([3768, 3769, 3770, 3771, 3772, 3773], 12, 2, tr="soleil", dessus=soleil), ph(3746, 8), ph(2861, 8, "droite"), ph(3870, 8, "gauche"), ph(3867, 8),
        raf([3684, 3685, 3686, 3687, 3688, 3689, 3690, 3691], 8, 1, tr="zoom", dt=.3), ph(3691, 12, "avant", texte=titre("GÉANTS", .60, .50)), ph(3433, 12, plat=True, tr="fondu", dt=1., dessus=soleil)], fin=2.)
def fauves():
    return Chapter("Fauves", "4_Fauves_b", 0, [
        carte("nuit", "FAUVES", "CEUX QUI CHASSENT", 16), ph(3517, 8, plat=True, tr="fondu", dt=.8), ph(3802, 8, plat=True, tr="fondu", dt=.8),
        ph(3331, 4, nom="LÉOPARD", tr="zoom", dt=.3), ph(3340, 4), ph(3344, 4), ph(3347, 4), vid(3349, 0, 8), ph(3335, 12, "droite", texte=titre("FAUVES", .55, .50)),
        ph(3450, 4, "avant", "HYÈNE TACHETÉE", tr="glisse"), ph(3452, 4), ph(3454, 4), ph(3456, 4), vid(3443, 6, 8), ph(3753, 8, "droite"),
        ph(3542, 8, "avant", "LION", tr="monte"), ph(3543, 4), ph(3544, 8, "gauche"), ph(3547, 4),
        ph(3807, 8, "droite", "LIONCEAUX", tr="fondu", dt=.8), ph(3808, 8), ph(3828, 8, "gauche"), ph(3836, 4), ph(3837, 4), ph(3832, 8), ph(3829, 12, "avant")], fin=2.)
def eau():
    return Chapter("Au fil de l'eau", "2_Piste_b", 8, [
        ph(3566, 16, "avant", tr="fondu", dt=.9, texte=titre("AU FIL DE L'EAU", .34, .17, BLANC, "RIVIÈRES SABIE ET CROCODILE")),
        vid(3558, 2, 8, "HIPPOPOTAME"), ph(3466, 8, "avant", cadre=(.02, .22, .62)), ph(2960, 8, "droite"),
        ph(2880, 8, "gauche", "CROCODILE DU NIL", tr="glisse"), ph(3560, 8, "avant"),
        ph(3525, 8, "avant", "BUFFLE D'AFRIQUE", tr="zoom", dt=.3), ph(3710, 8, "droite"), ph(3701, 8, plat=True),
        ph(3575, 8, "avant", "COBE À CROISSANT", tr="monte-"), ph(3757, 8),
        mur([(3555, 0, 0, .5, .5, 0, "g"), (3843, .5, 0, .5, .5, 1, "d"), (3498, 0, .5, .5, .5, 2, "g"), (3942, .5, .5, .5, .5, 3, "d")], 12, "AIGRETTE  ·  HÉRON  ·  BATELEUR  ·  CALAOS"),
        ph(3586, 4, nom="SCINQUE"), ph(3661, 4, nom="VARAN"), ph(3968, 8, "avant", "IMPALAS"), ph(3938, 8, "droite", "GNOUS"),
        ph(3727, 8, "gauche", tr="fondu", dt=.8, plat=True, dessus=soleil), ph(3239, 8, plat=True, tr="fondu", dt=.8, dessus=soleil), ph(3796, 8, plat=True, tr="fondu", dt=1.)], fin=2.)
BAL = json.load(open(D + "/work/baleines.json"))
def bal(n, l=.34):
    x, y, _ = BAL[str(n)]; cx, cy = x + .12, y + .1012; return (min(1 - l, max(0, cx - l / 2)), min(1 - l * .845, max(0, cy - l * .4225)), l)
def ocean():
    return Chapter("Océan", "5_Ocean_a", 4, [
        carte("ocean", "OCÉAN", "DE LA ROUTE DES JARDINS À HERMANUS", 16, .60), ph(3997, 8, "droite", plat=True, tr="fondu", dt=.9), ph(3999, 8, plat=True, tr="fondu", dt=.8),
        ph(4010, 8, "gauche", plat=True, tr="fondu", dt=.8), ph(4072, 8, plat=True, tr="fondu", dt=.8),
        vid(4092, 11.5, 8, tr="zoom", dt=.3), raf([4021, 4022, 4023, 4024], 8, 2), ph(4090, 4, plat=True), ph(4006, 4, plat=True),
        vid(4008, 8.5, 12), ph(4009, 8, "avant"), ph(4078, 8, "avant", tr="glisse"),
        ph(4081, 4, plat=True, tr="fondu", dt=.5), ph(4096, 4, plat=True),
        ph(4111, 8, "haut", plat=True, tr="monte"), ph(4105, 8, plat=True), vid(4108, 2, 8),
        ph(4149, 8, "avant", plat=True, tr="zoom", dt=.3),
        mur([(4155, 0, 0, .34, 1, 0, "b"), (4161, .34, 0, .33, 1, 1, "h"), (4165, .67, 0, .33, 1, 2, "b")], 12), ph(4168, 8, plat=True, dessus=soleil),
        ph(4124, 8, "avant", "GOÉLAND DOMINICAIN", tr="glisse"), ph(4127, 8), ph(4282, 4, plat=True, tr="zoom", dt=.3), ph(4286, 4, plat=True), ph(4287, 8, plat=True),
        ph(4133, 8, "avant", "CORMORAN"), ph(4205, 8, "avant", "DAMAN DES ROCHERS"), ph(4175, 4), ph(4184, 4), ph(4208, 8, "droite"),
        mur([(4212, 0, 0, .5, .5, 0, "g"), (4214, .5, 0, .5, .5, 1, "d"), (4223, 0, .5, .5, .5, 2, "g"), (4237, .5, .5, .5, .5, 3, "d")], 16, "BALEINES FRANCHES AUSTRALES  ·  HERMANUS", tr="fondu", dt=.8, cadres=bal),
        P(Burst([Photo(n, bal(n), "avant", .4, plat=True) for n in (4222, 4223, 4236, 4237, 4244, 4245)], [i * 2 * .52 for i in range(6)]), 12),
        ph(4437, 8, plat=True, tr="fondu", dt=.8), ph(4460, 8, plat=True), ph(4514, 8, plat=True), ph(4508, 8, plat=True), raf([4510, 4511], 8, 4),
        raf([4663, 4664, 4665], 8, 2), ph(4662, 12, plat=True, nom="BALEINE FRANCHE AUSTRALE"), ph(4689, 8, "avant", plat=True),
        ph(4288, 8, "droite", plat=True, tr="fondu", dt=.8), ph(4194, 8, plat=True, tr="fondu", dt=.9, dessus=soleil), ph(4197, 8, plat=True, tr="fondu", dt=.9, dessus=soleil),
        ph(4198, 8, plat=True, tr="fondu", dt=.9, dessus=soleil), ph(4199, 8, plat=True, tr="fondu", dt=1.)], fin=2.5)
def final():
    def fin(o, t, re):
        o = write_text(o, "AFRIQUE DU SUD", .5, .30, .13, "gros", BLANC, t=t - 1., sortie=re - .6, inter=.06, pas=.05)
        return write_text(o, "PRÉNOM  &  PRÉNOM   ·   OCTOBRE 2022", .5, .40, .030, "demi", BLANC, t=t - 2.4, sortie=re - .6, inter=.3, pas=.025)
    g = [3808, 3335, 3689, 3757, 4460, 2627, 3525, 4124, 3837]
    g = [3808, 3335, 3689, 3757, 4662, 2627, 5113, 4932, 3837]
    return Chapter("Final", "1_Aube_b", 72, [
        ph(2725, 8, "avant", tr="fondu", dt=1.2, dessus=titre("DEUX AMIS", .82, .11, BLANC, "ET DES MILLIERS DE KILOMÈTRES", retard=.8)), ph(tel("20221104_163507.jpg"), 8, plat=True, tr="fondu", dt=.8, cadre=(0, .03, 1)),
        ph(tel("20221031_130153.jpg"), 8, plat=True, tr="fondu", dt=.8, cadre=(0, .03, 1)), ph(tel("IMG-20221110-WA0010.jpeg"), 8, plat=True, tr="fondu", dt=.8),
        ph(4009, 4, tr="zoom", dt=.3), ph(5062, 4), ph(4155, 4), ph(tel("20221108_101659.jpg"), 4, plat=True, cadre=(0, .12, 1)),
        mur([(tel("20221108_183822.jpg"), 0, 0, .5, .5, 0, "g"), (tel("IMG-20221015-WA0001.jpg"), .5, 0, .5, .5, 1, "d"), (tel("20221031_101515.jpg"), 0, .5, .5, .5, 2, "g"), (tel("20221102_164641.jpg"), .5, .5, .5, .5, 3, "d")], 8),
        mur([(n, (i % 3) / 3, (i // 3) / 3, 1 / 3, 1 / 3, i, "gdhb"[i % 4]) for i, n in enumerate(g)], 16),
        vid(3349, 0, 8), ph(3829, 8, "avant"),
        mur([(5100, 0, 0, .40, 1, 0, "b"), (4198, .40, 0, .60, 1, 1, "d")], 8, tr="fondu", dt=.6),
        ph(4197, 12, plat=True, tr="fondu", dt=1.2, dessus=soleil), ph(4199, 12, plat=True, tr="fondu", dt=1.2),
        ph(5320, 16, plat=True, tr="fondu", dt=1.5, force=.6, dessus=fin), P(Black((6, 6, 8)), 8, "fondu", dt=1.5)], fin=4.5)
def cap():
    def t(o, t_, re): return write_text(write_text(o, "VERS LE CAP", .5, .45, .16, "gros", BLANC, t=t_ - .5, sortie=re - .2, inter=.04, ombre=.25), "FRANSCHHOEK  ·  ROBBEN ISLAND  ·  BONNE-ESPÉRANCE", .5, .56, .030, "demi", BLANC, t=t_ - 1.4, sortie=re - .2, inter=.3, pas=.02)
    return Chapter("Le Cap", "5_Ocean_b", 0, [
        P(Video(4825, 15, 10.5), 16, "fondu", dt=1., dessus=t), ph(4806, 8, "droite", plat=True, tr="fondu", dt=.8), ph(4801, 8, plat=True, tr="fondu", dt=.8),
        mur([(4809, 0, 0, .30, 1, 0, "b"), (4815, .30, 0, .70, 1, 1, "d")], 8, tr="fondu", dt=.6), ph(4690, 8, plat=True, tr="fondu", dt=.8), ph(4839, 8, "gauche", plat=True, tr="fondu", dt=.8), ph(4840, 8, plat=True, tr="fondu", dt=.8),
        ph(4844, 8, plat=True, tr="zoom", dt=.3, nom="ROBBEN ISLAND"), ph(4902, 8, plat=True, tr="fondu", dt=.6), ph(4903, 8, plat=True, tr="fondu", dt=.6), ph(4909, 8, "droite", plat=True, tr="fondu", dt=.6),
        ph(4932, 8, "avant", "OTARIE À FOURRURE", tr="glisse"), ph(4956, 4), vid(4936, 3, 8),
        ph(4983, 4, plat=True, tr="zoom", dt=.3), ph(5233, 4, plat=True), ph(5218, 4, plat=True), ph(5294, 4, plat=True), ph(4995, 8, "droite", plat=True, nom="HOUT BAY"), ph(5007, 8, "avant", "AGAME"), ph(5009, 4, plat=True), ph(5022, 4, plat=True),
        ph(5028, 8, "avant", plat=True, tr="glisse"), ph(5030, 4, plat=True), ph(5064, 8, "avant", "BONTEBOK"), ph(5070, 8, "droite", "AUTRUCHES"), ph(5075, 4, "gauche"),
        ph(5093, 8, "avant", plat=True, nom="CAP DE BONNE-ESPÉRANCE", tr="monte"), ph(5097, 8, plat=True),
        ph(5113, 8, "avant", "MANCHOT DU CAP", tr="zoom", dt=.3, cadre=(.10, 0, .90)), ph(5161, 8), ph(5326, 4, plat=True), ph(5342, 4), ph(5376, 8, "avant", plat=True), ph(5390, 4, plat=True),
        ph(5177, 8, plat=True, tr="fondu", dt=.6), ph(5306, 8, "droite", plat=True, tr="fondu", dt=.8), ph(5196, 8, plat=True, tr="fondu", dt=.9)], fin=2.5)
def film(): return [ouverture(), terre_rouge(), geants(), eau(), fauves(), ocean(), cap(), final()]
