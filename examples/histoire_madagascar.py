"""histoire.py: Madagascar, October 2012 — a report from the bush, shot by shot. Durations in music beats."""
from atelier.core.montage import *
from atelier.themes.printed_cloth import *
SENS = ["avant", "droite", "haut", "gauche", "arriere", "droite", "avant", "gauche", "bas"]; _k = [0]
COULS = [LAG, MAN, LAT, FEU, IND]; _c = [0]; BPM = [128.]
def ph(n, b=4, sens=None, lieu=None, tr="coupe", cy=None, cx=None, force=1., **k):
    """full-frame photo with a tracking move; lieu = caption banner. A portrait photo is shown whole, as a print. The framing stays centred on the faces."""
    w, hh = taille(n)
    if hh > w * 1.05 or coupe(n, 16 / 9, 1.05): _c[0] += 1; return tir([n], b, COULS[_c[0] % 5], _c[0] % 3, tr if tr != "coupe" else "tombe", dt=.3)
    if sens is None: sens = SENS[_k[0] % len(SENS)]; _k[0] += 1
    if sujet(n):
        ax, ay = cadrage(n, 16 / 9); cx = ax if cx is None else cx; cy = ay if cy is None else cy; force = min(force, .5)
        if sens in ("haut", "bas"): sens = "avant"
    d0 = k.pop("dessus", None); d = (lambda o, t, re: bandeau(d0(o, t, re) if d0 else o, lieu, t, re)) if lieu else d0
    return P(Slide(F(n), sens, force, .5 if cy is None else cy, .5 if cx is None else cx), b, tr, dessus=d, **k)
def vid(nom, b=4, debut=0., vitesse=1., lieu=None, tr="coupe", son=None, **k):
    """video passage; son = gain in dB of the original sound (None = silent)"""
    br = k.pop("bruit", (f"work/clips/{nom}.wav", debut, son) if son is not None else None)
    return P(Vid(nom, debut, vitesse, k.pop("zoom", 1.03)), b, tr, dessus=(lambda o, t, re: bandeau(o, lieu, t, re)) if lieu else None, bruit=br, **k)
def animal(n, nom, b=8, sens="avant", tr="coupe", **k):
    """featured animal: sharp, background softened (no layer is moved, so no halo); its name in a readable banner"""
    return P(Vedette(F(n), sens, 1.0), b, tr, dessus=lambda o, t, re: bandeau(o, nom, t, re, LAT), **k)
def tir(ns, b=4, coul=LAG, k=1, tr="coupe", **kw):
    """whole portrait photos, laid down like prints"""
    return P(Tirages(ns if isinstance(ns, (list, tuple)) else [ns], coul, k, pas=.4), b, tr, **kw)
def carton(coul, titre, sous=None, els=(), b=8, k=0, tr="coupe", ctitre=MAN, **kw): return P(Carton(coul, titre, sous, els, k, ctitre), b, tr, **kw)
def collage(coul, sujets, titre=None, b=8, k=1, tr="coupe", tpos=(.5, .13, .10), **kw): return P(Collage(coul, sujets, titre, k, tpos=tpos), b, tr, **kw)

def itasy():
    return Chapter("Tonga soa", "MA1_a", 0, [
        carton(LAT, "MADAGASCAR", "OCTOBRE 2012", [("planche1_0", .80, .52, .62, 0), ("planche1_2", .66, .68, .30, 0)], 12),
        vid("maisons", 8, 0, lieu="LAC ITASY", son=-14), ph("ANTr_DSC_0860", 4, "haut"), ph("MIN_P1060549", 4, "droite"), vid("g02", 6, 5., tr="frise"), tir(["LAU_IMG_0237", "MARg_MP-1019290"], 6, MAN, 0, tr="tombe", dt=.35), ph("PIE_P1040130", 4, "droite"),
        ph("MARg_MP-1019297", 4, "gauche"), vid("geyser", 6, 2., son=-12), ph("EMI_P1070060", 4, "avant", tr="eclair", dt=.3), tir(["EMI_P1060985", "EMI_P1060997", "EMI_P1070036"], 8, LAG, 1, tr="tombe", dt=.35),
        animal("MARp_MP-1019242", "CAMÉLÉON", 8, tr="frise-", dt=.5), ph("MIN_P1060578", 4, "gauche"), tir(["EMI_P1060955"], 4, LAT, 2, tr="tombe", dt=.3), ph("ANT_DSC_0844", 4, "droite"), ph("ANTr_P1040051", 4, "avant"), ph("EMI_P1060922", 4, "avant"),
        carton(LAG, "LA PISTE", "CAP À L'OUEST", [("paire_zebu_taxi_1", .80, .52, .58, 0)], 8, 2),
        vid("g10", 4, .5, son=None, tr="frise", dt=.5), vid("g12", 8, .5), ph("ANTr_DSC_1006", 6, "avant"), ph("MIN_P1060680", 4, "droite"), ph("EMI_P1070113", 4, "avant"), vid("pickup", 6, 14., son=-10),
        ph("ANT_DSC_1008", 4, "gauche"), ph("ANT_DSC_1012", 4, "avant"), tir(["EMI_P1070126", "EMI_P1070100", "MARg_MP-1019340"], 8, MAN, 2, tr="tombe", dt=.35), ph("MARg_MP-1019396", 4, "droite", tr="eclair2", dt=.3), ph("LAU_IMG_0275", 4, "avant", cy=.3), ph("ANT_DSC_0965", 4, "haut"),
        collage(LAT, [("ANTr_DSC_1438", .30, .47, .82, -2.), ("ANT_DSC_1434", .73, .48, .76, 2.)], None, 8, tr="tombe", dt=.35)], fin=1.5)
def M(forme, ns, b=8, tr="coupe", pas=1, **k):
    """wall of images: the cells arrive one after the other, on the beats"""
    if any(coupe(n, f[2] * 16 / (f[3] * 9), 1.1) for n, f in zip(ns, FORMES[forme])) and len(ns) <= 3: _c[0] += 1; return tir(ns, b, COULS[_c[0] % 5], _c[0] % 3, tr if tr != "coupe" else "tombe", **({"dt": .3} | k))
    for n, f in zip(ns, FORMES[forme]):
        if coupe(n, f[2] * 16 / (f[3] * 9), 1.1): print("!! visage peut-être coupé dans un mur :", n)
    return P(mur([(n,) + f for n, f in zip(ns, FORMES[forme])], pas * 60 / BPM[0]), b, tr, **k)
def gel(nom, debut, apres, b=8, coul=LAG, k=1, legende=None, tr="coupe", **kw): return P(Souvenir(nom, debut, apres, coul, k, legende), b, tr, **kw)
def route(vers, b=8, veh="paire_zebu_taxi_1", coul=LAG, tr="frise", **kw): return P(Route(vers, coul, veh), b, tr, dt=.5, **kw)
def visages_mur(ns, c, r, b, coul=IND, titre=None, tr="coupe", **kw): return P(Mosaique(ns, c, r, 60 / BPM[0], coul, titre), b, tr, **kw)

def terre_rouge():
    BPM[0] = 98.5
    return Chapter("Terre rouge", "MA2_b", 0, [
        route("TERRE ROUGE", 6, "paire_velo_marche_1", tr="coupe"), carton(LAT, "TERRE ROUGE", "À PIED DANS LES COLLINES", [("paire_rizieres_pickup_0", .80, .50, .46, 0)], 8, 1, tr="tombe", dt=.35),
        vid("g17", 4, 0, lieu="LES LAVAKAS", tr="frise", dt=.5), ph("LAU_IMG_0340", 4, "avant"), vid("g20", 4, .5), ph("LAU_IMG_0379", 4, "droite"), ph("LUC_P1060368", 2, "avant"), ph("LUC_P1060366", 2, "avant"), vid("g21", 6, 1.),
        M("3v", ["EMI_P1070174", "CAR_Photos (29)", "EMI_P1070163"], 6, tr="eclair", dt=.3), ph("LAU_IMG_0382", 4, "gauche"), vid("g19", 4, 0), ph("MIN_P1060900", 4, "avant"), vid("g23", 6, 1.), ph("LAU_IMG_0328", 2, "avant"), ph("LAU_IMG_0331", 2, "droite"),
        animal("LUC_P1060420", "LÉZARD", 6, tr="frise-", dt=.5), M("h+v", ["EMI_P1070263", "LAU_IMG_0407"], 6), ph("LAU_IMG_0397", 4, "avant"), vid("g26", 4, 0), vid("g13", 6, .5, tr="eclair2", dt=.3), ph("PIE_P1040324", 4, "avant"),
        ph("LAU_IMG_0398", 4, "droite"), tir(["PIE_P1040333", "MIN_P1060892", "EMI_P1070259"], 6, LAT, 2, tr="tombe", dt=.35), vid("g28", 4, 0), ph("LUC_P1060428", 4, "avant"), ph("MIN_P1060859", 4, "gauche"), vid("g22", 4, 0, .8, tr="fondu", dt=.6)], fin=1.5)
def veillee():
    BPM[0] = 83.1
    return Chapter("La veillée", "MG9_a", 0, [
        vid("chant_porteurs", 12, 2., son=-2, lieu="LA VEILLÉE : LES PORTEURS CHANTENT"), vid("chant_porteurs", 12, 16., son=-2), vid("g31", 6, 2., tr="fondu", dt=.6)], fin=1.5, gain=-9.)
def manambolo():
    BPM[0] = 91.9; can = ("work/sons/canoe.wav", 0., -7)
    return Chapter("Manambolo", "MG3_b", 0, [
        route("MANAMBOLO", 6, "paire_boutre_pirogue_1", tr="coupe"), carton(LAG, "MANAMBOLO", "TROIS JOURS SUR LE FLEUVE", [("paire_boutre_pirogue_1", .80, .52, .36, 0)], 8, 0, tr="tombe", dt=.35),
        vid("g33", 4, 0, tr="frise", dt=.5), vid("g36", 3, 0), gel("g37", 0, 1.1, 5, MAN, 2), M("3v", ["EMI_P1070392", "EMI_P1070365", "EMI_P1070360"], 6), vid("g38", 4, 2.), vid("g41", 4, .5, lieu="LE MANAMBOLO", bruit=can), ph("LUC_P1060490", 4, "avant"),
        vid("g43", 6, 1., bruit=("work/sons/canoe.wav", 6., -7)), ph("MARg_MP-1019605", 4, "droite"), vid("g44", 4, 0), ph("MIN_P1070281", 4, "avant"), vid("canoe", 6, 4., son=-7), ph("LUC_P1060497", 2, "avant"), ph("EMI_P1070492", 2, "gauche"), vid("g45", 3, 0),
        animal("MARp_MP-1019686", "LIBELLULE", 5, tr="frise-", dt=.5), vid("g46", 4, 0), vid("g47", 4, 0), tir(["EMI_P1070347", "EMI_P1070370", "EMI_P1070368"], 8, MAN, 0, tr="tombe", dt=.3), ph("EMI_P1070362", 4, "avant"), vid("g48", 4, .5),
        ph("MARg_MP-1019580", 4, "avant"), ph("EMI_P1070454", 4, "droite"), tir(["LAU_IMG_0510", "LAU_IMG_0566", "MARg_MP-1019587"], 6, LAG, 1, tr="tombe", dt=.35),
        vid("g52", 6, 0, lieu="LES GORGES", tr="frise", dt=.5), vid("g53", 4, 0), vid("g63", 4, 0), vid("g62", 4, .5), vid("g56", 6, 1., tr="eclair2", dt=.3), vid("g57", 7, 4.3), vid("g59", 2, 0, .7), vid("g60", 4, 0), vid("g61", 4, 3.), ph("LAU_IMG_0580", 4, "avant"),
        vid("g50", 6, 2., lieu="L'ORAGE", tr="fondu", dt=.6), vid("g51", 4, 0), vid("orage_bivouac", 8, 6., son=-6), tir(["LAU_IMG_0428"], 5, IND, 1, tr="tombe", dt=.3), tir(["MIN_P1070294"], 5, LAT, 1, tr="eclair", dt=.3), tir(["MIN_P1070295"], 5, LAG, 2, tr="tombe", dt=.3), vid("g39", 6, 0, .9, tr="fondu", dt=.6)], fin=1.8)
def tsingy():
    BPM[0] = 122.7
    return Chapter("Tsingy", "MA5_a", 0, [
        route("TSINGY", 8, "paire_rizieres_pickup_1", tr="coupe"), carton(IND, "TSINGY", "LA FORÊT DE PIERRE", [("paire_pirogue_tsingy_1", .80, .52, .56, 0)], 8, 2, tr="tombe", dt=.35),
        vid("tsingy_pano", 8, 2., lieu="TSINGY DE BEMARAHA", son=-16, tr="frise", dt=.5), vid("g67", 8, 0), ph("ANTr_DSC_1096", 4, "droite"), ph("CAR_Photos (40)", 4, "avant"), ph("ANT_DSC_1104", 4, "avant"),
        M("3v", ["LAU_IMG_0679", "ANT_DSC_1115", "LAU_IMG_0677"], 8, tr="eclair", dt=.3), ph("ANT_DSC_1102", 4, "gauche"), M("4v", ["MARg_MP-1019806", "EMI_P1070592", "EMI_P1070597", "LUC_P1060585"], 8), ph("LAU_IMG_0660", 4, "avant"), ph("LAU_IMG_0662", 4, "avant"),
        ph("EMI_P1070664", 4, "avant"), M("3v", ["LAU_IMG_0661", "MARg_MP-1019879", "LAU_IMG_0706"], 6), ph("LAU_IMG_0680", 4, "droite"), tir(["EMI_P1070667", "EMI_P1070646", "LAU_IMG_0612"], 8, IND, 0, tr="tombe", dt=.35),
        ph("MIN_P1070439", 8, "avant", tr="eclair2", dt=.3), animal("ANT_DSC_1141", "LÉMURIEN", 8, tr="frise-", dt=.5), ph("LAU_IMG_0666", 4, "avant"), ph("MIN_P1070457", 4, "avant"),
        ph("PIE_P1040564", 4, "avant"), ph("ANT_DSC_1028", 8, "droite", tr="fondu", dt=.5)], fin=1.5)
def kirindy():
    BPM[0] = 126.
    return Chapter("Kirindy", "MG7_a", 0, [
        route("KIRINDY", 8, "paire_rizieres_pickup_1", tr="coupe"), carton(FEU, "KIRINDY", "LA FORÊT DES LÉMURIENS", [("paire_lemuriens_instruments_0", .80, .52, .56, 0)], 8, 1, tr="tombe", dt=.35),
        vid("g71", 6, 0, lieu="LE BAC", tr="frise", dt=.5), vid("g73", 6, 0), gel("g72", 0, 1.0, 8, LAT, 2), vid("g74", 4, 0), ph("EMI_P1070744", 4, "avant"), ph("LAU_IMG_0778", 4, "droite"), ph("MIN_P1070633", 2, "avant"), ph("ANTr_DSC_1175", 2, "avant"),
        ph("ANTr_DSC_1157", 4, "avant"), ph("MARg_MP-1020028", 6, "avant"), ph("ANT_DSC_1170", 4, "gauche"), vid("piste_4x4", 8, 0, son=-9, tr="eclair", dt=.3), vid("g75", 4, 0), ph("LAU_IMG_0796", 4, "avant"),
        tir(["EMI_P1070774", "MARp_MP-1020044", "LAU_IMG_0747"], 8, FEU, 0, tr="tombe", dt=.35), vid("lemur_gris", 4, 0., .6, lieu="LES LÉMURIENS", tr="frise-", dt=.5), vid("lemur_gris", 4, 3.9, son=-14), ph("MIN_P1070680", 6, "avant"), vid("lemur_tronc", 6, 4.2, zoom=1.15),
        M("3v", ["MARp_MP-1020140", "MARp_MP-1020149", "MARp_MP-1020078"], 8), vid("lemurs_famille1", 8, 1.), M("3v", ["EMI_P1070812", "MARp_MP-1020188", "MIN_P1070748"], 8, dessus=lambda o, t, re: bandeau(o, "SIFAKAS", t, re)),
        vid("mante2", 10, 8., son=-5, lieu="LA NUIT, UNE MANTE", tr="fondu", dt=.5), vid("mante1", 6, 3.)], fin=1.5)
def baobabs():
    BPM[0] = 70.
    return Chapter("Baobabs", "MA6_a", 0, [
        carton(IND, "BAOBABS", "L'ALLÉE AU COUCHANT", [("paire_baobabs_cascade_0", .80, .52, .58, 0)], 6, 0),
        ph("PIE_P1040701", 4, "avant", lieu="ALLÉE DES BAOBABS", tr="frise", dt=.5), ph("ANT_DSC_1275", 4, "droite"), M("3v", ["PIE_P1040723", "MIN_P1070805", "CAR_Photos (63)"], 4), ph("MIN_P1070879", 4, "avant"), gel("g78", 0, 1.0, 5, LAT, 1),
        ph("ANT_DSC_1282", 5, "avant", force=.3), collage(MAN, [("ANT_DSC_1282", .5, .53, .80, 0.)], "LA BANDE", 6, tr="eclair", dt=.3, tpos=(.5, .12, .10)), ph("LUC_P1060707", 4, "droite"), M("4v", ["ANT_DSC_1290", "ANT_DSC_1287", "LAU_IMG_0898", "LAU_IMG_0902"], 6),
        ph("ANT_DSC_1298", 4, "avant"), ph("LAU_IMG_0873", 4, "avant"), M("3v", ["MIN_P1070845", "MARp_MP-1020280", "MIN_P1070835"], 4), ph("MARp_MP-1020270", 4, "gauche"), ph("MIN_P1070875", 4, "avant"), vid("g79", 5, 0, .92, tr="fondu", dt=.6),
        tir(["LAU_IMG_0911", "MARp_MP-1020326"], 6, IND, 2, tr="tombe", dt=.4)], fin=2.)
def morondava():
    BPM[0] = 128.
    return Chapter("Morondava", "MA1_b", 0, [
        route("MORONDAVA", 8, "paire_boutre_pirogue_0", tr="coupe"), carton(LAG, "MORONDAVA", "LE CANAL DU MOZAMBIQUE", [("paire_pirogue_tsingy_0", .80, .52, .56, 0)], 8, 2, tr="tombe", dt=.35),
        ph("LAU_IMG_0997", 4, "avant", lieu="MORONDAVA", tr="frise", dt=.5), ph("ANT_DSC_1345", 4, "droite", cy=0.), ph("MIN_P1070984", 4, "gauche"), ph("LAU_IMG_0971", 4, "avant"), M("h+v", ["MARg_MP-1020340", "MARg_MP-1020347"], 8), ph("MARg_MP-1020342", 4, "droite"),
        ph("LAU_IMG_0928", 4, "avant"), ph("MARg_MP-1020345", 2, "avant"), ph("EMI_P1070870", 2, "avant"), ph("MIN_P1070994", 4, "gauche"), ph("LAU_IMG_0936", 4, "avant"), M("3v", ["EMI_P1070875", "MARg_MP-1020346", "MARg_MP-1020343"], 6, tr="eclair2", dt=.3),
        ph("LAU_IMG_0935", 4, "droite"), ph("MARp_MP-1020351", 4, "avant"), tir(["ANT_DSC_1336", "MARg_MP-1020355", "MARg_MP-1020361"], 8, LAG, 1, tr="tombe", dt=.35), vid("g83", 8, 2.4), ph("LAU_IMG_1000", 4, "avant"), ph("LAU_IMG_1015", 4, "avant"),
        ph("LAU_IMG_0962", 2, "droite"), ph("LAU_IMG_0965", 2, "avant"), ph("LAU_IMG_1034", 4, "avant", lieu="LE SOIR", tr="frise-", dt=.5), M("3v", ["LAU_IMG_1044", "LAU_IMG_1035", "LAU_IMG_1024"], 6), ph("LAU_IMG_1041", 4, "avant"), ph("LAU_IMG_1006", 4, "avant"),
        ph("ANTr_DSC_1335", 8, "droite", tr="fondu", dt=.5)], fin=1.5)
def hautes_terres():
    BPM[0] = 156.
    return Chapter("Hautes terres", "MA4_a", 0, [
        route("ANTSIRABE", 8, "paire_velo_marche_0", tr="coupe"), carton(FEU, "HAUTES TERRES", "À VÉLO VERS ANTSIRABE", [("paire_velo_marche_0", .82, .52, .50, 0)], 8, 0, tr="tombe", dt=.35),
        vid("g86", 8, 1., tr="frise", dt=.5), ph("ANT_DSC_1412", 4, "avant"), vid("g87", 8, 2.), ph("ANT_DSC_1431", 4, "avant"), ph("ANT_DSC_1419", 2, "avant"), ph("ANT_DSC_1429", 2, "avant"), ph("ANT_DSC_1423", 4, "droite"),
        M("3v", ["ANT_DSC_1420", "MARg_MP-1020387", "LAU_IMG_1108"], 8, tr="eclair", dt=.3), ph("ANT_DSC_1432", 4, "avant"), ph("ANT_DSC_1438", 4, "avant"), vid("feu", 8, 12.2, son=-8, lieu="FEU DE BROUSSE", tr="eclair", dt=.3), ph("ANT_DSC_1383", 4, "avant"), vid("feu", 6, 15.4, son=-8),
        ph("MIN_P1080372", 4, "avant"), ph("LAU_IMG_1107", 4, "droite"), vid("rizieres_zebu", 8, 1.), ph("MARp_MP-1020369", 4, "avant", lieu="LE MARCHÉ AUX ZÉBUS", tr="frise-", dt=.5), ph("MIN_P1080113", 2, "avant"), ph("LAU_IMG_1049", 2, "droite"), ph("MIN_P1080362", 4, "avant"),
        ph("ANT_DSC_1377", 4, "avant"), M("3v", ["EMI_P1080106", "EMI_P1080056", "EMI_P1080107"], 8), ph("ANT_DSC_1446", 4, "droite"), ph("LAU_IMG_1057", 4, "avant"), ph("ANT_DSC_1494", 4, "avant"), ph("MIN_P1080396", 4, "avant")], fin=1.2)
def lemuriens():
    BPM[0] = 133.4
    return Chapter("Le parc", "MG10_a", 0, [
        carton(MAN, "DERNIER JOUR", "LÉMURIENS, CAMÉLÉONS, CROCODILES", [("planche1_3", .80, .52, .50, 0)], 8, 1, ctitre=IND),
        M("3v", ["EMI_P1080320", "EMI_P1080305", "MARg_MP-1020630"], 8, tr="frise", dt=.5), ph("EMI_P1080338", 4, "avant"), M("2v", ["EMI_P1080299", "EMI_P1080301"], 6), ph("MARg_MP-1020579", 4, "avant"),
        M("3v", ["MARp_MP-1020582", "MARp_MP-1020616", "MARp_MP-1020739"], 8, tr="eclair", dt=.3), animal("MARp_MP-1020767", "CAMÉLÉON", 8, tr="frise-", dt=.5), animal("MARp_MP-1020760", None, 6, "droite"),
        M("3v", ["MARp_MP-1020807", "MARp_MP-1020791", "EMI_P1080486"], 6), animal("MARp_MP-1020803", None, 6, "avant"), animal("MARp_MP-1020640", "CROCODILE", 6, "gauche", tr="eclair2", dt=.3), ph("MARp_MP-1020652", 4, "avant"),
        M("3v", ["MARp_MP-1020631", "EMI_P1080323", "MARp_MP-1020611"], 6), ph("MARp_MP-1020650", 4, "droite"), collage(MAN, [("MARp_MP-1020582", .22, .47, .80, -2.), ("MARp_MP-1020807", .52, .48, .78, 2.), ("MARp_MP-1020739", .80, .47, .80, -1.5)], None, 8, tr="tombe", dt=.35)], fin=1.2)
def veloma():
    BPM[0] = 99.6; q = [(n, tuple(p)) for n, p in json.load(open(D + "/work/bande_portraits.json"))]; qui = q[:5] + [None] + q[5:8] + [None] + q[8:]          # the 13 travellers: one portrait each (choices approved at review), otherwise the face from the group photo
    return Chapter("Veloma", "MG2_a", 0, [
        route("TANA", 8, "paire_2cv_pousse_0", tr="coupe"), P(Mosaique(qui, 5, 3, 60 / BPM[0], IND, None, part=.45, ordre=[0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 5, 9]), 22, "tombe", dt=.35), ph("MIN_P1070439", 4, "avant"), ph("MIN_P1070295", 4, "avant"), ph("EMI_P1070263", 4, "avant"), ph("LAU_IMG_1034", 4, "avant"),
        ph("ANT_DSC_1494", 4, "avant"), ph("ANT_DSC_1282", 8, "avant"), carton(LAT, "VELOMA", "MADAGASCAR – OCTOBRE 2012", [("planche1_0", .80, .52, .62, 0), ("planche1_1", .66, .70, .26, 0)], 14, 0, tr="tombe", dt=.4)], fin=3.)
def film(): return [itasy(), terre_rouge(), veillee(), manambolo(), tsingy(), kirindy(), baobabs(), morondava(), hautes_terres(), lemuriens(), veloma()]
