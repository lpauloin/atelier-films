"""story.py: Madagascar, October 2012 — a report from the bush, shot by shot. Durations in music beats."""
from atelier.core.montage import *
from atelier.themes.printed_cloth import *
DIRECTIONS = ["forward", "right", "up", "left", "back", "right", "forward", "left", "down"]; _k = [0]
COLOURS = [LAGOON, MANGO, LATERITE, LEAF_GREEN, IND]; _c = [0]; BPM = [128.]
def ph(n, b=4, direction=None, place=None, tr="cut", cy=None, cx=None, strength=1., **k):
    """full-frame photo with a tracking move; lieu = caption banner. A portrait photo is shown whole, as a print. The framing stays centred on the faces."""
    w, hh = size(n)
    if hh > w * 1.05 or cut(n, 16 / 9, 1.05): _c[0] += 1; return print_shot([n], b, COLOURS[_c[0] % 5], _c[0] % 3, tr if tr != "cut" else "drop", dt=.3)
    if direction is None: direction = DIRECTIONS[_k[0] % len(DIRECTIONS)]; _k[0] += 1
    if subject(n):
        ax, ay = framing(n, 16 / 9); cx = ax if cx is None else cx; cy = ay if cy is None else cy; strength = min(strength, .5)
        if direction in ("up", "down"): direction = "forward"
    d0 = k.pop("over", None); d = (lambda o, t, re: banner(d0(o, t, re) if d0 else o, place, t, re)) if place else d0
    return P(Slide(F(n), direction, strength, .5 if cy is None else cy, .5 if cx is None else cx), b, tr, over=d, **k)
def vid(name, b=4, start=0., speed=1., place=None, tr="cut", sound_db=None, **k):
    """video passage; son = gain in dB of the original sound (None = silent)"""
    br = k.pop("sound", (f"work/clips/{name}.wav", start, sound_db) if sound_db is not None else None)
    return P(Vid(name, start, speed, k.pop("zoom", 1.03)), b, tr, over=(lambda o, t, re: banner(o, place, t, re)) if place else None, sound=br, **k)
def animal(n, name, b=8, direction="forward", tr="cut", **k):
    """featured animal: sharp, background softened (no layer is moved, so no halo); its name in a readable banner"""
    return P(Star(F(n), direction, 1.0), b, tr, over=lambda o, t, re: banner(o, name, t, re, LATERITE), **k)
def print_shot(ns, b=4, colour=LAGOON, k=1, tr="cut", **kw):
    """whole portrait photos, laid down like prints"""
    return P(Prints(ns if isinstance(ns, (list, tuple)) else [ns], colour, k, step=.4), b, tr, **kw)
def title_card(colour, title, subtitle=None, elements=(), b=8, k=0, tr="cut", title_colour=MANGO, **kw): return P(TitleCard(colour, title, subtitle, elements, k, title_colour), b, tr, **kw)
def collage(colour, subjects, title=None, b=8, k=1, tr="cut", tpos=(.5, .13, .10), **kw): return P(Collage(colour, subjects, title, k, tpos=tpos), b, tr, **kw)

def itasy():
    return Chapter("Tonga soa", "MA1_a", 0, [
        title_card(LATERITE, "MADAGASCAR", "OCTOBRE 2012", [("planche1_0", .80, .52, .62, 0), ("planche1_2", .66, .68, .30, 0)], 12),
        vid("maisons", 8, 0, place="LAC ITASY", sound_db=-14), ph("ANTr_DSC_0860", 4, "up"), ph("MIN_P1060549", 4, "right"), vid("g02", 6, 5., tr="frieze"), print_shot(["LAU_IMG_0237", "MARg_MP-1019290"], 6, MANGO, 0, tr="drop", dt=.35), ph("PIE_P1040130", 4, "right"),
        ph("MARg_MP-1019297", 4, "left"), vid("geyser", 6, 2., sound_db=-12), ph("EMI_P1070060", 4, "forward", tr="lightning", dt=.3), print_shot(["EMI_P1060985", "EMI_P1060997", "EMI_P1070036"], 8, LAGOON, 1, tr="drop", dt=.35),
        animal("MARp_MP-1019242", "CAMÉLÉON", 8, tr="frieze-", dt=.5), ph("MIN_P1060578", 4, "left"), print_shot(["EMI_P1060955"], 4, LATERITE, 2, tr="drop", dt=.3), ph("ANT_DSC_0844", 4, "right"), ph("ANTr_P1040051", 4, "forward"), ph("EMI_P1060922", 4, "forward"),
        title_card(LAGOON, "LA PISTE", "CAP À L'OUEST", [("paire_zebu_taxi_1", .80, .52, .58, 0)], 8, 2),
        vid("g10", 4, .5, sound_db=None, tr="frieze", dt=.5), vid("g12", 8, .5), ph("ANTr_DSC_1006", 6, "forward"), ph("MIN_P1060680", 4, "right"), ph("EMI_P1070113", 4, "forward"), vid("pickup", 6, 14., sound_db=-10),
        ph("ANT_DSC_1008", 4, "left"), ph("ANT_DSC_1012", 4, "forward"), print_shot(["EMI_P1070126", "EMI_P1070100", "MARg_MP-1019340"], 8, MANGO, 2, tr="drop", dt=.35), ph("MARg_MP-1019396", 4, "right", tr="lightning2", dt=.3), ph("LAU_IMG_0275", 4, "forward", cy=.3), ph("ANT_DSC_0965", 4, "up"),
        collage(LATERITE, [("ANTr_DSC_1438", .30, .47, .82, -2.), ("ANT_DSC_1434", .73, .48, .76, 2.)], None, 8, tr="drop", dt=.35)], end=1.5)
def M(form, ns, b=8, tr="cut", step=1, **k):
    """wall of images: the cells arrive one after the other, on the beats"""
    if any(cut(n, f[2] * 16 / (f[3] * 9), 1.1) for n, f in zip(ns, FORMS[form])) and len(ns) <= 3: _c[0] += 1; return print_shot(ns, b, COLOURS[_c[0] % 5], _c[0] % 3, tr if tr != "cut" else "drop", **({"dt": .3} | k))
    for n, f in zip(ns, FORMS[form]):
        if cut(n, f[2] * 16 / (f[3] * 9), 1.1): print("!! visage peut-être coupé dans un mur :", n)
    return P(wall([(n,) + f for n, f in zip(ns, FORMS[form])], step * 60 / BPM[0]), b, tr, **k)
def freeze(name, start, after, b=8, colour=LAGOON, k=1, legend=None, tr="cut", **kw): return P(Souvenir(name, start, after, colour, k, legend), b, tr, **kw)
def route(towards, b=8, veh="paire_zebu_taxi_1", colour=LAGOON, tr="frieze", **kw): return P(Route(towards, colour, veh), b, tr, dt=.5, **kw)
def face_wall(ns, c, r, b, colour=IND, title=None, tr="cut", **kw): return P(Mosaic(ns, c, r, 60 / BPM[0], colour, title), b, tr, **kw)

def red_earth():
    BPM[0] = 98.5
    return Chapter("Terre rouge", "MA2_b", 0, [
        route("TERRE ROUGE", 6, "paire_velo_marche_1", tr="cut"), title_card(LATERITE, "TERRE ROUGE", "À PIED DANS LES COLLINES", [("paire_rizieres_pickup_0", .80, .50, .46, 0)], 8, 1, tr="drop", dt=.35),
        vid("g17", 4, 0, place="LES LAVAKAS", tr="frieze", dt=.5), ph("LAU_IMG_0340", 4, "forward"), vid("g20", 4, .5), ph("LAU_IMG_0379", 4, "right"), ph("LUC_P1060368", 2, "forward"), ph("LUC_P1060366", 2, "forward"), vid("g21", 6, 1.),
        M("3v", ["EMI_P1070174", "CAR_Photos (29)", "EMI_P1070163"], 6, tr="lightning", dt=.3), ph("LAU_IMG_0382", 4, "left"), vid("g19", 4, 0), ph("MIN_P1060900", 4, "forward"), vid("g23", 6, 1.), ph("LAU_IMG_0328", 2, "forward"), ph("LAU_IMG_0331", 2, "right"),
        animal("LUC_P1060420", "LÉZARD", 6, tr="frieze-", dt=.5), M("h+v", ["EMI_P1070263", "LAU_IMG_0407"], 6), ph("LAU_IMG_0397", 4, "forward"), vid("g26", 4, 0), vid("g13", 6, .5, tr="lightning2", dt=.3), ph("PIE_P1040324", 4, "forward"),
        ph("LAU_IMG_0398", 4, "right"), print_shot(["PIE_P1040333", "MIN_P1060892", "EMI_P1070259"], 6, LATERITE, 2, tr="drop", dt=.35), vid("g28", 4, 0), ph("LUC_P1060428", 4, "forward"), ph("MIN_P1060859", 4, "left"), vid("g22", 4, 0, .8, tr="crossfade", dt=.6)], end=1.5)
def evening():
    BPM[0] = 83.1
    return Chapter("La veillée", "MG9_a", 0, [
        vid("chant_porteurs", 12, 2., sound_db=-2, place="LA VEILLÉE : LES PORTEURS CHANTENT"), vid("chant_porteurs", 12, 16., sound_db=-2), vid("g31", 6, 2., tr="crossfade", dt=.6)], end=1.5, gain=-9.)
def manambolo():
    BPM[0] = 91.9; can = ("work/sons/canoe.wav", 0., -7)
    return Chapter("Manambolo", "MG3_b", 0, [
        route("MANAMBOLO", 6, "paire_boutre_pirogue_1", tr="cut"), title_card(LAGOON, "MANAMBOLO", "TROIS JOURS SUR LE FLEUVE", [("paire_boutre_pirogue_1", .80, .52, .36, 0)], 8, 0, tr="drop", dt=.35),
        vid("g33", 4, 0, tr="frieze", dt=.5), vid("g36", 3, 0), freeze("g37", 0, 1.1, 5, MANGO, 2), M("3v", ["EMI_P1070392", "EMI_P1070365", "EMI_P1070360"], 6), vid("g38", 4, 2.), vid("g41", 4, .5, place="LE MANAMBOLO", sound=can), ph("LUC_P1060490", 4, "forward"),
        vid("g43", 6, 1., sound=("work/sons/canoe.wav", 6., -7)), ph("MARg_MP-1019605", 4, "right"), vid("g44", 4, 0), ph("MIN_P1070281", 4, "forward"), vid("canoe", 6, 4., sound_db=-7), ph("LUC_P1060497", 2, "forward"), ph("EMI_P1070492", 2, "left"), vid("g45", 3, 0),
        animal("MARp_MP-1019686", "LIBELLULE", 5, tr="frieze-", dt=.5), vid("g46", 4, 0), vid("g47", 4, 0), print_shot(["EMI_P1070347", "EMI_P1070370", "EMI_P1070368"], 8, MANGO, 0, tr="drop", dt=.3), ph("EMI_P1070362", 4, "forward"), vid("g48", 4, .5),
        ph("MARg_MP-1019580", 4, "forward"), ph("EMI_P1070454", 4, "right"), print_shot(["LAU_IMG_0510", "LAU_IMG_0566", "MARg_MP-1019587"], 6, LAGOON, 1, tr="drop", dt=.35),
        vid("g52", 6, 0, place="LES GORGES", tr="frieze", dt=.5), vid("g53", 4, 0), vid("g63", 4, 0), vid("g62", 4, .5), vid("g56", 6, 1., tr="lightning2", dt=.3), vid("g57", 7, 4.3), vid("g59", 2, 0, .7), vid("g60", 4, 0), vid("g61", 4, 3.), ph("LAU_IMG_0580", 4, "forward"),
        vid("g50", 6, 2., place="L'ORAGE", tr="crossfade", dt=.6), vid("g51", 4, 0), vid("orage_bivouac", 8, 6., sound_db=-6), print_shot(["LAU_IMG_0428"], 5, IND, 1, tr="drop", dt=.3), print_shot(["MIN_P1070294"], 5, LATERITE, 1, tr="lightning", dt=.3), print_shot(["MIN_P1070295"], 5, LAGOON, 2, tr="drop", dt=.3), vid("g39", 6, 0, .9, tr="crossfade", dt=.6)], end=1.8)
def tsingy():
    BPM[0] = 122.7
    return Chapter("Tsingy", "MA5_a", 0, [
        route("TSINGY", 8, "paire_rizieres_pickup_1", tr="cut"), title_card(IND, "TSINGY", "LA FORÊT DE PIERRE", [("paire_pirogue_tsingy_1", .80, .52, .56, 0)], 8, 2, tr="drop", dt=.35),
        vid("tsingy_pano", 8, 2., place="TSINGY DE BEMARAHA", sound_db=-16, tr="frieze", dt=.5), vid("g67", 8, 0), ph("ANTr_DSC_1096", 4, "right"), ph("CAR_Photos (40)", 4, "forward"), ph("ANT_DSC_1104", 4, "forward"),
        M("3v", ["LAU_IMG_0679", "ANT_DSC_1115", "LAU_IMG_0677"], 8, tr="lightning", dt=.3), ph("ANT_DSC_1102", 4, "left"), M("4v", ["MARg_MP-1019806", "EMI_P1070592", "EMI_P1070597", "LUC_P1060585"], 8), ph("LAU_IMG_0660", 4, "forward"), ph("LAU_IMG_0662", 4, "forward"),
        ph("EMI_P1070664", 4, "forward"), M("3v", ["LAU_IMG_0661", "MARg_MP-1019879", "LAU_IMG_0706"], 6), ph("LAU_IMG_0680", 4, "right"), print_shot(["EMI_P1070667", "EMI_P1070646", "LAU_IMG_0612"], 8, IND, 0, tr="drop", dt=.35),
        ph("MIN_P1070439", 8, "forward", tr="lightning2", dt=.3), animal("ANT_DSC_1141", "LÉMURIEN", 8, tr="frieze-", dt=.5), ph("LAU_IMG_0666", 4, "forward"), ph("MIN_P1070457", 4, "forward"),
        ph("PIE_P1040564", 4, "forward"), ph("ANT_DSC_1028", 8, "right", tr="crossfade", dt=.5)], end=1.5)
def kirindy():
    BPM[0] = 126.
    return Chapter("Kirindy", "MG7_a", 0, [
        route("KIRINDY", 8, "paire_rizieres_pickup_1", tr="cut"), title_card(LEAF_GREEN, "KIRINDY", "LA FORÊT DES LÉMURIENS", [("paire_lemuriens_instruments_0", .80, .52, .56, 0)], 8, 1, tr="drop", dt=.35),
        vid("g71", 6, 0, place="LE BAC", tr="frieze", dt=.5), vid("g73", 6, 0), freeze("g72", 0, 1.0, 8, LATERITE, 2), vid("g74", 4, 0), ph("EMI_P1070744", 4, "forward"), ph("LAU_IMG_0778", 4, "right"), ph("MIN_P1070633", 2, "forward"), ph("ANTr_DSC_1175", 2, "forward"),
        ph("ANTr_DSC_1157", 4, "forward"), ph("MARg_MP-1020028", 6, "forward"), ph("ANT_DSC_1170", 4, "left"), vid("piste_4x4", 8, 0, sound_db=-9, tr="lightning", dt=.3), vid("g75", 4, 0), ph("LAU_IMG_0796", 4, "forward"),
        print_shot(["EMI_P1070774", "MARp_MP-1020044", "LAU_IMG_0747"], 8, LEAF_GREEN, 0, tr="drop", dt=.35), vid("lemur_gris", 4, 0., .6, place="LES LÉMURIENS", tr="frieze-", dt=.5), vid("lemur_gris", 4, 3.9, sound_db=-14), ph("MIN_P1070680", 6, "forward"), vid("lemur_tronc", 6, 4.2, zoom=1.15),
        M("3v", ["MARp_MP-1020140", "MARp_MP-1020149", "MARp_MP-1020078"], 8), vid("lemurs_famille1", 8, 1.), M("3v", ["EMI_P1070812", "MARp_MP-1020188", "MIN_P1070748"], 8, over=lambda o, t, re: banner(o, "SIFAKAS", t, re)),
        vid("mante2", 10, 8., sound_db=-5, place="LA NUIT, UNE MANTE", tr="crossfade", dt=.5), vid("mante1", 6, 3.)], end=1.5)
def baobabs():
    BPM[0] = 70.
    return Chapter("Baobabs", "MA6_a", 0, [
        title_card(IND, "BAOBABS", "L'ALLÉE AU COUCHANT", [("paire_baobabs_cascade_0", .80, .52, .58, 0)], 6, 0),
        ph("PIE_P1040701", 4, "forward", place="ALLÉE DES BAOBABS", tr="frieze", dt=.5), ph("ANT_DSC_1275", 4, "right"), M("3v", ["PIE_P1040723", "MIN_P1070805", "CAR_Photos (63)"], 4), ph("MIN_P1070879", 4, "forward"), freeze("g78", 0, 1.0, 5, LATERITE, 1),
        ph("ANT_DSC_1282", 5, "forward", strength=.3), collage(MANGO, [("ANT_DSC_1282", .5, .53, .80, 0.)], "LA BANDE", 6, tr="lightning", dt=.3, tpos=(.5, .12, .10)), ph("LUC_P1060707", 4, "right"), M("4v", ["ANT_DSC_1290", "ANT_DSC_1287", "LAU_IMG_0898", "LAU_IMG_0902"], 6),
        ph("ANT_DSC_1298", 4, "forward"), ph("LAU_IMG_0873", 4, "forward"), M("3v", ["MIN_P1070845", "MARp_MP-1020280", "MIN_P1070835"], 4), ph("MARp_MP-1020270", 4, "left"), ph("MIN_P1070875", 4, "forward"), vid("g79", 5, 0, .92, tr="crossfade", dt=.6),
        print_shot(["LAU_IMG_0911", "MARp_MP-1020326"], 6, IND, 2, tr="drop", dt=.4)], end=2.)
def morondava():
    BPM[0] = 128.
    return Chapter("Morondava", "MA1_b", 0, [
        route("MORONDAVA", 8, "paire_boutre_pirogue_0", tr="cut"), title_card(LAGOON, "MORONDAVA", "LE CANAL DU MOZAMBIQUE", [("paire_pirogue_tsingy_0", .80, .52, .56, 0)], 8, 2, tr="drop", dt=.35),
        ph("LAU_IMG_0997", 4, "forward", place="MORONDAVA", tr="frieze", dt=.5), ph("ANT_DSC_1345", 4, "right", cy=0.), ph("MIN_P1070984", 4, "left"), ph("LAU_IMG_0971", 4, "forward"), M("h+v", ["MARg_MP-1020340", "MARg_MP-1020347"], 8), ph("MARg_MP-1020342", 4, "right"),
        ph("LAU_IMG_0928", 4, "forward"), ph("MARg_MP-1020345", 2, "forward"), ph("EMI_P1070870", 2, "forward"), ph("MIN_P1070994", 4, "left"), ph("LAU_IMG_0936", 4, "forward"), M("3v", ["EMI_P1070875", "MARg_MP-1020346", "MARg_MP-1020343"], 6, tr="lightning2", dt=.3),
        ph("LAU_IMG_0935", 4, "right"), ph("MARp_MP-1020351", 4, "forward"), print_shot(["ANT_DSC_1336", "MARg_MP-1020355", "MARg_MP-1020361"], 8, LAGOON, 1, tr="drop", dt=.35), vid("g83", 8, 2.4), ph("LAU_IMG_1000", 4, "forward"), ph("LAU_IMG_1015", 4, "forward"),
        ph("LAU_IMG_0962", 2, "right"), ph("LAU_IMG_0965", 2, "forward"), ph("LAU_IMG_1034", 4, "forward", place="LE SOIR", tr="frieze-", dt=.5), M("3v", ["LAU_IMG_1044", "LAU_IMG_1035", "LAU_IMG_1024"], 6), ph("LAU_IMG_1041", 4, "forward"), ph("LAU_IMG_1006", 4, "forward"),
        ph("ANTr_DSC_1335", 8, "right", tr="crossfade", dt=.5)], end=1.5)
def highlands():
    BPM[0] = 156.
    return Chapter("Hautes terres", "MA4_a", 0, [
        route("ANTSIRABE", 8, "paire_velo_marche_0", tr="cut"), title_card(LEAF_GREEN, "HAUTES TERRES", "À VÉLO VERS ANTSIRABE", [("paire_velo_marche_0", .82, .52, .50, 0)], 8, 0, tr="drop", dt=.35),
        vid("g86", 8, 1., tr="frieze", dt=.5), ph("ANT_DSC_1412", 4, "forward"), vid("g87", 8, 2.), ph("ANT_DSC_1431", 4, "forward"), ph("ANT_DSC_1419", 2, "forward"), ph("ANT_DSC_1429", 2, "forward"), ph("ANT_DSC_1423", 4, "right"),
        M("3v", ["ANT_DSC_1420", "MARg_MP-1020387", "LAU_IMG_1108"], 8, tr="lightning", dt=.3), ph("ANT_DSC_1432", 4, "forward"), ph("ANT_DSC_1438", 4, "forward"), vid("feu", 8, 12.2, sound_db=-8, place="FEU DE BROUSSE", tr="lightning", dt=.3), ph("ANT_DSC_1383", 4, "forward"), vid("feu", 6, 15.4, sound_db=-8),
        ph("MIN_P1080372", 4, "forward"), ph("LAU_IMG_1107", 4, "right"), vid("rizieres_zebu", 8, 1.), ph("MARp_MP-1020369", 4, "forward", place="LE MARCHÉ AUX ZÉBUS", tr="frieze-", dt=.5), ph("MIN_P1080113", 2, "forward"), ph("LAU_IMG_1049", 2, "right"), ph("MIN_P1080362", 4, "forward"),
        ph("ANT_DSC_1377", 4, "forward"), M("3v", ["EMI_P1080106", "EMI_P1080056", "EMI_P1080107"], 8), ph("ANT_DSC_1446", 4, "right"), ph("LAU_IMG_1057", 4, "forward"), ph("ANT_DSC_1494", 4, "forward"), ph("MIN_P1080396", 4, "forward")], end=1.2)
def lemurs():
    BPM[0] = 133.4
    return Chapter("Le parc", "MG10_a", 0, [
        title_card(MANGO, "DERNIER JOUR", "LÉMURIENS, CAMÉLÉONS, CROCODILES", [("planche1_3", .80, .52, .50, 0)], 8, 1, title_colour=IND),
        M("3v", ["EMI_P1080320", "EMI_P1080305", "MARg_MP-1020630"], 8, tr="frieze", dt=.5), ph("EMI_P1080338", 4, "forward"), M("2v", ["EMI_P1080299", "EMI_P1080301"], 6), ph("MARg_MP-1020579", 4, "forward"),
        M("3v", ["MARp_MP-1020582", "MARp_MP-1020616", "MARp_MP-1020739"], 8, tr="lightning", dt=.3), animal("MARp_MP-1020767", "CAMÉLÉON", 8, tr="frieze-", dt=.5), animal("MARp_MP-1020760", None, 6, "right"),
        M("3v", ["MARp_MP-1020807", "MARp_MP-1020791", "EMI_P1080486"], 6), animal("MARp_MP-1020803", None, 6, "forward"), animal("MARp_MP-1020640", "CROCODILE", 6, "left", tr="lightning2", dt=.3), ph("MARp_MP-1020652", 4, "forward"),
        M("3v", ["MARp_MP-1020631", "EMI_P1080323", "MARp_MP-1020611"], 6), ph("MARp_MP-1020650", 4, "right"), collage(MANGO, [("MARp_MP-1020582", .22, .47, .80, -2.), ("MARp_MP-1020807", .52, .48, .78, 2.), ("MARp_MP-1020739", .80, .47, .80, -1.5)], None, 8, tr="drop", dt=.35)], end=1.2)
def veloma():
    BPM[0] = 99.6; q = [(n, tuple(p)) for n, p in json.load(open(D + "/work/bande_portraits.json"))]; who = q[:5] + [None] + q[5:8] + [None] + q[8:]          # the 13 travellers: one portrait each (choices approved at review), otherwise the face from the group photo
    return Chapter("Veloma", "MG2_a", 0, [
        route("TANA", 8, "paire_2cv_pousse_0", tr="cut"), P(Mosaic(who, 5, 3, 60 / BPM[0], IND, None, part=.45, order=[0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 5, 9]), 22, "drop", dt=.35), ph("MIN_P1070439", 4, "forward"), ph("MIN_P1070295", 4, "forward"), ph("EMI_P1070263", 4, "forward"), ph("LAU_IMG_1034", 4, "forward"),
        ph("ANT_DSC_1494", 4, "forward"), ph("ANT_DSC_1282", 8, "forward"), title_card(LATERITE, "VELOMA", "MADAGASCAR – OCTOBRE 2012", [("planche1_0", .80, .52, .62, 0), ("planche1_1", .66, .70, .26, 0)], 14, 0, tr="drop", dt=.4)], end=3.)
def film(): return [itasy(), red_earth(), evening(), manambolo(), tsingy(), kirindy(), baobabs(), morondava(), highlands(), lemurs(), veloma()]
