"""histoire.py: Cappadocia, 20-26 September 2009 — FINAL FILM (25 Dec 2026), style atelier/styles/kapa.py. The best of versions A ("everything is rock"), B ("friends first") and C ("the Ottoman miniature"),
following work/recette_finale.md. Full-frame photos; cartouches, title cards and map from C; group refrain from B; rock window, lamp, wall of niches and shadows from A (redone).
No narration: the place names in Turkish with their translation, the days, "the friends", "cheers", "goodbye". Six pieces of music in six blocks (list B at the end of film())."""
import json, glob, os
from atelier import project
import numpy as np
from atelier.core.montage import P, Chapter
from atelier.themes import ivory_cartouche
from atelier.themes import colour_plates
from atelier.themes import carved_stone
from atelier.core import transitions
from atelier.themes.ivory_cartouche import Vue, Coup, Nuit, Titre, Carte, Passage, Refrain, Mur, Ronde, Lueur, Rafale, Parts, Fin, Noir, Portrait, Trajet, lieu
from atelier.themes.colour_plates import Divise, Marche
R = json.load(open(project.D + "/work/rythme.json"))
PRE = {"x": "XA_cappadoce", "c": "CL_P1010", "n": "NA_IMG", "b": "BE_DSCF", "h": "CH_IMGP"}

GAINS = [.8, -2., .5, -4.2, 2.0, 1.8]          # same loudness for all the blocks (dB), measured on the preview

def n_(c):
    """short name -> file name: x237 (XA), c279 (CL), n2336 (NA), b2269 (BE), h0157 (CH), l2441 (LA), d481 (photos picked by the group), v517 (LIVRE)"""
    if c[0] == "V" or "_" in c:
        return c
    if c[0] in PRE:
        return PRE[c[0]] + c[1:]
    motif = {"l": "LA?_DSCN", "d": "DI*", "v": "LIVRE_*"}[c[0]] + ("" if c[0] == "l" else "*") + c[1:] + ".jpg"
    return os.path.basename(glob.glob(project.D + "/originaux/" + motif)[0])[:-4]

S1, S3, S4 = "V_DI6_CT481_long", "V_DI6_CT483_long", "V_DI6_CT484_long"
# ---- the enhancement chain, photo by photo (see the header of kapa.py)
ivory_cartouche.BRUT.update({n_(c) for c in ("x383", "c269", "d469", "d085", "d275", "d260", "v517", "c338", "c330", "d481", "d482", "d483", "d484", "d342", "l2732", "x283", "c279", "l2441", "l2440", "l2395", "c467", "d441", "c368", "c394", "l2664", "b2270", "d252")})
ivory_cartouche.NU.update({n_("l2441"), n_("l2395")})
ivory_cartouche.CHAUD.update({n_("d085"): (12, .95), n_("d260"): (10, .95)})
ivory_cartouche.OMBRE.update({n_("d275"): (38, 5)})
ivory_cartouche.SOIR.update({n_("d482"): 1., n_("d342"): .7, n_("l2732"): .6, S1: .5, S3: .9, S4: .9})
ivory_cartouche.TEINTE.update({n_("d482"): (.92, .99, 1.04), n_("d085"): (.90, .99, 1.04), n_("x383"): (1.07, 1.0, .94), n_("d260"): (.84, .98, 1.10), S1: (1.05, .97, 1.02), S4: (.86, .98, 1.09), S3: (.90, .99, 1.05)})
ivory_cartouche.DOUX.update({n_("x383"): (3, 3)})
ivory_cartouche.ROUGE.update({n_("x283"): .80, n_("n2355"): .82, n_("x383"): .76, n_("n2361"): .72, S1: .80})
G252 = n_("d252")

def vu(c, T=4, tr="coupe", dt=.3, **k):
    return P(Vue(n_(c), **k), T, tr, dt)

def co(c, T=6, tr="coupe", dt=.3, tous=None, crans=(1.0, 1.10), **k):
    """slow, continuous push-in (successive stepped zooms were dropped after review)"""
    return P(Vue(n_(c), z=(crans[0], min(crans[-1], crans[0] + .12)), **k), T, tr, dt)

def ti(tu, fr, c, date, T=7, tr="page", dt=.8, **k):
    return P(Titre(tu, fr, n_(c), date, **k), T, tr, dt)

def ca(de, a, etape=None, T=8, tr="page", dt=.8, **k):
    return P(Carte(de, a, etape, **k), T, tr, dt)

def re(c, tu, fr, T=8, tr="claque", dt=.3, **k):
    return P(Refrain(n_(c), tu, fr, **k), T, tr, dt)

def di(cs, T, tr="claque", dt=.3, anc=None, zs=None, **k):
    return P(Divise([n_(c) for c in cs], ancres={n_(a): v for a, v in (anc or {}).items()}, zs={n_(a): v for a, v in (zs or {}).items()}, **k), T, tr, dt)

def pa(cr, cd, T=6, tr="coupe", dt=.3, suite=5, tr2="coupe", anc=None, **k):
    """passing through a hole in the rock, then the arrival photo picked up again on a cut"""
    return [P(Passage(n_(cr), n_(cd), ancre=anc, **k), T, tr, dt), P(Vue(n_(cd), z=(1.0, 1.05), ancre=anc), suite)]

def bu(x, y, z=7.1):
    """a bust in a niche, taken from the photo of the group standing in a line (DI_P1010252): each person only once"""
    return (G252, (x, y + .019), z)

def b338(x, y, w, h):
    """a bust in a niche, taken from the group photo at the lake (CL_P1010338) using the face box: the face takes a third of the niche, with headroom above"""
    vh = 3.1 * h
    return (n_("c338"), (x + w / 2, y - .85 * h + vh / 2), 1 / vh)

def film():
    C = []
    # ---------------- block 1: opening and Güzelyurt (CA4b)
    C.append(Chapter("Ouverture", "CA4b", 0, [
        *pa("x358", "x345", 7, suite=3),
        ti("Kapadokya", "Cappadoce", "x406", "EYLÜL 2009 · septembre 2009", 7),
        *lieu("Arkadaşlar", "les amis", vu("d441", 7, "arc", .7, z=(1.0, 1.04)), "c")]))
    C.append(Chapter("Guzelyurt", "CA4b", 0, [
        P(Trajet(1, ("Güzelyurt", "le beau pays", "20 EYLÜL · 20 septembre")), 8, "fondu", .6),
        di(["c270", "c272"], 4, "arc", .7), vu("c269", 4, "claque", z=(1.0, 1.0)),
        *lieu("Kızıl Kilise", "l’église rouge", [vu("x004", 3, "glisse", .4), vu("x005", 3)]),
        *pa("x003", "x017", 6, suite=6), vu("l2381", 3, "claque"), vu("x023", 3, "flash"),
        co("x053", 6, "claque"), vu("c330", 3),
        *lieu("Nar Gölü", "le lac du cratère", vu("h0161", 6, "glisse", .4)),
        re("c338", "Birinci gün", "premier jour", 7, clic=1)]))
    lieu("Yayla", "le haut plateau", C[-1].plans[6], "g")
    # ---------------- block 2: Ihlara, Selime, Derinkuyu (CA2a, the ney: less time per shot)
    C.append(Chapter("Ihlara", "CA2a", 0, [
        P(Trajet(2, ("Ihlara Vadisi", "la vallée d’Ihlara", "21 EYLÜL · 21 septembre")), 6, "page", .8),
        vu("x074", 3, "arc", .7), vu("x107", 2, "claque"),
        P(Marche([n_(c) for c in ("l2452", "l2458", "l2459")]), 4, "glisse", .4),
        *lieu("Kiliseler", "les églises peintes", [vu("x092", 2, "claque"), vu("x098", 2), vu("x108", 2)]),
        co("c348", 4, "claque", tous=1),
        *lieu("Belisırma", "au bord de l’eau", vu("x117", 4, "glisse", .4)), co("c368", 3, "claque", tous=1, crans=(1.0, 1.05, 1.10)), vu("x149", 3),
        re("d085", "İkinci gün", "deuxième jour", 5, clic=1)]))
    C.append(Chapter("Selime", "CA2a", 0, [
        P(Trajet(3, ("Selime", "la cathédrale de roche", "22 EYLÜL · 22 septembre")), 6, "page", .8),
        vu("x162", 3, "arc", .7), vu("x163", 3, "claque"), co("c402", 3, tous=1, crans=(1.0, 1.15, 1.32), ancre=(.52, .86)), vu("b2564", 3, "glisse", .4), vu("n2315", 3, z=(1.0, 1.0)),
        *lieu("Derinkuyu", "la ville souterraine", vu("n2361", 4, "fondu", .4, z=(1.0, 1.04)), "d"),
        P(Lueur(n_("n2355"), ((.15, .62), (.40, .50), (.58, .28)), z=(1.0, 1.04)), 4), P(Lueur(n_("n2362"), ((.25, .7), (.55, .35))), 3),
        vu("x175", 3, z=(1.0, 1.12)),
        *pa("c399", "c421", 5, suite=4, depart=.12, halo=.0)]))
    lieu("Çat Vadisi", "la vallée de Çat", C[-1].plans[-1], "g")
    # ---------------- block 3: dovecotes, walls of niches, Mustafapaşa, bivouac (CA1b)
    C.append(Chapter("Niches", "CA1b", 0, [
        *lieu("Güvercinlikler", "les pigeonniers peints", di(["c428", "c419", "x193"], 6, "claque", tous=1)),
        vu("d260", 3, "claque", z=(1.0, 1.0)),
        P(Mur(n_("n2376"), [b338(.333, .400, .040, .054), b338(.403, .363, .040, .054), b338(.661, .363, .043, .058), b338(.728, .357, .049, .066), b338(.434, .602, .052, .069), b338(.573, .580, .045, .060), b338(.645, .544, .053, .070)], tr="Kızlar", fr="les filles", z=1.3, ancre=(.6, .3), rangs=2), 10, "fondu", .5),
        P(Mur(n_("n2376"), [b338(.589, .360, .045, .060), b338(.307, .584, .060, .079), b338(.771, .536, .064, .085), b338(.212, .583, .048, .064), bu(.197, .324)], tr="Erkekler", fr="les garçons", z=1.3, ancre=(.6, .3), miroir=True, rangs=2), 9, "glisse", .5),
        re("d275", "Üçüncü gün", "troisième jour", 7, clic=1)]))
    C.append(Chapter("Mustafapasa", "CA1b", 0, [
        P(Trajet(4, ("Mustafapaşa", "l’ancienne Sinasos", "23 EYLÜL · 23 septembre")), 9, "page", .8),
        di(["x245", "x249"], 4, "arc", .7), co("l2587", 3, "claque", tous=1, crans=(1.0, 1.10, 1.20), ancre=(.5, .72)),
        *lieu("Nazar", "l’œil qui protège", vu("c449", 6, "claque")),
        *lieu("Ortahisar", "la forteresse du milieu", vu("x266", 6, "glisse", .4)),
        vu("x283", 5, "claque", z=(1.0, 1.0)),
        *lieu("Sürü", "le troupeau", di(["x233", "x236"], 6, "claque", tous=3)),
        *lieu("Kamp", "le bivouac", vu("x295", 6, "glisse", .4)), vu("x298", 3, "claque"), vu("c470", 4, "fondu", .5),
        re("c467", "Dördüncü gün", "quatrième jour", 7, clic=1)]))
    # ---------------- block 4: fairy chimneys, Avanos (TR0_vur, the song of the trip)
    C.append(Chapter("Vallees", "TR0_vur", 0, [
        P(Trajet(5, ("Peri Bacaları", "les cheminées de fée", "24 EYLÜL · 24 septembre")), 8, "page", .8),
        *lieu("Balonlar", "les montgolfières", vu("x301", 6, "arc", .7)), vu("x303", 2, "flash"),
        *lieu("Uçhisar", "la forteresse de la pointe", co("x311", 6, "claque", crans=(1.0, 1.08, 1.16))), vu("c483", 3),
        *lieu("Aşk Vadisi", "la vallée de l’Amour", vu("h0352", 6, "glisse", .4, z=(1.30, 1.30), pan=(.22, .78))),
        P(Marche([n_(c) for c in ("l2661", "x390", "l2688")]), 4, "claque", .3), vu("b2795", 3, "claque"),
        P(Parts([n_(c) for c in ("c515", "l2657", "x377")], (.42, .32, .26), ancres={n_("l2657"): (.5, .30), n_("c515"): (.56, .5)}), 7, "claque", .3),
        vu("x363", 3, "claque"),
        *lieu("Çay", "le thé", vu("x383", 5, z=(1.37, 1.37), ancre=(.535, .52)), "d"),
        *lieu("Güllüdere", "la vallée des roses", vu("x352", 5, "glisse", .4)),
        *lieu("Kızılçukur", "la vallée rouge", P(Marche([n_(c) for c in ("x395", "x407", "b2828")], tous=2.5), 8, "claque", .3)),
        re("v517", "Beşinci gün", "cinquième jour", 7, clic=1), vu("x426", 3, "claque"),
        *lieu("Gün batımı", "le coucher du soleil", vu("x435", 6, "fondu", .6))]))
    C.append(Chapter("Avanos", "TR0_vur", 0, [
        P(Trajet(6, ("Kızılırmak", "le fleuve rouge", "25 EYLÜL · 25 septembre")), 7, "page", .8),
        *lieu("Sarıhan", "le caravansérail", vu("x463", 5, "arc", .7)), co("l2718", 4, "claque", tous=1, crans=(1.0, 1.06, 1.12)),
        *lieu("Avanos", "la ville des potiers", vu("x502", 6, "claque", z=(1.0, 1.05))),
        re("d469", "Altıncı gün", "sixième jour", 6, clic=0)]))
    # ---------------- block 5: the evenings (CA3a, the party)
    C.append(Chapter("Soirees", "CA3a", 0, [
        *lieu("Gölge oyunu", "le théâtre d’ombres", P(Nuit(n_("h0273"), z=(1.0, 1.10), ancre=(.62, .62)), 7, "fondu", .4), "g", avant=.5),
        vu(S4, 3, z=(1.0, 1.03), ancre=(.385, .5)), vu(S3, 2, z=(1.0, 1.03), ancre=(.60, .5)),
        vu("l2732", 3, z=(1.0, 1.0), ancre=(.5, .27)), co("d482", 2, tous=1, crans=(1.0, 1.05)),
        *lieu("Şerefe !", "à la vôtre !", vu(S1, 8, "claque", z=(1.0, 1.04), ancre=(.40, .5)), "d"),
        P(Rafale([(n_(c), T, a) for T in (2, 1, .5) for c, a in (("c394", None), ("l2474", (.62, .27)), ("c378", None), ("n2412", None), ("b2268", (.5, .55)), ("x101", None), ("b2782", (.45, .52)), ("b2577", (.5, .62)))][:20]), 14),
        P(Ronde(n_("d342"), c=(.49, .525), r=.545), 13, "claque")]))
    # ---------------- block 6: goodbye (the song returns)
    C.append(Chapter("Fin", "TR0_vur", 0, [
        P(Trajet("tout", quand=(.08, .74)), 12, "fondu", .8),
        *lieu("Güle güle", "au revoir", vu("x440", 9, "fondu", .8, z=(1.0, 1.06)), "c", y=.24, T=.066, debut=.6),
        vu("l2395", 6, "fondu", .4, z=(2.28, 2.36), ancre=(.532, .56)),
        P(Fin(n_("l2441"), 4.5, z=(1.12, 1.55), ancre=(.485, .43)), 13, "fondu", .4)]))
    s = transitions.notes("TR0_vur")
    doux = 40 + int(np.argmin([s[i:i + 8].mean() for i in range(40, len(s) - 9)]))
    B = [("CA4b", 2, 5, .8, .05, GAINS[0]), ("CA2a", 2, transitions.meilleur("CA2a", 70), .8, .3, GAINS[1]), ("CA1b", 2, transitions.meilleur("CA1b", 62), .8, .3, GAINS[2]), ("TR0_vur", 2, 8, .5, .3, GAINS[3]), ("CA3a", 1, 20, .8, .08, GAINS[4]), ("TR0_vur", 1, doux, 6., .3, GAINS[5])]
    G = []
    i = 0
    for m, n, m0, fin, ent, ga in B:
        pp = [p for c in C[i:i + n] for p in c.plans]
        i += n
        for p in pp:
            if hasattr(p.vue, "pas"):
                p.vue.pas = 60 / R[m]["bpm"]
        G.append(Chapter(m + "_" + str(i), m, m0, pp, fin=fin, entree=ent, gain=ga))
    G.append(Chapter("silence", "TR0_vur", doux, [P(Noir(), 1)], fin=.1, entree=.05, gain=-90.))
    return G
