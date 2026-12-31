"""story.py: Cappadocia, 20-26 September 2009 — FINAL FILM (25 Dec 2026), theme atelier/themes/ivory_cartouche.py. The best of versions A ("everything is rock"), B ("friends first") and C ("the Ottoman miniature"),
following work/final_recipe.md. Full-frame photos; cartouches, title cards and map from C; group refrain from B; rock window, lamp, wall of niches and shadows from A (redone).
No narration: the place names in Turkish with their translation, the days, "the friends", "cheers", "goodbye". Six pieces of music in six blocks (list B at the end of film())."""
import json, glob, os
from atelier import project
import numpy as np
from atelier.core.montage import P, Chapter
from atelier.themes import ivory_cartouche
from atelier.themes import colour_plates
from atelier.themes import carved_stone
from atelier.themes.ivory_cartouche import View, Punch, Night, Title, Map, Passage, Refrain, Wall, Circle, Glow, Burst, Parts, End, Black, Portrait, Journey, place
from atelier.themes.colour_plates import Divided, Walk
R = json.load(open(project.D + "/work/rhythm.json"))
PRE = {"x": "XA_cappadoce", "c": "CL_P1010", "n": "NA_IMG", "b": "BE_DSCF", "h": "CH_IMGP"}

GAINS = [.8, -2., .5, -4.2, 2.0, 1.8]          # same loudness for all the blocks (dB), measured on the preview

def bar_levels(m):
    """the level (dB) of each bar of the track m, as `atelier rhythm` measured it"""
    return np.array(R[m]["db"])

def entry_bar(m, near, span=3):
    """the bar where a block of the track m may start: the loudest downbeat within `span` bars of `near` (the film had its own, finer, helper)"""
    s = bar_levels(m); a = max(0, near - span)
    return a + int(np.argmax(s[a:near + span + 1]))

def n_(c):
    """short name -> file name: x237 (XA), c279 (CL), n2336 (NA), b2269 (BE), h0157 (CH), l2441 (LA), d481 (photos picked by the group), v517 (LIVRE)"""
    if c[0] == "V" or "_" in c:
        return c
    if c[0] in PRE:
        return PRE[c[0]] + c[1:]
    pattern = {"l": "LA?_DSCN", "d": "DI*", "v": "LIVRE_*"}[c[0]] + ("" if c[0] == "l" else "*") + c[1:] + ".jpg"
    return os.path.basename(glob.glob(project.D + "/originals/" + pattern)[0])[:-4]

S1, S3, S4 = "V_DI6_CT481_long", "V_DI6_CT483_long", "V_DI6_CT484_long"
# ---- the enhancement chain, photo by photo (see the header of ivory_cartouche.py)
ivory_cartouche.RAW.update({n_(c) for c in ("x383", "c269", "d469", "d085", "d275", "d260", "v517", "c338", "c330", "d481", "d482", "d483", "d484", "d342", "l2732", "x283", "c279", "l2441", "l2440", "l2395", "c467", "d441", "c368", "c394", "l2664", "b2270", "d252")})
ivory_cartouche.UNGRADED.update({n_("l2441"), n_("l2395")})
ivory_cartouche.WARMTH.update({n_("d085"): (12, .95), n_("d260"): (10, .95)})
ivory_cartouche.SHADOW.update({n_("d275"): (38, 5)})
ivory_cartouche.EVENING.update({n_("d482"): 1., n_("d342"): .7, n_("l2732"): .6, S1: .5, S3: .9, S4: .9})
ivory_cartouche.TINT.update({n_("d482"): (.92, .99, 1.04), n_("d085"): (.90, .99, 1.04), n_("x383"): (1.07, 1.0, .94), n_("d260"): (.84, .98, 1.10), S1: (1.05, .97, 1.02), S4: (.86, .98, 1.09), S3: (.90, .99, 1.05)})
ivory_cartouche.SOFT.update({n_("x383"): (3, 3)})
ivory_cartouche.RED.update({n_("x283"): .80, n_("n2355"): .82, n_("x383"): .76, n_("n2361"): .72, S1: .80})
G252 = n_("d252")

def vw(c, T=4, tr="cut", dt=.3, **k):
    return P(View(n_(c), **k), T, tr, dt)

def co(c, T=6, tr="cut", dt=.3, every=None, notches=(1.0, 1.10), **k):
    """slow, continuous push-in (successive stepped zooms were dropped after review)"""
    return P(View(n_(c), z=(notches[0], min(notches[-1], notches[0] + .12)), **k), T, tr, dt)

def ti(tu, fr, c, date, T=7, tr="page", dt=.8, **k):
    return P(Title(tu, fr, n_(c), date, **k), T, tr, dt)

def mp(start, end, stage=None, T=8, tr="page", dt=.8, **k):
    return P(Map(start, end, stage, **k), T, tr, dt)

def re(c, tu, fr, T=8, tr="slap", dt=.3, **k):
    return P(Refrain(n_(c), tu, fr, **k), T, tr, dt)

def di(cs, T, tr="slap", dt=.3, anchor=None, zs=None, **k):
    return P(Divided([n_(c) for c in cs], anchors={n_(a): v for a, v in (anchor or {}).items()}, zs={n_(a): v for a, v in (zs or {}).items()}, **k), T, tr, dt)

def pa(cr, cd, T=6, tr="cut", dt=.3, continuation=5, tr2="cut", anchor=None, **k):
    """passing through a hole in the rock, then the arrival photo picked up again on a cut"""
    return [P(Passage(n_(cr), n_(cd), anchor=anchor, **k), T, tr, dt), P(View(n_(cd), z=(1.0, 1.05), anchor=anchor), continuation)]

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
    C.append(Chapter("Opening", "CA4b", 0, [
        *pa("x358", "x345", 7, continuation=3),
        ti("Kapadokya", "Cappadoce", "x406", "EYLÜL 2009 · septembre 2009", 7),
        *place("Arkadaşlar", "les amis", vw("d441", 7, "arc", .7, z=(1.0, 1.04)), "c")]))
    C.append(Chapter("Guzelyurt", "CA4b", 0, [
        P(Journey(1, ("Güzelyurt", "le beau pays", "20 EYLÜL · 20 septembre")), 8, "crossfade", .6),
        di(["c270", "c272"], 4, "arc", .7), vw("c269", 4, "slap", z=(1.0, 1.0)),
        *place("Kızıl Kilise", "l’église rouge", [vw("x004", 3, "slide", .4), vw("x005", 3)]),
        *pa("x003", "x017", 6, continuation=6), vw("l2381", 3, "slap"), vw("x023", 3, "flash"),
        co("x053", 6, "slap"), vw("c330", 3),
        *place("Nar Gölü", "le lac du cratère", vw("h0161", 6, "slide", .4)),
        re("c338", "Birinci gün", "premier jour", 7, click=1)]))
    place("Yayla", "le haut plateau", C[-1].shots[6], "l")
    # ---------------- block 2: Ihlara, Selime, Derinkuyu (CA2a, the ney: less time per shot)
    C.append(Chapter("Ihlara", "CA2a", 0, [
        P(Journey(2, ("Ihlara Vadisi", "la vallée d’Ihlara", "21 EYLÜL · 21 septembre")), 6, "page", .8),
        vw("x074", 3, "arc", .7), vw("x107", 2, "slap"),
        P(Walk([n_(c) for c in ("l2452", "l2458", "l2459")]), 4, "slide", .4),
        *place("Kiliseler", "les églises peintes", [vw("x092", 2, "slap"), vw("x098", 2), vw("x108", 2)]),
        co("c348", 4, "slap", every=1),
        *place("Belisırma", "au bord de l’eau", vw("x117", 4, "slide", .4)), co("c368", 3, "slap", every=1, notches=(1.0, 1.05, 1.10)), vw("x149", 3),
        re("d085", "İkinci gün", "deuxième jour", 5, click=1)]))
    C.append(Chapter("Selime", "CA2a", 0, [
        P(Journey(3, ("Selime", "la cathédrale de roche", "22 EYLÜL · 22 septembre")), 6, "page", .8),
        vw("x162", 3, "arc", .7), vw("x163", 3, "slap"), co("c402", 3, every=1, notches=(1.0, 1.15, 1.32), anchor=(.52, .86)), vw("b2564", 3, "slide", .4), vw("n2315", 3, z=(1.0, 1.0)),
        *place("Derinkuyu", "la ville souterraine", vw("n2361", 4, "crossfade", .4, z=(1.0, 1.04)), "r"),
        P(Glow(n_("n2355"), ((.15, .62), (.40, .50), (.58, .28)), z=(1.0, 1.04)), 4), P(Glow(n_("n2362"), ((.25, .7), (.55, .35))), 3),
        vw("x175", 3, z=(1.0, 1.12)),
        *pa("c399", "c421", 5, continuation=4, departure=.12, halo=.0)]))
    place("Çat Vadisi", "la vallée de Çat", C[-1].shots[-1], "l")
    # ---------------- block 3: dovecotes, walls of niches, Mustafapaşa, bivouac (CA1b)
    C.append(Chapter("Niches", "CA1b", 0, [
        *place("Güvercinlikler", "les pigeonniers peints", di(["c428", "c419", "x193"], 6, "slap", every=1)),
        vw("d260", 3, "slap", z=(1.0, 1.0)),
        P(Wall(n_("n2376"), [b338(.333, .400, .040, .054), b338(.403, .363, .040, .054), b338(.661, .363, .043, .058), b338(.728, .357, .049, .066), b338(.434, .602, .052, .069), b338(.573, .580, .045, .060), b338(.645, .544, .053, .070)], tr="Kızlar", fr="les filles", z=1.3, anchor=(.6, .3), rows=2), 10, "crossfade", .5),
        P(Wall(n_("n2376"), [b338(.589, .360, .045, .060), b338(.307, .584, .060, .079), b338(.771, .536, .064, .085), b338(.212, .583, .048, .064), bu(.197, .324)], tr="Erkekler", fr="les garçons", z=1.3, anchor=(.6, .3), mirror=True, rows=2), 9, "slide", .5),
        re("d275", "Üçüncü gün", "troisième jour", 7, click=1)]))
    C.append(Chapter("Mustafapasa", "CA1b", 0, [
        P(Journey(4, ("Mustafapaşa", "l’ancienne Sinasos", "23 EYLÜL · 23 septembre")), 9, "page", .8),
        di(["x245", "x249"], 4, "arc", .7), co("l2587", 3, "slap", every=1, notches=(1.0, 1.10, 1.20), anchor=(.5, .72)),
        *place("Nazar", "l’œil qui protège", vw("c449", 6, "slap")),
        *place("Ortahisar", "la forteresse du milieu", vw("x266", 6, "slide", .4)),
        vw("x283", 5, "slap", z=(1.0, 1.0)),
        *place("Sürü", "le troupeau", di(["x233", "x236"], 6, "slap", every=3)),
        *place("Kamp", "le bivouac", vw("x295", 6, "slide", .4)), vw("x298", 3, "slap"), vw("c470", 4, "crossfade", .5),
        re("c467", "Dördüncü gün", "quatrième jour", 7, click=1)]))
    # ---------------- block 4: fairy chimneys, Avanos (TR0_vur, the song of the trip)
    C.append(Chapter("Valleys", "TR0_vur", 0, [
        P(Journey(5, ("Peri Bacaları", "les cheminées de fée", "24 EYLÜL · 24 septembre")), 8, "page", .8),
        *place("Balonlar", "les montgolfières", vw("x301", 6, "arc", .7)), vw("x303", 2, "flash"),
        *place("Uçhisar", "la forteresse de la pointe", co("x311", 6, "slap", notches=(1.0, 1.08, 1.16))), vw("c483", 3),
        *place("Aşk Vadisi", "la vallée de l’Amour", vw("h0352", 6, "slide", .4, z=(1.30, 1.30), pan=(.22, .78))),
        P(Walk([n_(c) for c in ("l2661", "x390", "l2688")]), 4, "slap", .3), vw("b2795", 3, "slap"),
        P(Parts([n_(c) for c in ("c515", "l2657", "x377")], (.42, .32, .26), anchors={n_("l2657"): (.5, .30), n_("c515"): (.56, .5)}), 7, "slap", .3),
        vw("x363", 3, "slap"),
        *place("Çay", "le thé", vw("x383", 5, z=(1.37, 1.37), anchor=(.535, .52)), "r"),
        *place("Güllüdere", "la vallée des roses", vw("x352", 5, "slide", .4)),
        *place("Kızılçukur", "la vallée rouge", P(Walk([n_(c) for c in ("x395", "x407", "b2828")], every=2.5), 8, "slap", .3)),
        re("v517", "Beşinci gün", "cinquième jour", 7, click=1), vw("x426", 3, "slap"),
        *place("Gün batımı", "le coucher du soleil", vw("x435", 6, "crossfade", .6))]))
    C.append(Chapter("Avanos", "TR0_vur", 0, [
        P(Journey(6, ("Kızılırmak", "le fleuve rouge", "25 EYLÜL · 25 septembre")), 7, "page", .8),
        *place("Sarıhan", "le caravansérail", vw("x463", 5, "arc", .7)), co("l2718", 4, "slap", every=1, notches=(1.0, 1.06, 1.12)),
        *place("Avanos", "la ville des potiers", vw("x502", 6, "slap", z=(1.0, 1.05))),
        re("d469", "Altıncı gün", "sixième jour", 6, click=0)]))
    # ---------------- block 5: the evenings (CA3a, the party)
    C.append(Chapter("Evenings", "CA3a", 0, [
        *place("Gölge oyunu", "le théâtre d’ombres", P(Night(n_("h0273"), z=(1.0, 1.10), anchor=(.62, .62)), 7, "crossfade", .4), "l", before=.5),
        vw(S4, 3, z=(1.0, 1.03), anchor=(.385, .5)), vw(S3, 2, z=(1.0, 1.03), anchor=(.60, .5)),
        vw("l2732", 3, z=(1.0, 1.0), anchor=(.5, .27)), co("d482", 2, every=1, notches=(1.0, 1.05)),
        *place("Şerefe !", "à la vôtre !", vw(S1, 8, "slap", z=(1.0, 1.04), anchor=(.40, .5)), "r"),
        P(Burst([(n_(c), T, a) for T in (2, 1, .5) for c, a in (("c394", None), ("l2474", (.62, .27)), ("c378", None), ("n2412", None), ("b2268", (.5, .55)), ("x101", None), ("b2782", (.45, .52)), ("b2577", (.5, .62)))][:20]), 14),
        P(Circle(n_("d342"), c=(.49, .525), r=.545), 13, "slap")]))
    # ---------------- block 6: goodbye (the song returns)
    C.append(Chapter("End", "TR0_vur", 0, [
        P(Journey("all", when=(.08, .74)), 12, "crossfade", .8),
        *place("Güle güle", "au revoir", vw("x440", 9, "crossfade", .8, z=(1.0, 1.06)), "c", y=.24, T=.066, start=.6),
        vw("l2395", 6, "crossfade", .4, z=(2.28, 2.36), anchor=(.532, .56)),
        P(End(n_("l2441"), 4.5, z=(1.12, 1.55), anchor=(.485, .43)), 13, "crossfade", .4)]))
    s = bar_levels("TR0_vur")
    soft = 40 + int(np.argmin([s[i:i + 8].mean() for i in range(40, len(s) - 9)]))
    B = [("CA4b", 2, 5, .8, .05, GAINS[0]), ("CA2a", 2, entry_bar("CA2a", 70), .8, .3, GAINS[1]), ("CA1b", 2, entry_bar("CA1b", 62), .8, .3, GAINS[2]), ("TR0_vur", 2, 8, .5, .3, GAINS[3]), ("CA3a", 1, 20, .8, .08, GAINS[4]), ("TR0_vur", 1, soft, 6., .3, GAINS[5])]
    G = []
    i = 0
    for m, n, m0, end, entry, ga in B:
        pp = [p for c in C[i:i + n] for p in c.shots]
        i += n
        for p in pp:
            if hasattr(p.view, "step"):
                p.view.step = 60 / R[m]["bpm"]
        G.append(Chapter(m + "_" + str(i), m, m0, pp, end=end, entry=entry, gain=ga))
    G.append(Chapter("silence", "TR0_vur", soft, [P(Black(), 1)], end=.1, entry=.05, gain=-90.))
    return G
