"""histoire.py: Colombia, September 2013. An expedition among friends, no narration: only the place names.
The stars: nature, the animals, the people of the Sierra. The laughs: the gang. Music: later (silent rhythm at 100 bpm)."""
import json
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes import bright
from atelier.themes.bright import *
from atelier.core import photos
from atelier.maps import light_map
bright.FEUILLE = "IMG_1555"
R = json.load(open(project.D + "/work/rythme.json")); PAS = [.6]; M = sorted(R)[0]
def n_(x): return next(k for k in photos.FICH if k.endswith(f"_{x}") and not k.startswith("MVI"))          # IMG_, or STA_/STB_ (photos used for stitching)
def pl(x, T=6, tr="coupe", dt=.6, **k):
    """photo: full screen when it is landscape, shown as a print when it is portrait"""
    n = n_(x); return P(Tirages(n, **{a: b for a, b in k.items() if a in ("lieu", "dit", "haut", "fond")}) if bright.debout(n) else Plein(n, **k), T, tr, dt)
def pg(x, T=8, tr="fondu", dt=.8, **k): return P(Plein(n_(x), z=(1.0, 1.02), **k), T, tr, dt)          # full frame even when the photo is portrait: for the portraits of the local people
def ti(xs, T=8, tr="coupe", dt=.6, **k): return P(Tirages([n_(x) for x in xs], pas=PAS[0], **k), T, tr, dt)
def vi(x, debut, T, tr="coupe", dt=.6, vitesse=1., gain=0., **k): return P(Film(f"MVI_{x}", debut, round(T * PAS[0] * vitesse + 1.4, 1), vitesse, **k), T, tr, dt)          # silent videos: no sound effects wanted on this film
def le(mot, x, sous="", T=10, tr="feuilles", dt=1.1, **k): return [P(Lettres(mot, n_(x), sous, **k), T, tr, dt), P(Plein(n_(x), ancre=(.54, .5), z=(1.03, 1.08)), 3, "fondu", .8)]          # the title ends on the photo at (.54, .5, 1.03): the next shot starts from there
JAUNE, BLEU, ROUGE = effects.YELLOW, effects.BLUE, effects.RED; VERT = (70, 130, 40); SABLE = (150, 205, 235); OCRE = (40, 120, 215)

ETAPES = [("Bogotá", (4.71, -74.07)), ("Salento", (4.64, -75.57), "IMG_1677"), ("Otún Quimbaya", (4.73, -75.58), "IMG_1865"), ("Santa Marta", (11.24, -74.20), "avion", True), ("la Cité perdue", (11.04, -73.93), "IMG_1886"), ("Tayrona", (11.31, -73.92), "IMG_1886"), ("Cartagena", (10.39, -75.51), "IMG_1865")]
MENTIONS = [("COLOMBIE", (6.6, -73.4)), ("mer des Caraïbes", (12.6, -76.8), "mer"), ("océan Pacifique", (5.4, -80.2), "mer"), ("les Andes", (3.3, -75.2)), ("Sierra Nevada", (10.3, -73.55))]
DECOR = [("eglise", (5.5, -73.35), .085, 0), ("palmier", (5.25, -75.85), .10, 1), ("cafe", (4.15, -75.95), .07, 1), ("toucan", (5.75, -74.85), .075, 2),          # drawings generated with Gemini (AI), in the palette of the map: (name, (lat, lon), size, stage at which it pops up)
         ("terrasses", (10.6, -73.25), .075, 4), ("hamac", (11.72, -73.75), .08, 5), ("voilier", (12.0, -75.0), .07, 5), ("tour", (10.85, -76.25), .085, 6)]
RELIEF = [([(1.0, -77.6), (2.5, -76.9), (4.0, -76.4), (5.5, -76.05), (7.0, -76.1), (7.8, -76.0)], .62, .30),                    # Western cordillera
          ([(1.2, -77.0), (2.3, -76.3), (3.5, -75.9), (4.8, -75.4), (6.0, -75.3), (7.3, -75.2), (8.0, -74.9)], .95, .34),   # Central cordillera
          ([(1.5, -76.2), (2.8, -75.0), (4.0, -74.2), (5.2, -73.6), (6.4, -72.9), (7.3, -72.6), (8.6, -73.0), (10.0, -73.0), (10.8, -72.8)], .85, .42),   # Eastern cordillera, then Perijá
          ([(7.3, -72.6), (8.5, -71.2), (9.5, -70.2)], .8, .35), ([(1.0, -77.5), (-1.0, -78.5), (-3.0, -79.0)], .9, .5),   # Mérida; Andes of Ecuador
          ([(8.4, -82.5), (8.6, -80.8), (9.1, -79.3), (8.6, -77.8)], .4, .22),                                              # Panama
          ([(10.83, -73.7), (10.9, -73.45)], 1.25, .26)]                                                                    # Sierra Nevada de Santa Marta
def ra(xs, T=2, tr="flash", dt=.3): return [P(Plein(n_(x), z=(1.09, 1.0)), T, tr if i == 0 else "flash", dt if i == 0 else .3) for i, x in enumerate(xs)]          # burst: one photo per strong beat
def co(x, T=6, tr="coupe", dt=.5, **k): return P(Coup(n_(x), **k), T, tr, dt)                                     # push-in in steps
def mo(xs, g=None, T=7, tr="coupe", dt=.5, **k): return P(Mosaique([n_(x) for x in xs], g, tous=1, **k), T, tr, dt)   # split screen
def pe(xs, T=12, tr="coupe", dt=.5, **k): return P(Pellicule([n_(x) for x in xs], **k), T, tr, dt)               # film strip
def vr(xs, T=10, tr="coupe", dt=.5, **k): return P(Vrac([n_(x) for x in xs], tous=1, **k), T, tr, dt)             # prints thrown on the table
def film():
    C = []
    # Opening follow-spot: on a photo that shows only the men
    C.append(Chapter("Ouverture", M, 0, [
        P(Lettres("COLOMBIE", n_(1705), "septembre 2013"), 12, "fondu", 1.), P(Plein(n_(1705), ancre=(.54, .5), z=(1.03, 1.07)), 3, "fondu", .8),
        P(Sequence("envol"), 17, "zoom", .6), P(Plein(n_(1701), z=(1.0, 1.05)), 3),          # Blender: the camera rushes down a corridor of prints and lands on the valley
        P(Poursuite(n_(1896)), 8, "iris", .7),
        P(light_map.LightMap(ETAPES, "Le voyage", labels=MENTIONS, relief=RELIEF, decor=DECOR, paper=True, max_zoom=6.5), 30, "fondu", 1.)]))
    C.append(Chapter("Bogota", M, 0, [
        *le("BOGOTÁ", 1437, "", bandes=(ROUGE, BLEU)),
        mo([1440, 1435, 1431], "3c", 6, "glisse"), *ra([1462, 1449], 3), pl(1489, 3, "iris", .6), vi(1493, 44, 6, "fondu", .4, gain=-4.), pl(1490, 3, "zoom", .5), pl(1421, 4, "pose", .6)]))
    C.append(Chapter("Jardin", M, 0, [
        *le("JARDIN", 1558, "le jardin botanique du Quindío", fond=VERT, bandes=(JAUNE, ROUGE)),
        mo([1555, 1561, 1576], "3c", 6, "monte"), mo([1626, 1622, 1625], "3c", 6, "glisse-"), *ra([1631, 1634, 1573, 1605], 2, "zoom", .5), ti([1583], 4, "pose", .6)]))
    C.append(Chapter("Cafe", M, 0, [
        *le("SALENTO", 1644, "", fond=OCRE, bandes=(BLEU, JAUNE)),
        *ra([1647, 1645, 1650]), co(1649, 6, "zoom"), mo([1652, 1651, 1661], "3c", 6, "monte-"), pl(1677, 4, "glisse"), *ra([1679, 1680], 3, "monte", .5)]))
    C.append(Chapter("Cocora", M, 0, [
        *le("COCORA", 1707, "la vallée des palmiers de cire", fond=JAUNE, bandes=(VERT, BLEU)),
        P(Pano("pano_cocora.jpg", x=(.15, .9), ref="IMG_1705"), 7, "fondu", .6), mo([1708, 1716, 1706, 1720], "4c", 7, "glisse"), pl(1714, 4, "zoom"), pl(1698, 4, "glisse"), pl(1699, 3),
        P(HorsCadre(n_(1725), fond=VERT), 5, "feuilles", 1.), pl(1713, 3, "glisse-"), co(1738, 6, "pose", .6), *ra([1736, 1737], 2, "monte"), pl(1741, 5, "luma", .8)]))
    C.append(Chapter("Foret", M, 0, [
        *le("FORÊT", 1774, "", fond=VERT, bandes=(JAUNE, OCRE)),
        pl(1763, 4), mo([1759, 1776], "2", 5, "bandes", .7), pl(1783, 3, "zoom"), pe([1855, 1850, 1842, 1845, 1846, 1847], 12, "monte"),
        pl(1865, 4, "feuilles", 1.), vi(1869, 6, 7, "iris", .6, vitesse=2., gain=-6.), pl(1876, 4, "glisse")]))
    C.append(Chapter("Sierra", M, 0, [
        *le("SIERRA", 1909, "", fond=BLEU, bandes=(VERT, JAUNE)),
        pl(1880, 3, ancre=(.36, .52), z=(1.22, 1.28)), pl(1885, 4, "glisse"), *ra([1886, 1889]), pl(1890, 4, "zoom"), vr([1898, 1906, 1913, 1935, 1939], 10, "pose", .6),
        pl(2002, 3, "monte"), vi(2048, 2, 8, "glisse", vitesse=1.4, gain=-4.), mo([2009, 2013], "2", 5, "bandes", .7)]))
    C.append(Chapter("Gardiens", M, 0, [
        # the people who live here: no title, no effect on them; straight cuts, each one shown whole, alternating portrait, landscape and gesture
        pl(1999, 5, "luma", .8), pl(2000, 4), pg(1964, 5, "coupe"), pl(1966, 5), pl(1981, 4), pl(1986, 3), pg(1985, 5, "coupe"), pl(1977, 5), pl(2022, 5, "luma", .8), pg(1987, 5, "coupe"), pl(2016, 3), pg(1994, 5, "coupe"), pl(1969, 4)]))
    C.append(Chapter("Cite", M, 0, [
        *le("TEYUNA", 2094, "la Cité perdue", fond=VERT, bandes=(OCRE, JAUNE)),
        mo([2057, 2087, 2032], "3c", 7, "monte"), *ra([2090, 2108, 2121], 2, "zoom"), pl(2124, 5), pl(2127, 3),
        vi(2068, 14, 7, "coupe", gain=12.), pl(2119, 3), pl(2128, 3)]))
    C.append(Chapter("Tayrona", M, 0, [
        *le("TAYRONA", 2181, "", fond=SABLE, bandes=(BLEU, JAUNE)),
        pl(2140, 4), ti([2096], 4, "pose", .6), pe([2179, 2180, 2178, 2164, 2165, 2155], 12, "glisse"), ti([2163], 4, "pose", .6), pl(2192, 4, "zoom"), pl(2166, 4, "glisse-"), co(2154, 6, "iris", .6)]))
    C.append(Chapter("Carthagene", M, 0, [
        *le("CARTAGENA", 2217, "", fond=OCRE, bandes=(JAUNE, ROUGE)),
        mo([2216, 2252, 2246, 2254], "4", 7, "bandes", .7), pl(2251, 3, "glisse"), mo([2206, 2255, 2268], "3c", 6, "monte"), pl(2272, 3, "glisse-"), co(2264, 6, "zoom"),
        pl(1785, 6, "fondu", .8), P(Sequence("retour"), 15, "zoom", .6), P(Plein(n_(1882), z=(1.0, 1.08)), 8)], fin=3.))
    # one piece of music per large block, played straight through; no more pan flute (dropped after review): only "Les Copains" until the cumbia and the salsa are ready
    B = [("CO3a", 4), ("CO2a", 2), ("CO3b", 3), ("CO4a", 2)]; G = []; i = 0          # the whistled song (Les Copains) in small doses, never as the opening
    for m, n in B:
        pp = [p for c in C[i:i + n] for p in c.plans]; i += n
        for p in pp:
            if hasattr(p.vue, "pas"): p.vue.pas = 60 / R[m]["bpm"]
        G.append(Chapter(m + str(i), m, 0, pp, fin=3.))
    return G
