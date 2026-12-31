"""histoire.py: Lofoten, summer 2014 — the film shot by shot. Durations in music beats.
Thread: a relief map takes us from stage to stage; at each stop, the photos (tracking moves, scrolling panoramas)."""
from atelier.core.montage import *
BLANC = (250, 252, 255); ROUGE = (50, 60, 225)
NOMS = {os.path.splitext(f)[0]: f for f in os.listdir(D + "/originaux")}
def F(n):
    n = str(n)
    for k in (n, "DSCF" + n):
        if k in NOMS: return NOMS[k]
    raise FileNotFoundError(n)
SENS = ["avant", "droite", "haut", "gauche", "arriere", "droite", "avant", "gauche", "bas"]; _k = [0]
def ph(n, b=4, sens=None, lieu=None, tr="coupe", cy=.5, force=1., cx=.5, **k):
    """photo with a tracking move; direction chosen automatically and varied when not given"""
    if sens is None: sens = SENS[_k[0] % len(SENS)]; _k[0] += 1
    d = k.pop("dessus", None)
    if lieu:
        d0 = d; d = lambda o, t, re: tag((d0(o, t, re) if d0 else o), lieu, t, re)
    return P(Slide(F(n), sens, force, cy, cx), b, tr, dessus=d, **k)
def tag(o, txt, t, re, x=.5, y=.93):
    """place name: the same label as on the map; txt can be (text, x, y)"""
    if isinstance(txt, tuple): txt, x, y = txt
    e = min(max(0., (t - .35) / .35), max(0., re / .25)); return pin(o, txt, x, y, min(1., e), .060)
def pano(n, b=12, sens="droite", lieu=None, tr="fondu", dt=.5, **k): return P(Pano(F(n), sens), b, tr, dt=dt, dessus=(lambda o, t, re: tag(o, lieu, t, re)) if lieu else None, **k)
def soleil(o, t, re): return bloom(rays(o, t=t, force=.6, coul=(.80, .90, 1.)), .40)
def lueur(o, t, re): return bloom(o, .45, .70)
def mur(cases, b=8, tr="coupe", **k):
    """split screen: cases = [(n, x, y, w, h, entry (beats), direction)]"""
    return P(Split([(Photo(F(n), None, "avant", .6, plat=True), x, y, w, h, e * .5, s) for n, x, y, w, h, e, s in cases], fond=(250, 250, 246), j=.008), b, tr, **k)
ET = json.load(open(D + "/blender/carte/etapes.json"))["etapes"]; LIEU = dict(bodo="BODØ", stamsund="STAMSUND", nusfjord="NUSFJORD", fredvang="FREDVANG", kvalvika="KVALVIKA", reine="REINE", a="Å")
def trajet(k, sous, b=8, tr="zoom", dt=.5):
    """one leg of the map: we leave a stage, we arrive at the next one"""
    e = ET[k]; return P(Carte("carte", e["i0"] + 1, e["i1"], [(e["de"], LIEU[e["de"]], -.2, .30, None), (e["vers"], LIEU[e["vers"]], .70, 1., sous)]), b, tr, dt=dt)

def depart():
    def titre(o, t, re):
        o = write_text(o, "LOFOTEN", .29, .47, .15, "gros", BLANC, t=t - .5, sortie=re - 3.6, inter=.03, pas=.06, ombre=.22)
        return write_text(o, "NORVÈGE  –  ÉTÉ 2014", .29, .575, .046, "gros", BLANC, t=t - 1.3, sortie=re - 3.6, inter=.22, pas=.02, ombre=.22)
    eu = P(Carte("europe", 1, 210, [("paris", "PARIS", .12, .58, None), ("oslo", "OSLO", .34, .64, None), ("bodo", "BODØ", .56, 1., "CERCLE POLAIRE")]), 12, dessus=titre)
    relief = P(Carte("carte", 1, 17, [("bodo", "BODØ", -1., 2., "CERCLE POLAIRE")]), 2, "fondu", dt=.7)          # the relief rises out of the flat map
    return Chapter("Cap au nord", "LF1_b", 0, [eu, relief,
        ph(4603, 6, "avant", tr="zoom", dt=.5), ph(4601, 6, "droite"), ph(4623, 8, "droite", "BODØ", tr="glisse"), ph(4629, 4, "avant"), ph(4633, 4, "gauche"),
        trajet(0, "JOUR 2  –  FERRY"),
        ph(4641, 4, "droite", tr="zoom", dt=.4), ph(4656, 4, "avant"), ph(4659, 8, "avant", dessus=soleil), ph(4647, 4, "gauche"), ph(4671, 4, "arriere"), mur([(4634, 0, 0, .5, 1, 0, "g"), (4669, .5, 0, .5, 1, 1, "d")], 4),
        ph(4673, 4, "avant", tr="glisse"), ph(4676, 4, "arriere"), ph(4684, 8, "droite", "STAMSUND"), ph("IMG_2769", 4, "avant"), ph(4696, 4, "gauche"), ph(4694, 4, "avant"), ph(4691, 4, "droite"), ph(4686, 4, "avant"), ph(4697, 4, "gauche"), ph(4689, 8, "droite", tr="fondu", dt=.6)], fin=2.)
def cretes():
    return Chapter("Stamsund et Nusfjord", "LF2_a", 0, [
        ph(4698, 4, "avant"), ph(4699, 4, "haut"), ph("P1050745", 4, "droite"), ph(4707, 8, "droite", tr="glisse"),
        pano(4713, 16, "droite"), ph(4710, 4, "avant", tr="coupe"), ph(4719, 4, "arriere"), ph(4721, 4, "avant"), ph(4715, 8, "bas"),
        ph(4723, 4, "droite"), ph(4727, 8, "gauche", tr="glisse-"), ph(4730, 4, "avant"), ph(4745, 8, "avant", tr="zoom", dt=.4), pano(4755, 12, "gauche"),
        ph(4750, 8, "haut", dessus=lueur), mur([("P1050750", 0, 0, .5, 1, 0, "g"), ("P1080628", .5, 0, .5, 1, 1, "d")], 4), ph(4760, 4, "droite"), ph("P1080639", 4, "avant"), ph(4766, 4, "gauche"), ph("IMG_2770", 4, "avant"), ph("IMG_2791", 4, "arriere", tr="fondu", dt=.5),
        trajet(1, "JOUR 4  –  À PIED"),
        ph(4772, 4, "droite", tr="zoom", dt=.4), ph("P1050807", 4, "avant"), ph("P1050827", 4, "arriere"), pano(4778, 12, "droite"),
        ph(4792, 8, "bas", tr="fondu", dt=.5), ph(4797, 4, "avant"), ph("P1080714", 4, "droite"), ph("P1080732", 4, "avant"),
        mur([(4829, 0, 0, .34, 1, 0, "b"), (4810, .34, 0, .32, 1, 1, "h"), (4831, .66, 0, .34, 1, 2, "b")], 8), ph(4807, 8, "droite", "NUSFJORD", tr="glisse"), ph(4808, 4, "avant"),
        ph(4825, 8, "avant", tr="fondu", dt=.6),                                                        # lull in the music: still water
        ph("P1080770", 4, "avant"), ph(4824, 4, "haut"), ph("P1080796", 4, "droite"), ph("P1080733", 8, "arriere", tr="fondu", dt=.5), ph(4844, 4, "gauche"),
        ph(4812, 4, "avant", tr="glisse"), ph(4820, 4, "arriere"), ph(4821, 8, "droite")], fin=2.)
def brume():
    return Chapter("Brume et Kvalvika", "LF2_b", 0, [
        trajet(2, "JOUR 5  –  À PIED", tr="coupe"),
        ph(4846, 8, "avant", tr="fondu", dt=.6), ph("P1050923", 4, "haut"), ph(4849, 4, "droite"), pano(4855, 16, "droite", dt=.7), ph("IMG_2828", 8, "bas", tr="fondu", dt=.6),
        ph("IMG_2839", 4, "avant"), ph(4860, 8, "droite", "FREDVANG", tr="glisse"), ph("IMG_2841", 4, "avant"), ph("IMG_2842", 4, "gauche"), ph("IMG_2853", 4, "avant"), ph("IMG_2876", 4, "haut"), ph(4874, 8, "droite", tr="fondu", dt=.6),
        trajet(3, "JOUR 6  –  À PIED"),
        ph(4885, 4, "droite", tr="zoom", dt=.4), ph("P1080861", 4, "avant"), ph(4881, 8, "avant", tr="glisse"), ph(4982, 4, "haut"), ph(4988, 4, "avant"), ph(4985, 4, "droite"), ph(4908, 4, "gauche"), ph(4878, 4, "avant"),
        ph(4888, 12, "haut", tr="fondu", dt=.8),                                                          # lull in the music: we climb, the beach comes into view
        pano(4890, 16, "gauche", ("KVALVIKA", .5, .27), tr="coupe"),                                       # the music picks up: the panorama bursts open
        ph(4896, 8, "avant", tr="fondu", dt=.5), ph(4899, 4, "droite"), ph(4900, 4, "arriere"), ph("P1080910", 4, "avant"), ph(4910, 8, "droite", tr="glisse"), pano(4913, 12, "droite")], fin=2.5)
def sud():
    def fin(o, t, re):
        o = write_text(o, "LOFOTEN", .5, .34, .15, "gros", BLANC, t=t - 1., sortie=re - .6, inter=.04, pas=.06, ombre=.3)
        return write_text(o, "31 JUILLET  –  10 AOÛT 2014", .5, .43, .034, "gros", BLANC, t=t - 2.2, sortie=re - .6, inter=.25, pas=.02, ombre=.3)
    return Chapter("Jusqu'au bout de la route", "LF1_a", 0, [
        ph(4993, 8, "haut", tr="fondu", dt=.6), ph(4998, 4, "avant"), ph(5001, 4, "arriere"), ph(5010, 8, "droite", "KIRKEFJORD", tr="glisse"), ph(5012, 8, "avant"), ph("P1060011", 4, "gauche"),
        trajet(4, "JOUR 7  –  BATEAU"),
        ph(5315, 4, "arriere", tr="zoom", dt=.4), ph("P1090019", 4, "avant"), ph(5352, 4, "avant"), ph(5365, 4, "droite"), ph(5360, 4, "gauche"), ph(5376, 8, "avant", tr="glisse"),
        ph(5395, 8, "droite", "REINE", dessus=lueur, tr="fondu", dt=.5), ph(5405, 8, "gauche"), ph(5424, 4, "avant"), ph("P1090100", 4, "arriere"),
        ph(5449, 8, "bas", tr="monte"), ph(5467, 8, "droite"), ph(5475, 4, "avant"), ph(5486, 4, "haut"), ph(5492, 4, "droite"), ph(5494, 8, "bas", tr="fondu", dt=.5),
        trajet(5, "JOUR 10  –  À PIED"),
        ph(5505, 4, "avant", tr="zoom", dt=.4, force=2.6, cx=.03, cy=1.), ph(5507, 4, "droite"), ph(5516, 4, "gauche"), pano(5536, 12, "droite"), ph(5524, 8, "avant", tr="fondu", dt=.5),
        trajet(6, "RETOUR  –  FERRY"),
        ph(5549, 12, "droite", tr="zoom", dt=.4), ph("P1090225", 8, "avant", dessus=soleil, tr="fondu", dt=.6), ph(5551, 8, "arriere", tr="fondu", dt=.7, dessus=lueur), ph("P1090240", 4, "avant", tr="fondu", dt=.6),
        ph(5561, 14, "avant", tr="fondu", dt=1., force=.6, dessus=fin), P(Black((8, 10, 14)), 4, "fondu", dt=1.5)], fin=4.)
def film(): return [depart(), cretes(), brume(), sud()]
