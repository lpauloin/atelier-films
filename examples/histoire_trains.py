"""histoire.py: "Le rail en miniature", a film about a model railway. Durations in music beats."""
from atelier.core.montage import *
from atelier.video.clips import Passage
BLANC = (214, 217, 219); CREME = (200, 214, 219)          # just under the highlight threshold: the titles do not bleed; ORANGE = (60, 130, 240)
def feux(o, t, re): return bloom(o, .55, seuil=.80, rayon=.045, coul=(.55, .82, 1.))
def nuit(o, t, re): return dust(feux(balai(o, t, re), t, re), t, .22, coul=(120, 180, 255))
def titre(txt, y=.56, taille=.34, coul=BLANC, sous=None, retard=.3, x=.5):
    def f(o, t, re):
        o = write_text(o, txt, x, y, taille, "gros", coul, t=t - retard, sortie=re - .15, inter=.01)
        return write_text(o, sous, x, y + taille * .42 + .05, .034, "demi", coul, t=t - retard - .7, sortie=re - .15, inter=.35, pas=.02) if sous else o
    return f
def lignes(L, ombre=.45):
    """several lines over the image, easy to read: [(text, y, size, font, delay[, x])]"""
    def f(o, t, re):
        for l in L:
            txt, y, ta, po, rt = l[:5]; x = l[5] if len(l) > 5 else .5; g = po == "gros"; ta = ta if g else ta * 1.3; k = dict(t=t - rt, sortie=re - .2, inter=.03 if g else .14, pas=.03 if g else .02)
            for dx, dy, al in ((.0030, .0050, .55), (.0012, .0022, .9)): o = write_text(o, txt, x + dx * min(ta, .06) / .04, y + dy * min(ta, .06) / .04, ta, po, (8, 6, 4), alpha=al * (.6 if g else 1), **k)          # drop shadow
            o = write_text(o, txt, x, y, ta, po, BLANC, ombre=ombre, **k)
        return o
    return f
def et(*fs):
    def f(o, t, re):
        for g in fs: o = g(o, t, re)
        return o
    return f
def dp(h, decor, b=8, sens="avant", nom=None, tr="coupe", force=1., file=0., amb=None, voie=0., **k):
    p = P(Diorama(h, None if decor == "brut" else decor, sens, force, file=file, voie=voie), b, tr, nom=nom, **k); p.amb = amb or AMB.get(decor); return p
AMB = {"depot": (142803, 14), "alpes": (145012, 40), "campagne": (145734, 30)}          # train noise carried on under the photos
def _tr(h, decor, sens, force): return Diorama(h, None if decor == "brut" else decor, sens, force)
def vis(n, b=8, sens="avant", tr="fondu", amb=None, **k):
    v = Photo(f"visuels/{n}.png", None, sens, 1.2, plat=True); v.g["force"] = .2; p = P(v, b, tr, dt=.9, **k); p.amb = amb; return p
def cl(n, debut, b, T, decor=None, nu=0., hz=.72, mode="fluide", nom=None, tr="coupe", son=True, gain=0., bp=None, dec=0., z0=1., cy=.5, **k):
    """video passage: b = beats shown; bp = beats prepared (to reuse a passage already cut out); dec = offset in seconds"""
    c = Clip(Passage(n, debut, (bp or b) * T + .9, decor, nu, hz, mode), son, dec=dec, z0=z0, cy=cy); c.gain = gain; return P(c, b, tr, nom=nom, **k)
def balai(o, t, re, v=.11):
    """a lamp of the depot passing by: a band of soft light that crosses the image"""
    H, W = o.shape[:2]; x = ((t * v) % 1.6 - .3) * W; g = np.exp(-((np.arange(W, dtype=np.float32) - x) / (W * .22)) ** 2) * 24; g = (g[None, :, None] * np.array([1., .93, .82], np.float32)).astype(np.uint8); return cv2.add(o, cv2.multiply(np.broadcast_to(g, o.shape).copy(), cv2.bitwise_not(o), scale=1 / 255))
class Volet:
    """before / after: the same photo, raw then with its scenery, separated by a line of light that crosses the screen"""
    def __init__(s, h, decor, sens="avant", inverse=False): s.a, s.b = (_tr(h, decor, sens, 1.), _tr(h, "brut", sens, 1.)) if inverse else (_tr(h, "brut", sens, 1.), _tr(h, decor, sens, 1.))          # inverse: from the dream to the model
    def image(s, t, d, W, H, dessous=None):
        A, B = s.a.image(t, d, W, H), s.b.image(t, d, W, H); u = min(1., max(0., (t - .9) / max(.5, d * .45))); u = u * u * (3 - 2 * u); x = int(W * u); o = A.copy(); o[:, :x] = B[:, :x]
        if 0 < x < W: g = np.exp(-((np.arange(W) - x) / (W * .012)) ** 2)[None, :, None] * 255; o = cv2.add(o, (g * np.array([.75, .9, 1.])).astype(np.uint8))
        return dessous(o, None) if dessous else o

def depot():
    T = .632; D_ = ("depot", .75, .74)
    return Chapter("Le dépôt s'éveille", "TR1_b", 0, entree=7., plans=[
        vis("depot_lignes", 12, amb=(142803, 14, 6.), dessus=lignes([("QUELQUE PART EN FRANCE", .43, .046, "demi", 1.2), ("UN MATIN, AVANT L'AUBE", .52, .036, "demi", 2.4)], .7), grains=.2),
        dp(135349, "depot", 12, "avant", tr="fondu", dt=1.2, dessus=nuit),
        dp(135222, "depot", 8, "avant", force=.4, file=.2, voie=16.6, amb=(145012, 40), dessus=feux),
        cl(142803, 25.5, 18, T, *D_, "trepied", tr="fondu", dt=.8, dessus=feux, gain=3, bp=24, dec=3.8),
        dp(135826, "depot", 4, "avant", tr="zoom", dt=.35, dessus=nuit), dp(135253, "depot", 4, "droite", dessus=nuit), dp(135924, "depot", 8, "avant", dessus=nuit),
        cl(142803, 40.6, 8, T, *D_, "fluide", tr="glisse", gain=3)], fin=1.6)
def voyage():
    T = .469; C_ = ("campagne", .10, .62); A_ = ("alpes", .35, .66); TB = dict(z0=1.34, cy=.20)          # cropped: the edge of the table leaves the frame
    return Chapter("En voiture", "TR2_a", 0, [
        vis("campagne", 12, tr="soleil", amb=(141854, 12)),
        cl(141854, 9, 22, T, *C_, "fluide", bp=40),
        dp(140050, "campagne", 8, "avant", tr="zoom", dt=.3), dp(140042, "campagne", 8, "droite"),
        cl(145012, 10.5, 16, T, *A_, "fluide", tr="glisse", gain=-2),
        dp(135616, "alpes", 4, "avant", tr="zoom", dt=.3), dp(135643, "alpes", 4, "droite"),
        cl(145012, 38, 20, T, *A_, "fluide", gain=-2, bp=32),
        cl(145012, 66, 14, T, *A_, "fluide", gain=-2), dp(135640, "campagne", 8, "gauche"),
        cl(145012, 76, 12, T, *A_, "fluide", gain=-2),
        cl(145734, 28, 18, T, *C_, "fluide", tr="glisse-", bp=32, **TB), dp(140029, "alpes", 8, "avant", tr="zoom", dt=.3),
        cl(145734, 50, 14, T, *A_, "fluide", tr="monte", bp=28, **TB), cl(145734, 62.5, 12, T, *A_, "fluide", bp=28, dec=3., **TB)], fin=1.6)
def secret():
    T = .443; A_ = ("alpes", .35, .66)
    g = [(135222, "depot"), (135826, "depot"), (135616, "alpes"), (135640, "campagne"), (140042, "campagne"), (140029, "alpes")]
    return Chapter("Le secret", "TR3_b", 60, [
        P(Volet(135643, "alpes", "droite", inverse=True), 12, "fondu", dt=.8), P(Volet(140050, "campagne", inverse=True), 8),
        cl(145734, 84, 18, T, None, 0, .7, "fluide", tr="zoom", dt=.3, bp=32),
        cl(145734, 97, 18, T, None, 0, .7, "fluide"),
        *[dp(h, d, 4, ("avant", "droite", "gauche")[i % 3], tr="zoom" if i == 0 else "coupe", dt=.3) for i, (h, d) in enumerate(g)],
        cl(145012, 54, 12, T, *A_, "fluide", tr="glisse", gain=-2, bp=24), cl(145012, 84, 14, T, *A_, "fluide", gain=-2), cl(141854, 57.5, 18, T, "campagne", .10, .62, "fluide", tr="glisse-", bp=28), P(Volet(135826, "depot"), 12, "fondu", dt=.6),
        P(Split([(_tr(h, d, "avant", .6), (i % 2) / 2, (i // 2) / 2, .5, .5, i * T, "gdgd"[i]) for i, (h, d) in enumerate([(135349, "depot"), (135643, "alpes"), (140050, "campagne"), (135924, "depot")])]), 16),
        dp(135924, "depot", 12, "avant", tr="fondu", dt=1., dessus=nuit),
        vis("depot", 28, amb=(142803, 14), dessus=lignes([("PRÉNOM,", .30, .15, "gros", .8), ("TOI QUI AIMES LES TRAINS, CELUI-CI T'ATTEND.", .46, .038, "demi", 2.4), ("VIENS LE FAIRE ROULER QUAND TU VEUX !", .54, .038, "demi", 4.4)], .0), grains=.2),
        vis("depot", 20, "arriere", amb=(142803, 14), dessus=lignes([("LA VOIE EST LIBRE", .40, .12, "gros", .8), ("AMICALEMENT  ·  PRÉNOM", .53, .038, "demi", 2.6)], .0), grains=.2),
        P(Black((6, 6, 8)), 8, "fondu", dt=1.5)], fin=4.)
def film(): return [depot(), voyage(), secret()]
