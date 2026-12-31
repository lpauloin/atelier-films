"""story.py: "Le rail en miniature", a film about a model railway. Durations in music beats."""
from atelier.core.montage import *
from atelier.video.clips import Passage
WHITE = (214, 217, 219); CREAM = (200, 214, 219)          # just under the highlight threshold: the titles do not bleed; ORANGE = (60, 130, 240)
def lights(o, t, re): return bloom(o, .55, threshold=.80, radius=.045, colour=(.55, .82, 1.))
def night(o, t, re): return dust(lights(sweep(o, t, re), t, re), t, .22, colour=(120, 180, 255))
def title(txt, y=.56, size=.34, colour=WHITE, subtitle=None, delay=.3, x=.5):
    def f(o, t, re):
        o = write_text(o, txt, x, y, size, "big", colour, t=t - delay, out=re - .15, spacing=.01)
        return write_text(o, subtitle, x, y + size * .42 + .05, .034, "demi", colour, t=t - delay - .7, out=re - .15, spacing=.35, step=.02) if subtitle else o
    return f
def lines(L, shadow=.45):
    """several lines over the image, easy to read: [(text, y, size, font, delay[, x])]"""
    def f(o, t, re):
        for l in L:
            txt, y, sz, fnt, delay = l[:5]; x = l[5] if len(l) > 5 else .5; g = fnt == "big"; sz = sz if g else sz * 1.3; k = dict(t=t - delay, out=re - .2, spacing=.03 if g else .14, step=.03 if g else .02)
            for dx, dy, al in ((.0030, .0050, .55), (.0012, .0022, .9)): o = write_text(o, txt, x + dx * min(sz, .06) / .04, y + dy * min(sz, .06) / .04, sz, fnt, (8, 6, 4), alpha=al * (.6 if g else 1), **k)          # drop shadow
            o = write_text(o, txt, x, y, sz, fnt, WHITE, shadow=shadow, **k)
        return o
    return f
def chain(*fs):
    def f(o, t, re):
        for g in fs: o = g(o, t, re)
        return o
    return f
def dp(h, decor, b=8, direction="forward", name=None, tr="cut", strength=1., scroll_speed=0., amb=None, track=0., **k):
    p = P(Diorama(h, None if decor == "raw" else decor, direction, strength, scroll_speed=scroll_speed, track=track), b, tr, name=name, **k); p.amb = amb or AMB.get(decor); return p
AMB = {"depot": (142803, 14), "alps": (145012, 40), "countryside": (145734, 30)}          # train noise carried on under the photos
def _tr(h, decor, direction, strength): return Diorama(h, None if decor == "raw" else decor, direction, strength)
def visual(n, b=8, direction="forward", tr="crossfade", amb=None, **k):
    v = Photo(f"visuals/{n}.png", None, direction, 1.2, flat=True); v.g["strength"] = .2; p = P(v, b, tr, dt=.9, **k); p.amb = amb; return p
def cl(n, start, b, T, decor=None, night=0., hz=.72, mode="smooth", name=None, tr="cut", sound=True, gain=0., bp=None, offset=0., z0=1., cy=.5, **k):
    """video passage: b = beats shown; bp = beats prepared (to reuse a passage already cut out); offset = offset in seconds"""
    c = Clip(Passage(n, start, (bp or b) * T + .9, decor, night, hz, mode), sound, offset=offset, z0=z0, cy=cy); c.gain = gain; return P(c, b, tr, name=name, **k)
def sweep(o, t, re, v=.11):
    """a lamp of the depot passing by: a band of soft light that crosses the image"""
    H, W = o.shape[:2]; x = ((t * v) % 1.6 - .3) * W; g = np.exp(-((np.arange(W, dtype=np.float32) - x) / (W * .22)) ** 2) * 24; g = (g[None, :, None] * np.array([1., .93, .82], np.float32)).astype(np.uint8); return cv2.add(o, cv2.multiply(np.broadcast_to(g, o.shape).copy(), cv2.bitwise_not(o), scale=1 / 255))
class Shutter:
    """before / after: the same photo, raw then with its scenery, separated by a line of light that crosses the screen"""
    def __init__(s, h, decor, direction="forward", inverse=False): s.a, s.b = (_tr(h, decor, direction, 1.), _tr(h, "raw", direction, 1.)) if inverse else (_tr(h, "raw", direction, 1.), _tr(h, decor, direction, 1.))          # inverse: from the dream to the model
    def image(s, t, d, W, H, under=None):
        A, B = s.a.image(t, d, W, H), s.b.image(t, d, W, H); u = min(1., max(0., (t - .9) / max(.5, d * .45))); u = u * u * (3 - 2 * u); x = int(W * u); o = A.copy(); o[:, :x] = B[:, :x]
        if 0 < x < W: g = np.exp(-((np.arange(W) - x) / (W * .012)) ** 2)[None, :, None] * 255; o = cv2.add(o, (g * np.array([.75, .9, 1.])).astype(np.uint8))
        return under(o, None) if under else o

def depot():
    T = .632; D_ = ("depot", .75, .74)
    return Chapter("The depot wakes up", "TR1_b", 0, entry=7., shots=[
        visual("depot_lines", 12, amb=(142803, 14, 6.), over=lines([("QUELQUE PART EN FRANCE", .43, .046, "demi", 1.2), ("UN MATIN, AVANT L'AUBE", .52, .036, "demi", 2.4)], .7), specks=.2),
        dp(135349, "depot", 12, "forward", tr="crossfade", dt=1.2, over=night),
        dp(135222, "depot", 8, "forward", strength=.4, scroll_speed=.2, track=16.6, amb=(145012, 40), over=lights),
        cl(142803, 25.5, 18, T, *D_, "tripod", tr="crossfade", dt=.8, over=lights, gain=3, bp=24, offset=3.8),
        dp(135826, "depot", 4, "forward", tr="zoom", dt=.35, over=night), dp(135253, "depot", 4, "right", over=night), dp(135924, "depot", 8, "forward", over=night),
        cl(142803, 40.6, 8, T, *D_, "smooth", tr="slide", gain=3)], end=1.6)
def journey():
    T = .469; C_ = ("countryside", .10, .62); A_ = ("alps", .35, .66); TB = dict(z0=1.34, cy=.20)          # cropped: the edge of the table leaves the frame
    return Chapter("All aboard", "TR2_a", 0, [
        visual("countryside", 12, tr="sun", amb=(141854, 12)),
        cl(141854, 9, 22, T, *C_, "smooth", bp=40),
        dp(140050, "countryside", 8, "forward", tr="zoom", dt=.3), dp(140042, "countryside", 8, "right"),
        cl(145012, 10.5, 16, T, *A_, "smooth", tr="slide", gain=-2),
        dp(135616, "alps", 4, "forward", tr="zoom", dt=.3), dp(135643, "alps", 4, "right"),
        cl(145012, 38, 20, T, *A_, "smooth", gain=-2, bp=32),
        cl(145012, 66, 14, T, *A_, "smooth", gain=-2), dp(135640, "countryside", 8, "left"),
        cl(145012, 76, 12, T, *A_, "smooth", gain=-2),
        cl(145734, 28, 18, T, *C_, "smooth", tr="slide-", bp=32, **TB), dp(140029, "alps", 8, "forward", tr="zoom", dt=.3),
        cl(145734, 50, 14, T, *A_, "smooth", tr="rise", bp=28, **TB), cl(145734, 62.5, 12, T, *A_, "smooth", bp=28, offset=3., **TB)], end=1.6)
def secret():
    T = .443; A_ = ("alps", .35, .66)
    g = [(135222, "depot"), (135826, "depot"), (135616, "alps"), (135640, "countryside"), (140042, "countryside"), (140029, "alps")]
    return Chapter("The secret", "TR3_b", 60, [
        P(Shutter(135643, "alps", "right", inverse=True), 12, "crossfade", dt=.8), P(Shutter(140050, "countryside", inverse=True), 8),
        cl(145734, 84, 18, T, None, 0, .7, "smooth", tr="zoom", dt=.3, bp=32),
        cl(145734, 97, 18, T, None, 0, .7, "smooth"),
        *[dp(h, d, 4, ("forward", "right", "left")[i % 3], tr="zoom" if i == 0 else "cut", dt=.3) for i, (h, d) in enumerate(g)],
        cl(145012, 54, 12, T, *A_, "smooth", tr="slide", gain=-2, bp=24), cl(145012, 84, 14, T, *A_, "smooth", gain=-2), cl(141854, 57.5, 18, T, "countryside", .10, .62, "smooth", tr="slide-", bp=28), P(Shutter(135826, "depot"), 12, "crossfade", dt=.6),
        P(Split([(_tr(h, d, "forward", .6), (i % 2) / 2, (i // 2) / 2, .5, .5, i * T, "lrlr"[i]) for i, (h, d) in enumerate([(135349, "depot"), (135643, "alps"), (140050, "countryside"), (135924, "depot")])]), 16),
        dp(135924, "depot", 12, "forward", tr="crossfade", dt=1., over=night),
        visual("depot", 28, amb=(142803, 14), over=lines([("PRÉNOM,", .30, .15, "big", .8), ("TOI QUI AIMES LES TRAINS, CELUI-CI T'ATTEND.", .46, .038, "demi", 2.4), ("VIENS LE FAIRE ROULER QUAND TU VEUX !", .54, .038, "demi", 4.4)], .0), specks=.2),
        visual("depot", 20, "back", amb=(142803, 14), over=lines([("LA VOIE EST LIBRE", .40, .12, "big", .8), ("AMICALEMENT  ·  PRÉNOM", .53, .038, "demi", 2.6)], .0), specks=.2),
        P(Black((6, 6, 8)), 8, "crossfade", dt=1.5)], end=4.)
def film(): return [depot(), journey(), secret()]
