"""fil_briques.py: style "the thread draws, the bricks build, the real photo arrives" (remarriage film). It brings together brique_b (bricks), fil_a (red thread) and temps_c (photos).
3D scenes: blender/bricks/ at the root of the repository. The full montage of that film (histoire_briques.py and scenes_briques.py) is a private example and is not published.
  Morceau(nom, i0, i1, debut, fin)     a 3D sequence stretched exactly over the duration of the shot, joined by a crossfade to a Plein or Tirage view
  DeuxDates(duel, g, d)                the two-player game of brique_b.Duel with a glowing title on each side
  Parole(f, a, z, segs)                a speech heard in one go, in ONE SINGLE shot: the pictures change underneath, the sound never slips
  Calee(nom, debut, ta)                a 3D scene that contains the video of the speech, locked on the second of the source
  son(p, …)                            marks a shot with a sound line; paroles(L) reads these lines back for atelier/son/voix.py"""

import os, cv2, numpy as np
from atelier.core import engine
from atelier.themes import bricks as B
from atelier.themes import thread as A
from atelier.themes.light_writing import D, AVANT, doux, nb, _mot, _add, _ombre, BLANC
from atelier.views import sequence

# names from before the translation, for montages that star-import this module
moteur = engine


class Morceau(sequence.FrameSequence):
    """frames i0 to i1 of visuels/<nom>/ stretched over the duration of the shot (never a frozen frame, whatever the tempo); v = imposed speed. In 4K, reads visuels/<nom>_4k and stops if it is missing"""

    large, enlarge = "required", cv2.INTER_CUBIC

    def __init__(s, nom, i0=0, i1=None, debut=None, fin=None, k=10, v=None):
        s.nom, s.i0, s.i1, s.debut, s.fin, s.k, s.v = nom, i0, i1, debut, fin, k, v
        s.n = nom
        s.forme = "suite " + nom

    def image(s, t, d, W, H, dessous=None):
        dos = s.folder(W)
        n = nb(dos) if os.path.isdir(dos) else 0
        assert n, f"séquence absente : {dos}"
        a_, b_ = s.i0, min(n, s.i1 or n) - 1
        v = s.v or (b_ - a_ + 1) / ((d - 2 * AVANT) * engine.FPS)
        x = min(b_, max(a_, a_ + (t - AVANT) * engine.FPS * v))  # its own clock: the frames are stretched over the shot
        a = sequence.fit(cv2.imread(f"{dos}/{sequence.index(x, n):04d}.jpg"), W, H, s.reduce, s.enlarge)
        if s.debut and x < a_ + s.k:
            a = cv2.addWeighted(a, (x - a_) / s.k, s.debut.nu(1.0, W, H), 1 - (x - a_) / s.k, 0)
        if s.fin and x > b_ - s.k:
            k = (x - b_ + s.k) / s.k
            a = cv2.addWeighted(a, 1 - k, s.fin.nu(0.0, W, H), k, 0)
        return a


class DeuxDates:
    """the two-player game (brique_b.Duel, without its plates) with a glowing title on each side"""

    def __init__(s, duel, g, d, t0=0.6, tenue=4.2):
        s.v, s.x, s.t0, s.te = duel, (g, d), t0, tenue
        s.forme = "duel"

    def image(s, t, d, W, H, dessous=None):
        o = s.v.image(t, d, W, H)
        u = t - AVANT - s.t0
        for c, m in enumerate(s.x):
            q = _mot(m, round(0.062 * H))
            a = doux((u - 0.5 * c) / 0.5) * doux((s.te - u) / 0.5)
            x = int((0.25 + 0.5 * c) * W - q.shape[1] / 2)
            y = int(0.845 * H)
            if a > 0:
                o = np.ascontiguousarray(_ombre(o, x, y, x + q.shape[1], y + 0.055 * H, 0.85 * a))
                _add(o, x, y, q.astype(np.float32) / 255 * a, BLANC)
        return o


class Calee:
    def __init__(s, nom, debut, ta):
        s.nom, s.debut, s.ta, s.forme = nom, debut, ta, "suite " + nom

    def image(s, t, d, W, H, dessous=None):
        nom = B.grand(s.nom, W)
        assert W <= 1920 or nom.endswith("_4k"), f"séquence absente en grand : {s.nom}"
        n = B.nb(nom)
        i = min(n - 1, max(0, int((s.ta + t - AVANT - s.debut) * 30 + 0.5)))
        a = cv2.imread(f"{D}/visuels/{nom}/{i:04d}.jpg")
        return a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)


class Parole:
    """f = file from originaux/, from a to z (seconds of the source). segs = [(instant since a, view)]; view: None = the picture of the speech; a number = another second of the same file (cutaway shot); (scene, start) = 3D scene that contains the video; otherwise a photo (Plein view, Tirage…).
    fil = True: the red thread vibrates with the voice. Change picture every 2 to 5 s, come back to the face at least half of the time"""

    def __init__(s, f, a, z, segs, reste=0.6, fil=True):
        s.f, s.a, s.z, s.forme, s.segs = f, a, z, "parole", []
        for i, (t0, v) in enumerate(segs):
            d = round((segs[i + 1][0] if i + 1 < len(segs) else z - a + reste) - t0 + 0.1, 2)
            w = (
                A.Film(f, round(a + t0, 2), d)
                if v is None
                else A.Film(f, v, d)
                if isinstance(v, (int, float))
                else Calee(v[0], v[1], a + t0)
                if isinstance(v, tuple)
                else v
            )
            s.segs.append((t0, d, A.Voix(w, f, round(a + t0, 2), (a, round(z - a, 2))) if fil and not isinstance(v, tuple) else w))

    def image(s, t, d, W, H, dessous=None):
        u = t - AVANT
        i = max(k for k, q in enumerate(s.segs) if k == 0 or u >= q[0] - 1e-3)
        t0, du, v = s.segs[i]
        return v.image(t - t0, du + 0.5, W, H)


def son(p, quoi, f, a, duree, retard=0.0):
    p.sons = getattr(p, "sons", []) + [(quoi, f, a, duree, retard)]
    return p


def paroles(L):
    """list for atelier/son/voix.py: [{quoi, t (second of the film), src, a, d}] from the shots marked by son()"""
    return [dict(quoi=q, t=round(p.t0 + r, 3), src=f, a=a, d=d) for p in L for q, f, a, d, r in getattr(p, "sons", [])]
