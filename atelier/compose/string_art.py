"""String art: sheets of straight threads stretched between two curves, whose envelopes draw curved surfaces, and the cord that outlines them.

The pieces are built in space (x to the right, y towards the back, z up) and handed to a 3D scene as a scenario: a list of
threads [x0, y0, z0, x1, y1, z1, colour index, instant] and the path of the cord.
"""

import numpy as np

from atelier.compose import spline


class StringArt:
    """Accumulates the sheets of threads and the edges of the outlining cord of one piece; `scene(...)` returns the scenario of the 3D scene.

    nappe(A, B, n…)    n threads stretched between the curves A and B (points x, y, z); ton = cycle of thread colours (indices
                       of the scene's palette); quand = (start, end) of their laying, as fractions of the building time
    cordes(C, n, saut) chords of the closed curve C: thread i goes to notch i + saut
    rouge(*L)          polylines followed by the outlining cord
    density            multiplies every number of threads: more threads, thinner ones
    """

    density = 1.0

    def __init__(s):
        s.f, s.t, s.r, s.o = [], [], [], 0
        s.groupes = {}

    def nappe(s, A, B, n, dec=0, ton=(0, 1, 2), quand=(0.0, 1.0), croise=False, ferme=False, groupe=None):
        """n threads between the curves A and B, shifted by dec notches (the straight lines then envelop a skew surface)"""
        n, dec = int(n * s.density), int(round(dec * s.density))
        A, B = spline.resample(A, n + (1 if ferme else 0))[:n], spline.resample(B, n + (1 if ferme else 0))[:n]
        for d in (dec, -dec) if croise else (dec,):
            for i in range(n):
                j = (i + d) % n if ferme else i + d
                if 0 <= j < n:
                    s.f.append([*A[i], *B[j], ton[i % len(ton)]])
                    s.t.append(quand[0] + (quand[1] - quand[0]) * i / n)
                    s.groupes.setdefault(groupe, []).append(len(s.f) - 1)
        return s

    def cordes(s, C, n, saut, ton=(1, 2), quand=(0.0, 1.0), groupe=None):
        return s.nappe(C, C, n, saut, ton, quand, False, True, groupe)

    def rouge(s, *L):
        s.r += [np.asarray(l, float) for l in L]
        return s

    def scene(s, t0, t1, rouge_t, separe=False, **k):
        P = np.concatenate(s.r)
        return dict(
            fils=[[round(float(v), 4) for v in f] + [round(t0 + (t1 - t0) * q, 3)] for f, q in zip(s.f, s.t)],
            rouge=P.round(4).tolist(),
            rouges=[l.round(4).tolist() for l in s.r] if separe else None,
            rouge_t=list(rouge_t),
            **k,
        )


def circle(c, r, n=60, axe="y", a0=0.0, tour=1.0):
    """n points of a circle of centre c and radius r, around the axis `axe` ("y": facing us, otherwise flat); a0 = first angle, tour = part of the turn."""
    a = a0 + np.linspace(0, 2 * np.pi * tour, n)
    u, v = r * np.cos(a), r * np.sin(a)
    z = 0 * a
    c = np.asarray(c, float)
    return c + np.stack([u, z, v] if axe == "y" else [u, v, z], 1)


def corners(o, L=1.6, H=0.9, n=26, y=0.0, ton=(0, 1, 2), quand=(0.0, 1.0)):
    """Adds to the piece o the four corners of a frame 2L x 2H as parabolas of threads (envelopes of straight lines); -> o."""
    for sx in (-1, 1):
        for sz in (-1, 1):
            o.nappe([(sx * L, y, sz * H), (sx * L, y, -sz * H * 0.55)], [(sx * L * 0.25, y, sz * H), (sx * L, y, sz * H)], n, 0, ton, quand)
    return o
