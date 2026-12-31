"""Text as strokes: the skeleton of the letters, ordered as a hand would draw them (to stitch a word, to write it with light).

thin(mask)                 Zhang-Suen thinning of a mask: lines one pixel wide
hand_order(skeleton)       the points of a skeleton in writing order
font_strokes(text, font…)  a text -> smooth strokes [[x, y, radius]…], crossings continued straight ahead
"""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_AROUND = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))  # the eight neighbours, clockwise from the top


def thin(m, staircase=False):
    """Zhang-Suen thinning of the mask `m` (non-zero = ink) -> uint8 0/1, same size.

    staircase = True also removes the corner pixel of every staircase step (a pixel whose neighbours already touch each
    other is one too many), which leaves chains where each pixel has exactly two neighbours away from crossings.
    """
    a = np.pad((m > 0).astype(np.uint8), 1)
    while True:
        n = 0
        for k in (0, 1):
            P = [np.roll(a, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            B = sum(p.astype(np.int16) for p in P)
            A = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)).astype(np.int16) for i in range(8))
            c = (P[0] * P[2] * P[4] == 0) & (P[2] * P[4] * P[6] == 0) if k == 0 else (P[0] * P[2] * P[6] == 0) & (P[0] * P[4] * P[6] == 0)
            d = (a == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            n += int(d.sum())
            a[d] = 0
        if not n:
            break
    if staircase:
        for y, x in np.argwhere(a):
            v = [i for i, (j, k) in enumerate(_AROUND) if a[y + j, x + k]]
            if len(v) < 2:
                continue
            g, rest = [v[0]], set(v[1:])
            while True:
                q = [i for i in rest if any(max(abs(_AROUND[i][0] - _AROUND[j][0]), abs(_AROUND[i][1] - _AROUND[j][1])) <= 1 for j in g)]
                if not q:
                    break
                g += q
                rest -= set(q)
            if not rest:
                a[y, x] = 0
    return a[1:-1, 1:-1]


def hand_order(sk):
    """The points (row, column) of the skeleton `sk` ordered as a hand would draw them.

    It starts on the left, goes straight on at crossings, then picks up the nearest stroke that remains.
    """
    S = set(map(tuple, np.argwhere(sk > 0)))
    vo = lambda p: [q for q in ((p[0] + i, p[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j) if q in S]  # noqa: E731
    R = []
    p = None
    while S:
        tips = [q for q in S if len(vo(q)) <= 1] or list(S)
        p = (
            min(tips, key=lambda q: q[1] + 0.35 * q[0])
            if p is None
            else min(tips if len(tips) < 400 else list(S), key=lambda q: (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2)
        )
        di = np.zeros(2)
        while p is not None:
            S.discard(p)
            R.append(p)
            v = vo(p)
            if not v:
                break
            q = max(v, key=lambda q: (q[0] - p[0]) * di[0] + (q[1] - p[1]) * di[1] - 0.1 * math.hypot(q[0] - p[0], q[1] - p[1]))
            di = di * 0.82 + np.array((q[0] - p[0], q[1] - p[1])) * 0.18
            p = q
    return R


def font_strokes(text, font, index=0, h=360, width=5.2, short=9):
    """The text as strokes [[x, y, radius]…] (centred frame, x to the right, y up), sorted from left to right.

    police, index = font file and face; h = size at which the letters are drawn and thinned; width = width of the whole
    text in the unit of the result; court = branches shorter than this many pixels are dropped. Branches that meet in line
    are joined, so that a stroke goes straight on at a crossing; dots and small accents become a short bead.
    """
    f = ImageFont.truetype(font, h, index=index)
    b = f.getbbox(text)
    W, H = int(b[2] - b[0] + 80), int(b[3] - b[1] + 80)
    im = Image.new("L", (W, H))
    ImageDraw.Draw(im).text((40 - b[0], 40 - b[1]), text, font=f, fill=255)
    a = np.asarray(im)
    dt = cv2.distanceTransform((a > 127).astype(np.uint8), cv2.DIST_L2, 5)
    S = {(int(y), int(x)) for y, x in zip(*np.nonzero(thin(a > 127, staircase=True)))}
    V = {p: [(p[0] + i, p[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i or j) and (p[0] + i, p[1] + j) in S] for p in S}
    nodes = {p for p in S if len(V[p]) != 2}
    seen = set()
    E = []

    def follow(p, q):
        c = [p, q]
        seen.add((p, q))
        seen.add((q, p))
        while q not in nodes:
            r = [x for x in V[q] if x != c[-2] and (q, x) not in seen]
            if not r:
                break
            seen.add((q, r[0]))
            seen.add((r[0], q))
            q = r[0]
            c.append(q)
        return c

    for p in nodes:
        for q in V[p]:
            if (p, q) not in seen:
                E.append(follow(p, q))
    for p in S:
        if p not in nodes and not any((p, q) in seen for q in V[p]):
            E.append(follow(p, V[p][0]))
    E = [e for e in E if len(e) > 2]
    direction = lambda e, which_end: np.subtract(e[0], e[min(12, len(e) - 1)]) if which_end == 0 else np.subtract(e[-1], e[-min(13, len(e))])  # noqa: E731
    while True:  # rejoin the best-aligned branches
        best = (-0.35, None)
        for i in range(len(E)):
            for j in range(i + 1, len(E)):
                for a1 in (0, 1):
                    for b1 in (0, 1):
                        if math.dist(E[i][-a1], E[j][-b1]) <= 5:
                            u, v = direction(E[i], a1), direction(E[j], b1)
                            c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
                            best = min(best, (c, (i, j, a1, b1)))
        if not best[1]:
            break
        i, j, a1, b1 = best[1]
        x = E[i] if a1 else E[i][::-1]
        y = E[j][::-1] if b1 else E[j]
        E = [e for k, e in enumerate(E) if k not in (i, j)] + [x + y]
    R = []
    k = width / (W - 80)
    q = 6.0
    for e in E:
        if len(e) < short:
            continue
        e = e if e[0][1] <= e[-1][1] else e[::-1]
        P = np.array(e, float)
        r = np.array([dt[p] for p in e])
        m = int(min(len(P) - 1, 3 * q))
        g = np.exp(-0.5 * (np.arange(-m, m + 1) / q) ** 2)
        g /= g.sum()
        li = lambda v: np.convolve(np.r_[2 * v[0] - v[1 : m + 1][::-1], v, 2 * v[-1] - v[-m - 1 : -1][::-1]], g, "valid")  # noqa: E731, B023
        r = np.convolve(np.r_[np.full(m, r[0]), r, np.full(m, r[-1])], g, "valid")
        R.append(np.stack([(li(P[:, 1]) - W / 2) * k, (H / 2 - li(P[:, 0])) * k, r * k], 1))
    nb, lab = cv2.connectedComponents((a > 127).astype(np.uint8))
    taken = {int(lab[min(H - 1, max(0, int(H / 2 - q[1] / k))), min(W - 1, max(0, int(q[0] / k + W / 2)))]) for p in R for q in p[::6]}
    for i in set(range(1, nb)) - taken:  # dots and small accents: a bead of thread
        m = lab == i
        if m.sum() > 25:
            y, x = np.argwhere(m).mean(0)
            r = float(dt[m].max()) * k
            X, Y = (x - W / 2) * k, (H / 2 - y) * k
            R.append(np.array([[X - r * 1.1, Y - r * 0.3, r], [X, Y, r * 1.1], [X + r * 1.1, Y + r * 0.3, r]]))
    return sorted(R, key=lambda p: p[:, 0].min())
