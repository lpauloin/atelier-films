"""brick_objects.py: small brick objects (plane, castle, diving mask, giant brick, gift, T-shirt): dictionaries of pieces {(x, y, k): color}, k in plates of 0.4. No logo. Imported by city.py, not run on its own."""

import math

BL, CI, PA, WH, RO, JA, NU, VI = "#1467D8", "#5DB4F2", "#CFE8FA", "#F5F8FB", "#C8141E", "#F7B80F", "#0B2A6B", "#8FD8F5"


def _pre(h, c, y0, y1, C, bord=None):
    """front-view drawing: h(x, k) -> color or None, thickened from y0 to y1"""
    for x in range(-24, 25):
        for k in range(0, 64):
            q = h(x + 0.5, (k + 0.5) * 0.4)
            if q:
                for y in range(y0, y1):
                    C[(x, y, k)] = q
    return C


def avion():
    C = {}
    for x in range(-21, 22):
        f = (x + 21) / 42
        r = 3.5 * min(1, ((1 - f) * 6 + 0.12) ** 0.5 if f > 0.84 else 1, (f * 3.2 + 0.22))
        zc = 6.4 + max(0, 0.30 - f) * 6
        for y in range(-4, 4):
            for k in range(0, 40):
                z = (k + 0.5) * 0.4
                if (y + 0.5) ** 2 + (z - zc) ** 2 < r * r:
                    C[(x, y, k)] = (
                        NU if (0.1 < z - zc < 1.0 and x % 2 == 0 and -15 < x < 14) or (17 <= x <= 18 and 0.7 < z - zc < 2) else CI if z < zc - 1.6 else WH
                    )
    for y in range(-19, 20):  # swept wings
        a = abs(y)
        x0, x1 = round(3 - a * 0.52), round(8 - a * 0.30)
        if a >= 3:
            for x in range(x0 - 3, x1 - 2):
                C[(x, y, 13)] = C[(x, y, 14)] = BL if a > 16 else WH
        if a < 9 and a >= 3:
            x0 = round(-19 - a * 0.4)
            [C.__setitem__((x, y, k), WH) for x in range(x0, x0 + 4) for k in (20, 21)]
    for y in (-9, 8):  # jet engines
        for x in range(-1, 6):
            for d in range(-1, 2):
                for k in range(7, 13):
                    C[(x, y + d, k)] = NU if x == 5 else BL
    for x in range(-22, -13):  # tail fin
        for k in range(24, 46):
            if x < -13 - (k - 24) * 0.28 and x > -23 - (k - 24) * 0.10:
                C[(x, 0, k)] = C[(x, -1, k)] = BL if k > 29 else CI
    return C


def chateau():
    C = {}

    def tour(cx, cy, r, h, t, c):
        for x in range(cx - r - 1, cx + r + 2):
            for y in range(cy - r - 1, cy + r + 2):
                d = math.hypot(x - cx, y - cy)
                for k in range(0, h):
                    if d <= r + 0.3:
                        C[(x, y, k)] = JA if (y < cy and abs(x - cx) < 1 and h - 9 < k < h - 5) else c
                for k in range(h, h + t):
                    if d <= (r + 1.1) * (1 - (k - h) / t):
                        C[(x, y, k)] = BL

    for x in range(-7, 8):
        for y in range(-3, 4):
            for k in range(0, 15 + (2 if x % 2 else 0)):
                C[(x, y, k)] = NU if (abs(x) < 2 and y < -1 and k < 9) else PA
    tour(-8, -2, 2, 23, 12, WH)
    tour(8, -2, 2, 23, 12, WH)
    tour(-4, 2, 2, 30, 13, PA)
    tour(4, 2, 2, 30, 13, PA)
    tour(0, 3, 2, 39, 16, WH)
    return C


def masque():
    def h(x, z):
        z -= 8.2
        q = lambda a, b, r: max(abs(x) - a, 0) ** 4 + max(abs(z) - b, 0) ** 4 < r**4
        if x > 11 and x < 13.2 and -5 < z < 9.5:
            return JA if z < 7.6 else RO
        if 8 < x < 13.2 and -6.4 < z < -4.4:
            return JA
        if abs(x) < 1.7 and z < -1.6 and z > -5:
            return BL
        if abs(x) < 1.4 and z < -0.4:
            return None
        if q(5.6, 1.6, 4.4):
            return VI if q(5.6, 1.4, 3.0) and abs(x) > 1.2 else BL
        return None

    return _pre(h, 0, -2, 2, {})


def geante():
    C = {}
    for x in range(-10, 10):
        for y in range(-5, 5):
            for k in range(0, 26):
                C[(x, y, k)] = RO
            for k in range(26, 31):
                if math.hypot((x + 10) % 5 - 2, (y + 5) % 5 - 2) < 1.9:
                    C[(x, y, k)] = RO
    return C


def cadeau():
    C = {}
    for x in range(-7, 7):
        for y in range(-6, 6):
            for k in range(0, 34):
                b = k >= 26
                m = 0 if b else 1
                if -7 + m <= x < 7 - m and -6 + m <= y < 6 - m:
                    C[(x, y, k)] = JA if abs(x + 0.5) < 1.6 or abs(y + 0.5) < 1.6 else (CI if b else BL)
    for s in (-1, 1):
        for x in range(0, 6):
            for k in range(34, 46):
                d = math.hypot((x - 2.8) / 3, (k - 39.5) / 5.5)
                if 0.45 < d < 1.05:
                    [C.__setitem__((s * x - (s < 0), y, k), JA) for y in (-1, 0)]
    return C


def tshirt():
    def h(x, z):
        a = abs(x)
        coeur = lambda X, Z: (X * X + Z * Z - 1) ** 3 - X * X * Z**3 < 0
        if z > 17 or z < 0.1:
            return None
        if a < 2.6 and z > 15.6 - 0 and math.hypot(a, z - 17.4) < 2.7:
            return None
        if a < 6.6 and z < 17 - max(0, a - 3) * 0.28:
            return RO if coeur(x / 3.1, (z - 8.8) / 3.1) else CI
        if 6 < a < 11.4 and 16.4 - (a - 5) * 0.95 > z > 11.4 - (a - 6) * 0.95 + 0:
            return BL if a > 10 else CI
        return None

    return _pre(h, 0, -1, 2, {})


FORMES = dict(avion=avion, chateau=chateau, masque=masque, geante=geante, cadeau=cadeau, tshirt=tshirt)
