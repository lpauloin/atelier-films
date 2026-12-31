"""brick_objects_more.py: the objects of the workshop (plane, castle, mask, giant brick, gift, T-shirt) and those of the final film:
pond, sailboat, duck, clapperboard, popcorn, suitcase. No logo.

Not a scene on its own: speech_objects.py imports FORMS from it.
"""

import math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_objects import FORMS as F0, BL, CI, PA, WH, RO, JA, NAVY

WATER = "#3FA9F5"


def pond():
    C = {}
    for x in range(-15, 15):
        for y in range(-7, 7):
            border = x in (-15, 14) or y in (-7, 6)
            for k in range(0, 13 if border else 9):
                C[(x, y, k)] = (WH if (x + y) % 4 < 2 or k > 10 else CI) if border else WATER
    return C


def sailboat():
    C = {}
    for k in range(0, 8):
        L, w = 7 + k // 2, 2 + k // 3
        for x in range(-L, L):
            for y in range(-w, w):
                if abs(x + 0.5) / L + 0.25 * abs(y + 0.5) / w < 1.08:
                    C[(x, y, k)] = RO if k < 5 else WH
    for k in range(8, 52):
        C[(0, 0, k)] = C[(0, -1, k)] = C[(-1, 0, k)] = C[(-1, -1, k)] = "#8A6239"
    for k in range(12, 50):
        z = (50 - k) / 38
        for x in range(1, 1 + int(8 * z)):
            C[(x, 0, k)] = C[(x, -1, k)] = WH if (k // 5) % 2 else BL
        for x in range(1, 1 + int(5 * z)):
            C[(-1 - x, 0, k)] = C[(-1 - x, -1, k)] = JA
    return C


def duck():
    C = {}
    for x in range(-6, 7):
        for y in range(-4, 4):
            for k in range(0, 34):
                X, Y, Z = x + 0.5, y + 0.5, (k + 0.5) * 0.4
                if (X / 5.4) ** 2 + (Y / 3.6) ** 2 + ((Z - 3) / 3.1) ** 2 < 1 or (X + 2.6) ** 2 + Y**2 + (Z - 7.6) ** 2 < 8.2:
                    C[(x, y, k)] = JA
                if -7 < X < -4.6 and abs(Y) < 1.2 and 6.4 < Z < 7.6:
                    C[(x, y, k)] = "#F58A1F"
                if -4.8 < X < -3.4 and 1 < abs(Y) < 2.2 and 8 < Z < 9.2 and (x, y, k) in C:
                    C[(x, y, k)] = NAVY
    return C


def clap():
    C = {}
    for x in range(-11, 11):
        for k in range(0, 34):
            C[(x, 0, k)] = NAVY if 1 < k < 32 and -11 < x < 10 else WH
        for k in (12, 22):
            C[(x, 0, k)] = WH
        for k in range(36, 44):
            C[(x, 0, k + max(0, (x + 11) // 3))] = WH if ((x + k // 2) // 3) % 2 else NAVY
        if x < -8:
            for k in range(34, 37):
                C[(x, 0, k)] = JA
    return C


def popcorn():
    C = {}
    for k in range(0, 30):
        r = 4 + k // 10
        for x in range(-r, r):
            for y in range(-r, r):
                if max(abs(x + 0.5), abs(y + 0.5)) > r - 1.2 or k > 27:
                    C[(x, y, k)] = RO if (x if abs(y + 0.5) > r - 1.2 else y) % 4 < 2 else WH
    for n in range(26):
        a, r = n * 2.4, 5.6 * (n / 26) ** 0.5
        cx, cy, cz = r * math.cos(a), r * math.sin(a), 12.4 + 3.4 * (1 - (r / 6) ** 2)
        for x in range(int(cx) - 2, int(cx) + 3):
            for y in range(int(cy) - 2, int(cy) + 3):
                for k in range(28, 46):
                    if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 + ((k + 0.5) * 0.4 - cz) ** 2 < 2.0:
                        C[(x, y, k)] = "#FFF0B8" if n % 3 else JA
    return C


def suitcase():
    C = {}
    for x in range(-9, 9):
        for y in range(-3, 3):
            for k in range(2, 32):
                if abs(x + 0.5) + abs((k - 17) * 0.4) < 13:
                    C[(x, y, k)] = JA if x in (-6, -5, 4, 5) else (BL if k % 10 else CI)
    for x in range(-3, 3):
        for k in range(32, 38):
            if k > 35 or x in (-3, 2):
                C[(x, 0, k)] = C[(x, -1, k)] = NAVY
    for x, k, c in ((-1, 20, RO), (0, 20, RO), (-2, 22, RO), (1, 22, RO), (-1, 22, RO), (0, 22, RO), (-1, 18, RO), (0, 18, RO)):
        C[(x, -3, k)] = c
    return C


FORMS = dict(F0, pond=pond, sailboat=sailboat, duck=duck, clap=clap, popcorn=popcorn, suitcase=suitcase)
