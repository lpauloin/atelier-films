"""portraits.py: crops the fifteen lantern portraits into work/portraits/ (squares, same face size). Centres picked by hand on DSCF6610; checked against clothes and hairstyle."""

import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
import cv2, numpy as np
from atelier import project
from atelier.core.photos import FILES, IDX

P = [
    (365, 295),
    (560, 350),
    (712, 330),
    (878, 290),
    (1500, 285),
    (1632, 335),
    (418, 625),
    (675, 530),
    (847, 515),
    (1010, 515),
    (1183, 535),
    (1328, 520),
    (1492, 515),
    (1745, 505),
    (1872, 555),
]
SOURCE = {15: ("DSCF6607", 5286, 2545)}  # rank -> another photo of the series when the face is better there: {12: ("DSCF6607", x, y)} in pixels of the original
FRAMING = {
    14: (440, -18, -22),
    15: (410, 34, -8),
    6: (370, 12, -8),
    3: (385, 18, 0),
    2: (390, 10, 0),
    4: (375, 0, -4),
}  # side of the crop and offset, in pixels: keeps the neighbours out
T = 1280  # side of the portraits, in pixels: enlarged for 4K, slightly firmed up, fine grain


def read(n):
    a = cv2.imread(FILES[n] if os.path.isabs(FILES[n]) else HERE + "/originals/" + FILES[n])
    return a


def boxes(n, a):
    return [(b[0] * a.shape[1], b[1] * a.shape[0], b[2] * a.shape[1], b[3] * a.shape[0]) for b in IDX[n]["faces"]]


if __name__ == "__main__":
    os.makedirs(HERE + "/work/portraits", exist_ok=True)
    C = {}
    L = []
    for i, (x, y) in enumerate(P):
        n, cx, cy = SOURCE.get(i + 1, ("DSCF6610", 400 + x * 2.539, 1000 + y * 2.539))
        C.setdefault(n, read(n))
        a = C[n]
        B = [b for b in boxes(n, a) if abs(b[0] + b[2] / 2 - cx) < 130 and abs(b[1] + b[3] / 2 - cy) < 160]
        w = 195
        if B:
            b = min(B, key=lambda b: abs(b[0] + b[2] / 2 - cx) + abs(b[1] + b[3] / 2 - cy))
            cx, cy, w = b[0] + b[2] / 2, b[1] + b[3] / 2, b[2]
        c = int(max(355, min(450, w * 1.92)))
        c, dx, dy = FRAMING.get(i + 1, (c, 0, 0))
        cx += dx
        cy += dy
        x0, y0 = int(cx - c / 2), int(cy - c * 0.515)
        q = cv2.fastNlMeansDenoisingColored(a[y0 : y0 + c, x0 : x0 + c], None, 3, 6, 5, 15)
        q = cv2.resize(q, (T, T), interpolation=cv2.INTER_LANCZOS4)
        f = q.astype(np.float32)
        f = f + 0.55 * (f - cv2.GaussianBlur(f, (0, 0), T / 560))
        f += cv2.GaussianBlur(np.random.default_rng(i).normal(0, 1, (T, T)).astype(np.float32), (0, 0), 0.8)[..., None] * 3.2
        g = f.mean(2, keepdims=True)
        f = g + (f - g) * 0.90
        f = f * (118 / max(60, f[T // 4 : T * 3 // 4, T // 4 : T * 3 // 4].mean())) ** 0.6
        q = np.clip(f * np.array((1.10, 1.05, 0.90)), 0, 255).astype(np.uint8)
        cv2.imwrite(f"{HERE}/work/portraits/{i + 1:02d}.jpg", q, [1, 95])
        print(i + 1, n, bool(B), c)
        L.append(cv2.resize(q, (400, 400)))
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1], np.vstack([np.hstack(L[i : i + 5]) for i in (0, 5, 10)]))
