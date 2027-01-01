"""rejoin.py: puts the re-rendered zones (bus set on the road) back into the E_* and V_* frames, with a feathered edge; keeps the old ones in work/t/before_placing"""

import json, os, shutil
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor


def one(a):
    pre, sc, i, z = a
    f = f"work/3d/B{pre}_{sc}/i{i:04d}.jpg"
    o = f"work/3d/{pre}_{sc}/i{i:04d}.jpg"
    k = f"work/t/before_placing/{pre}_{sc}/i{i:04d}.jpg"
    if not os.path.exists(f):
        return f
    if not os.path.exists(k):
        os.makedirs(os.path.dirname(k), exist_ok=True)
        shutil.copy(o, k)
    a = cv2.imread(k).astype(np.float32)
    b = cv2.imread(f).astype(np.float32)
    x0, x1 = z[0] * 1920, z[1] * 1920
    y0, y1 = (1 - z[3]) * 1080, (1 - z[2]) * 1080
    X, Y = np.arange(1920), np.arange(1080)
    r = lambda v, p, q, m: np.minimum(
        1 if p <= 0 else np.clip((v - p - 4) / 14, 0, 1), 1 if q >= m else np.clip((q - 4 - v) / 14, 0, 1)
    )  # no feathering at the edge of the screen
    m = (np.ones((1080, 1)) * r(X, x0, x1, 1920)) * (np.ones((1, 1920)) * r(Y, y0, y1, 1080)[:, None])
    cv2.imwrite(o, np.clip(a * (1 - m[..., None]) + b * m[..., None], 0, 255).astype(np.uint8), [1, 96])


A = [
    (p, s, i, json.load(open(f"work/scenes/B{p}_{s}.json"))["zones"][str(i)])
    for p, s in (("E", "town2b"), ("E", "bus1"), ("E", "bus2"), ("E", "pokharab"), ("V", "town2b"), ("V", "bus2"))
    for i in json.load(open(f"work/scenes/B{p}_{s}.json"))["images"]
]
with ThreadPoolExecutor(5) as ex:
    M = [x for x in ex.map(one, A) if x]
print(len(A), "zones, missing:", M)
