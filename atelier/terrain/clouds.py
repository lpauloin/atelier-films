"""Make a sea of clouds as a volume (density 0-1), once and for all; a Blender scene stores it as .vdb and lights it.

    atelier clouds OUTPUT.npz [SEED] [COVERAGE] [STEP]

  OUTPUT.npz   the file to write
  SEED         whole number: another seed, other clouds (5 by default)
  COVERAGE     0 to 1: how much of the sky the clouds fill (0.5 by default)
  STEP         size of a voxel, in scene units (1.5 by default; a larger step is much faster and coarser)

Writes OUTPUT.npz — "d": density (x, y, z) as float16, "o": the corner of the volume, "pas": the step — and
OUTPUT.png, a check image of the height of the cloud tops seen from above.

Recipe: frayed Perlin noise at the bottom, inverted Worley noise (billows) at the top, detail twisted by a swirl,
erosion near the edges only. Units are those of the scene that uses the volume
(blender/architecture/temple_realistic.py): the extent X, Y, Z and the CLEARING around the temple are written below.
"""

import argparse
import concurrent.futures as cf
import functools
import sys

import cv2
import numpy as np

# the extent of the volume, in scene units
X = (-440, 440)
Y = (-190, 560)
Z = (-28, 40)
# the clearing where the temple stands: the clouds stay low there, and rise away from it
CLEARING_X = (-12, 45)  # centre and half-width along x
CLEARING_Y = (-95, 215)  # from, to along y
CLEARING_RIM = 130  # distance over which the clouds rise to their full height
LOW_TOP = 5  # height of the cloud tops inside the clearing
WORKERS = 6


def grid(step=1.5):
    """Return the coordinates (xs, ys, zs) of the voxel centres for a voxel size `step`."""
    return [(a + step * (np.arange(int((b - a) / step)) + 0.5)).astype(np.float32) for a, b in (X, Y, Z)]


def hash3(i, j, k, s):
    """Return a repeatable pseudo-random number in 0-1 for each lattice point (i, j, k) and seed s."""
    n = (i * 374761393 + j * 668265263 + k * 2147483647 + s * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return (((n ^ (n >> 16)) & 0xFFFFFF) / 16777215.0).astype(np.float32)


h = hash3


def value_noise(x, y, z, s):
    """Return smooth value noise (0-1) at the points (x, y, z), for the seed s."""
    I = [np.floor(q).astype(np.int64) for q in (x, y, z)]
    f = [q - i for q, i in zip((x, y, z), I)]
    u, v, w = [t * t * t * (t * (t * 6 - 15) + 10) for t in f]
    r = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                r = r + hash3(I[0] + a, I[1] + b, I[2] + c, s) * (u if a else 1 - u) * (v if b else 1 - v) * (w if c else 1 - w)
    return r


val = value_noise


def fbm(x, y, z, s, o):
    """Return fractal noise (0-1): o octaves of value noise, each twice as fine and half as strong."""
    r = 0
    a = 0.5
    t = 0
    for k in range(o):
        r = r + a * value_noise(x * 2.03**k, y * 2.03**k, z * 2.03**k, s + k)
        t += a
        a *= 0.52
    return r / t


def worley(x, y, z, s, o):
    """Return inverted Worley noise (0-1) over o octaves: 1 at the heart of the bubbles."""
    r = 0
    a = 1.0
    t = 0
    for k in range(o):
        X_, Y_, Z_ = x * 2.1**k, y * 2.1**k, z * 2.1**k
        I = [np.floor(q).astype(np.int64) for q in (X_, Y_, Z_)]
        d = np.full(X_.shape, 9.0, np.float32)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for l in (-1, 0, 1):
                    A, B, C = I[0] + i, I[1] + j, I[2] + l
                    d = np.minimum(
                        d, (A + hash3(A, B, C, s + k) - X_) ** 2 + (B + hash3(A, B, C, s + k + 50) - Y_) ** 2 + (C + hash3(A, B, C, s + k + 90) - Z_) ** 2
                    )
        r = r + a * (1 - np.minimum(np.sqrt(d), 1))
        t += a
        a *= 0.5
    return r / t


wor = worley


def layer(iz, seed=5, coverage=0.5, step=1.5):
    """Return the density (0-1) of the horizontal layer number iz of the volume, as an array (y, x)."""
    xs, ys, zs = grid(step)
    z = zs[iz]
    y, x = np.meshgrid(ys, xs, indexing="ij")
    x = x - (z - Z[0]) * 0.35  # the clouds lean with the wind
    zz = np.full_like(x, z)
    # a slow swirl that twists everything
    w1 = fbm(x * 0.02, y * 0.02, zz * 0.03, seed + 300, 2) - 0.5
    w2 = fbm(x * 0.02 + 9, y * 0.02, zz * 0.03, seed + 310, 2) - 0.5
    px, py = x + w1 * 26, y + w2 * 26
    # the height of the cloud tops: low in the clearing, full height away from it
    dx = np.maximum(np.abs(x - CLEARING_X[0]) - CLEARING_X[1], 0)
    dy = np.maximum(np.maximum(CLEARING_Y[0] - y, y - CLEARING_Y[1]), 0)
    q = np.clip(np.hypot(dx, dy) / CLEARING_RIM, 0, 1)
    q = q * q * (3 - 2 * q)
    top = LOW_TOP + q * (Z[1] - 6)
    f = np.clip((z - Z[0]) / (top - Z[0]), 0, 1.2)  # 0 at the bottom of the volume, 1 at the cloud tops
    # the shape: Perlin at the bottom, billows at the top, large masses on top of both
    masses = fbm(px * 0.0085, py * 0.0085, zz * 0.012, seed + 400, 3)
    perlin = fbm(px * 0.024, py * 0.024, zz * 0.034, seed, 5)
    billows = worley(px * 0.036, py * 0.036, zz * 0.05, seed + 100, 3)
    k = 0.25 + 0.45 * f
    shape = perlin * (1 - k) + billows * k + (masses - 0.5) * (0.55 + 0.75 * q)
    threshold = np.interp(f, [0, 0.45, 0.7, 1, 1.2], [0.20, 0.36, 0.54, 0.95, 1.6]) + (0.5 - coverage) * 0.4
    D = shape - threshold
    # erosion by fine detail, near the surface of the clouds only
    c1 = fbm(px * 0.10, py * 0.10, zz * 0.10, seed + 500, 2) - 0.5
    c2 = fbm(px * 0.10 + 7, py * 0.10, zz * 0.10, seed + 510, 2) - 0.5
    m = (D > -0.02) & (D < 0.22)
    e = np.zeros_like(D)
    if m.any():
        e[m] = 1 - worley((px + c1 * 9)[m] * 0.16, (py + c2 * 9)[m] * 0.16, (zz + c1 * 6)[m] * 0.18, seed + 200, 2)
    D = D - e * 0.16 * (1 - np.clip(D / 0.22, 0, 1))
    D = np.clip(D * 7, 0, 1)
    # nothing at the edges of the volume
    edge = np.minimum(np.minimum(xs - X[0], X[1] - xs)[None] / 70, np.minimum(ys - Y[0], Y[1] - ys)[:, None] / 70)
    return (D * np.clip(edge + 0.0, 0, 1)).astype(np.float32)


couche = layer


def volume(seed=5, coverage=0.5, step=1.5, workers=WORKERS):
    """Return the whole volume of clouds: density 0-1 as an array (z, y, x). The same arguments always give the same clouds."""
    nz = len(grid(step)[2])
    one = functools.partial(layer, seed=seed, coverage=coverage, step=step)
    if workers <= 1:
        return np.stack([one(i) for i in range(nz)])
    with cf.ProcessPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(one, range(nz))))


def top_view(V, step=1.5):
    """Return the check image of a volume: the height of the cloud tops seen from above (white = high), north up."""
    zs = grid(step)[2]
    nz = len(zs)
    thick = V > 0.15
    top = np.where(thick.any(0), zs[nz - 1 - thick[::-1].argmax(0)], Z[0])
    return cv2.normalize(top, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)[::-1]


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier clouds", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", metavar="OUTPUT.npz", help="the file to write")
    p.add_argument("seed", metavar="SEED", nargs="?", type=int, default=5, help="another seed, other clouds (5)")
    p.add_argument("coverage", metavar="COVERAGE", nargs="?", type=float, default=0.5, help="0 to 1: how much of the sky the clouds fill (0.5)")
    p.add_argument("step", metavar="STEP", nargs="?", type=float, default=1.5, help="size of a voxel, in scene units (1.5)")
    a = p.parse_args(argv)
    if not a.output.endswith(".npz"):
        p.error(f"the output file must end with .npz: {a.output}")
    if a.step <= 0:
        p.error("STEP must be greater than 0")
    V = volume(a.seed, a.coverage, a.step)
    np.savez_compressed(a.output, d=V.transpose(2, 1, 0).astype(np.float16), o=np.array([X[0], Y[0], Z[0]]), pas=a.step)
    print(
        V.shape,
        "filled: %.0f %%" % ((V > 0).mean() * 100),
        "; share filled every third layer, from the bottom:",
        [round(float((V[i] > 0).mean()), 2) for i in range(0, len(V), 3)],
    )
    cv2.imwrite(a.output[:-4] + ".png", top_view(V, a.step))
    return 0


if __name__ == "__main__":
    sys.exit(main())
