"""Lacquer worn through its layers: under the top coat, cinnabar red, then gold leaf, then what lies underneath; and the path of the stone that sands it."""

import functools
import math

import numpy as np

from atelier.textures import noise


def blend(A, B, m):
    """A where the mask m (0..1) is 0, B where it is 1."""
    m = m[..., None] if m.ndim == 2 else m
    return A * (1 - m) + B * m


@functools.lru_cache(4)
def strata(W, H, g=21):
    """Unevenness of the coats (H, W), 0..1: where the lacquer wears first."""
    return (
        noise.cells01(W, H, max(6, W // 9), g) * 0.45 + noise.cells01(W, H, max(4, W // 40), g + 1) * 0.35 + noise.cells01(W, H, max(2, W // 260), g + 2) * 0.20
    ).astype(np.float32)


@functools.lru_cache(2)
def gold_leaf(W, H, colour=(92, 178, 226)):
    """A surface of gold leaf (float32 BGR): uneven shine, fine dark cracks between the leaves."""
    b = 0.62 + 0.5 * noise.cells01(W, H, max(3, W // 60), 31) + 0.30 * (noise.cells01(W, H, 3, 33) - 0.5)
    o = np.array(colour, np.float32)[None, None] * b[..., None]
    c = np.abs(noise.cells01(W, H, max(4, W // 28), 35) - 0.5) < 0.012
    o[c] *= 0.55
    return np.clip(o, 0, 255)


def wear_through(top, under, depth, W, H, red=0.30, gilt=0.22, cinnabar=(34, 40, 168), gold=(92, 178, 226)):
    """`top` (the lacquer on top) worn away by `depth` (H, W): cinnabar first, then gold leaf, then `under`; -> (image float32, depth left).

    red, gilt = thickness of the cinnabar and of the gold coats, in the unit of `depth`.
    """
    v = depth - (0.35 + 1.05 * strata(W, H))
    f = lambda a, l=0.03: np.clip((v - a) / l, 0, 1)  # noqa: E731
    cin = np.array(cinnabar, np.float32) * (0.62 + 0.6 * noise.cells01(W, H, 4, 41))[..., None]
    o = blend(top.astype(np.float32), cin, f(0.0))
    o = blend(o, gold_leaf(W, H, gold), f(red))
    return blend(o, under.astype(np.float32), f(red + gilt, 0.05)), v


@functools.lru_cache(4)
def sanding(N, turns, phase=0):
    """A stone sanding a panel from top to bottom in `turns` sweeps: -> (depth sanded at each of N instants, (N, 90, 160); path of the stone, (N, 2) fractions of the frame). `phase` shifts the path."""
    D_ = np.zeros((N, 90, 160), np.float32)
    acc = np.zeros((90, 160), np.float32)
    X = np.arange(160)[None] / 160
    Y = np.arange(90)[:, None] / 160
    P = []
    M = N * 4
    for i in range(M):
        s = i / M
        x = 0.5 + 0.44 * math.sin(2 * math.pi * turns * s + phase) + 0.05 * math.cos(2 * math.pi * turns * 5 * s)
        y = (0.10 + 0.80 * s) * 0.5625 + 0.05 * math.sin(2 * math.pi * turns * 5 * s)
        P.append((x, y / 0.5625))
        acc = acc + np.exp(-(((X - x) / 0.105) ** 4 + ((Y - y) / 0.085) ** 4)) * 18.0 / M * turns
        if i % 4 == 3:
            D_[i // 4] = acc
    q = (np.linspace(0, 1, N) - 0.78) / 0.22
    D_ += np.clip(q, 0, 1)[:, None, None] ** 1.5 * 2.2
    return D_, np.array(P[3::4], np.float32)
