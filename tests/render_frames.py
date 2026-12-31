"""render_frames.py MODULE OUT.npz [width]: a few frames of every shot and of every transition of a trial montage.

Used to make the reference frames (tests/references) and to compare with them. A view that fails is
recorded by its error message: the failure itself is part of the reference.
"""

import sys

import numpy as np


def images(module, width=480):
    from atelier.core import montage

    L, S, T = montage.layout(montage.load(module, None))
    height = width * 9 // 16
    try:
        montage.prepare(L, width, height, 2)
    except Exception as e:  # noqa: BLE001
        print("preparation:", type(e).__name__, e)
    instants = []
    for i, p in enumerate(L):
        d = p.t1 - p.t0
        instants += [(f"p{i}a", p.t0 + min(0.5, d * 0.2)), (f"p{i}m", p.t0 + d * 0.55)]
        if i and p.tr != "cut":
            instants.append((f"p{i}t", p.t0 - p.dt * 0.05))
    out = {"_duration": np.float64(T), "_shots": np.int64(len(L))}
    for name, t in instants:
        try:
            out[name] = montage.frame(L, T, min(t, T - 0.01), width, height)
        except Exception as e:  # noqa: BLE001
            out[name] = np.array(f"{type(e).__name__}: {e}"[:200])
    return out


if __name__ == "__main__":
    try:
        from atelier import project  # noqa: F401
    except ImportError:  # the old flat layout (used once to make the first references)
        from atelier import project  # noqa: F401

    np.savez_compressed(sys.argv[2], **images(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 480))
