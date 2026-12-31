"""Arrays kept on disk under a key made of their parameters: several rendering processes share one computation."""

import hashlib
import os

import numpy as np


def key(*a, version=""):
    """Twelve hexadecimal digits for the parameters `a` (their repr); `version` changes every key at once."""
    return hashlib.md5((version + repr(a)).encode()).hexdigest()[:12]


def arrays(folder, name, digest, make):
    """The dict of arrays `make()` returns, computed once and kept in `folder`/`name`_`digest`.npz (written whole, then renamed: safe between processes)."""
    os.makedirs(folder, exist_ok=True)
    f = f"{folder}/{name}_{digest}.npz"
    if not os.path.exists(f):
        r = make()
        tmp = f"{f}.{os.getpid()}.npz"
        np.savez(tmp, **r)
        os.replace(tmp, f)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}
