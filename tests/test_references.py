"""The render: every trial montage must give the same frames as its reference.

The references (tests/references/*.npz) are frames reduced to 32 x 18, computed with the original
Atelier before it was reorganised. A difference points to a change of framing, of colour, of font,
of transition... intended or not. To make a reference again after an intended change:

    ATELIER_REDO=1 pytest tests/test_references.py

(`ATELIER_REFAIRE`, the name of this variable before the translation, is still read.)
"""

import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
MONTAGES = sorted(os.path.basename(f)[:-4] for f in glob.glob(HERE + "/references/*.npz"))
pytestmark = pytest.mark.slow


@pytest.fixture(scope="session")
def renders(film, env):
    """every trial montage, rendered once, each in its own process, four at a time"""

    def one(m):
        output = f"{film}/work/rendu_{m}.npz"
        r = subprocess.run([sys.executable, HERE + "/render_frames.py", m, output], cwd=film, env=env, capture_output=True, text=True, timeout=900)
        return m, (output if r.returncode == 0 else None), r.stderr[-1500:]

    with ThreadPoolExecutor(4) as ex:
        return {m: (output, err) for m, output, err in ex.map(one, MONTAGES)}


def reduced(new, key):
    """a rendered frame at the size of the references; the values that are not frames (duration, error messages) as they are"""
    if key.startswith("_") or new[key].dtype.kind == "U":
        return new[key]
    return cv2.resize(new[key], (32, 18), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("montage", MONTAGES)
def test_same_frames(montage, renders):
    output, err = renders[montage]
    assert output, f"the render of {montage} failed:\n{err}"
    new = np.load(output)
    if os.environ.get("ATELIER_REDO") or os.environ.get("ATELIER_REFAIRE"):
        np.savez_compressed(f"{HERE}/references/{montage}.npz", **{k: reduced(new, k) for k in new.files})
        pytest.skip("reference made again")
    ref = np.load(f"{HERE}/references/{montage}.npz")
    assert sorted(ref.files) == sorted(new.files), "not the same shots"
    assert float(ref["_duree"]) == pytest.approx(float(new["_duree"]), abs=1e-6)
    differences = {}
    for k in ref.files:
        if k.startswith("_"):
            continue
        if ref[k].dtype.kind == "U" or new[k].dtype.kind == "U":
            assert str(ref[k]) == str(new[k]), f"{k}: {new[k]}"
            continue
        assert new[k].shape == (270, 480, 3) and new[k].dtype == np.uint8
        small = cv2.resize(new[k], (32, 18), interpolation=cv2.INTER_AREA).astype(int)
        e = np.abs(small - ref[k]).mean()
        if e > 1.0:
            differences[k] = round(float(e), 2)
    assert not differences, f"frames different from the reference (mean difference out of 255): {differences}"
