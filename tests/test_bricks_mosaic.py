"""The photo mosaic of the bricks theme: it makes its own cache folder, and a small mosaic works."""

import shutil
import subprocess
import sys

CODE = """
from atelier import project
import os, numpy as np
from atelier.themes import bricks
assert not os.path.exists(bricks.D + "/work/bl")
N = sorted(bricks.FICH)
for n in {sizes}:
    v = bricks.Mosaique(bricks.Plein(N[7]), bricks.Plein(N[9]), [N[0], N[1]], N, n=n, recul=2.0, attente=0.2, net=0.8)
    start, close, far, end = (v.image(t, 6.0, 320, 180) for t in (0.1, 0.9, 2.2, 5.9))
    assert all(o.shape == (180, 320, 3) for o in (start, close, far, end))
    assert np.array_equal(start, bricks.Plein(N[7]).nu(0, 320, 180)), "it starts on the first photo"
    assert np.abs(far.astype(int) - start).mean() > 8, "then pulls back over the bricks"
    assert np.abs(end.astype(int) - bricks.Plein(N[9]).nu(1.0, 320, 180)).mean() < 12, "and ends on the photo they form"
print(sorted(os.listdir(bricks.D + "/work/bl")))
"""


def render(film, env, tmp_path, sizes):
    copy = tmp_path / "demo"
    shutil.copytree(film, copy, symlinks=True)
    shutil.rmtree(copy / "work" / "bl", ignore_errors=True)
    e = dict(env, PROJET=str(copy), ATELIER_PROJECT=str(copy))
    r = subprocess.run([sys.executable, "-c", CODE.format(sizes=sizes)], cwd=copy, env=e, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_mosaic_creates_its_cache_folder(film, env, tmp_path):
    out = render(film, env, tmp_path, (17,))
    assert "nappe_5_" in out and "nappe_17_" in out, "the sheets of bricks are kept in work/bl, made on demand"


def test_mosaic_with_few_bricks_per_side(film, env, tmp_path):
    out = render(film, env, tmp_path, (3, 4, 9, 14))
    assert "nappe_3_" in out and "nappe_4_" in out and "nappe_15_" not in out, "no sheet is wider than the mosaic itself"
