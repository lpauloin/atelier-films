"""The shared colour modules: the disk cache of the enhanced photos."""

import os

import numpy as np

from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.grading import enhance_cache
from atelier.image import enhance


def picture(seed=0):
    """a smooth gradient (it survives JPEG), different for each seed"""
    y, x = np.mgrid[0:60, 0:90]
    return np.dstack([x * 2 + seed, y * 3 + seed, (x + y) + seed]).astype(np.uint8)


def test_enhanced_is_computed_once_and_kept(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(enhance, "improve", lambda a, n: calls.append(n) or (255 - a))
    a, folder = picture(), str(tmp_path / "enhanced")
    first = enhance_cache.enhanced(a, "IMG_1", folder)
    assert np.array_equal(first, 255 - a) and calls == ["IMG_1"]
    assert os.listdir(folder) == ["IMG_1_90.jpg"], "one file per name and long side, and no temporary file left"
    again = enhance_cache.enhanced(a, "IMG_1", folder)
    assert calls == ["IMG_1"], "the second reading comes from the disk"
    assert again.shape == a.shape and np.abs(again.astype(int) - first).mean() < 3, "the cached JPEG is close to what was computed"


def test_enhanced_leaves_raw_photos_to_the_gentle_grading(tmp_path, monkeypatch):
    monkeypatch.setattr(enhance, "improve", lambda a, n: 1 / 0)
    a, folder = picture(1), str(tmp_path / "enhanced")
    assert np.array_equal(enhance_cache.enhanced(a, "IMG_2", folder, {"IMG_2"}), photos.soft_grade(a))
    assert not os.path.exists(folder), "nothing is written for a raw photo"


def test_temporary_file_is_private_to_the_process(tmp_path, monkeypatch):
    """Two render processes that enhance the same photo at the same time must not share a temporary file."""
    written = []
    real = enhance_cache.cv2.imwrite
    monkeypatch.setattr(enhance, "improve", lambda a, n: a)
    monkeypatch.setattr(enhance_cache.cv2, "imwrite", lambda f, *a: written.append(f) or real(f, *a))
    enhance_cache.enhanced(picture(), "IMG_3", str(tmp_path))
    assert len(written) == 1 and f".{os.getpid()}." in os.path.basename(written[0])
