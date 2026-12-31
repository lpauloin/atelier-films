"""Disk cache of the enhanced photos: `atelier.image.enhance` is slow, each photo goes through it once per size.

    enhanced(a, n, folder, raw=())   the enhanced version of photo `n`, read from `folder` when it is already there

A style plugs it into the photo reader and chooses its own folder (two styles whose enhancement differs must not
share one):

    photos.IMPROVE = lambda a, n: enhance_cache.enhanced(a, n, D + "/work/enhanced", RAW)
"""

import os

import cv2

from atelier.core import photos
from atelier.image import enhance


def cache_path(folder, n, a):
    """Path of the cached enhancement of photo `n` at the size of `a`: one file per name and long side."""
    return f"{folder}/{n}_{max(a.shape[:2])}.jpg"


def enhanced(a, n, folder, raw=()):
    """The enhanced photo `n` (BGR array `a`), computed once and kept in `folder`; a photo listed in `raw` only gets the gentle grading.

    The file is written under a name that holds the process id, then renamed: several render processes that meet
    the same photo at the same time never read a half-written file, nor write over each other's temporary file.
    """
    if n in raw:
        return photos.soft_grade(a)
    p = cache_path(folder, n, a)
    if os.path.exists(p):
        return cv2.imread(p)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    b = enhance.improve(a, n)
    t = f"{p}.{os.getpid()}.tmp.jpg"
    cv2.imwrite(t, b, [cv2.IMWRITE_JPEG_QUALITY, 95])
    os.replace(t, p)
    return b
