"""What a shared view asks of a look: how to read and crop a photo, grade it, caption the frame, make a print, remember a result.

A theme mixes its own answers over these plain ones (`class Refrain(_Look, print_shots.Snapshot)`), under the same
method names, looked up when a frame is drawn.
"""

from atelier.compose import recent
from atelier.core import photos
from atelier.framing import subject_crop, window
from atelier.views import prints


class LookHooks:
    """Plain answers: the photo as it is, no caption, no face check, the shared memory."""

    def read(s, n, L):
        """the photo `n` at long side L"""
        return photos.photo(n, L)

    def check(s, n, f, what=""):
        """called with every window f = (x0, y0, x1, y1) cut in the photo `n`, by the view named `what`: the place of a face guard"""

    def crop(s, n, W, H, z=1.0, anchor=None, what="", L=None):
        """the photo `n` filling W x H on its subject (or on `anchor`), at zoom z"""
        a = s.read(n, L or window.read_size(W, H))
        return subject_crop.subject_crop(a, n, W, H, z, anchor, lambda f: s.check(n, f, what))

    def finish(s, a):
        """the grade of the look"""
        return a

    def caption(s, o, t, re, **place):
        """the label of the shot laid on the frame, t seconds after it may appear, `re` seconds before it must be gone; `place` is where the view wants it"""
        return o

    def remember(s, key, make, size=10):
        return recent.SHARED.get(key, make, size)

    def backdrop(s, n, W, H, k=0.62, blur=6):
        """the photo `n` blurred and darkened, to lay things on"""
        return prints.backdrop(n, W, H, k, blur)

    def print_of(s, n, hp):
        """the photo `n` as a bordered print hp pixels high"""
        return prints.bordered(n, hp, s.finish)

    def base(s, W, H):
        return None
