"""What must not be cut in a photo, read from the index of the film: its faces, or else its attention area.

For the views that frame a photo themselves (walls, panels, tracking moves) from its file rather than through
`photos.framing`. The boxes of the index are fractions of the photo as it was when analysed: they are dropped when the
photo was turned afterwards.

    seen_size(path)                    (width, height) of an image as it is seen, EXIF orientation included
    index_boxes(index)                 {photo: (faces, landscape?, attention areas)} of an index.jsonl
    boxes(n, size, kind, index)        the face boxes ("v") or attention boxes ("a") of photo n, when still valid
    subject(faces, attention)          (x0, y0, x1, y1) to keep whole, or None
    anchor(subject, ar, R)             (cx, cy) for a slide that fills a window of aspect ratio R
    may_cut(subject, ar, R, zoom)      True when filling such a window may cut the subject
"""

import functools
import json
import os

from PIL import Image

_TABLES = {}


@functools.lru_cache(4000)
def seen_size(path):
    """(width, height) of the image file as it is seen: swapped when its EXIF orientation lays it on its side."""
    im = Image.open(path)
    o = (im.getexif() or {}).get(274, 1)
    w, h = im.size
    return (h, w) if o in (5, 6, 7, 8) else (w, h)


def table(index):
    """The dictionary that `index_boxes(index)` fills on first use (empty until then)."""
    return _TABLES.setdefault(index, {})


def index_boxes(index):
    """{photo name: (face boxes, analysed as landscape?, attention boxes)} read once from the index file (one JSON object per line)."""
    t = table(index)
    if not t:
        for line in open(index):
            d = json.loads(line)
            t[os.path.splitext(d["f"])[0]] = (d.get("faces") or [], d.get("W", 1) >= d.get("H", 1), d.get("attention") or [])
    return t


def boxes(n, size, kind, index):
    """Boxes (x, y, width, height as fractions, origin top left) of photo n: kind "v" = faces, otherwise attention areas.

    size = (width, height) of the photo as seen: when it no longer has the orientation it was analysed in, no box is returned.
    """
    v, landscape, attention = index_boxes(index).get(n, ([], True, []))
    w, h = size
    return [] if (w >= h) != landscape else (v if kind == "v" else attention)


def subject(faces, attention):
    """(x0, y0, x1, y1) of what must not be cut: the faces with some air around them, otherwise the largest attention area slightly shrunk; None if unknown."""
    v = faces
    if v:
        return min(b[0] - 0.25 * b[2] for b in v), min(b[1] - 0.55 * b[3] for b in v), max(b[0] + b[2] * 1.25 for b in v), max(b[1] + b[3] * 1.25 for b in v)
    if attention:
        b = max(attention, key=lambda b: b[2] * b[3])
        m = 0.04
        return b[0] + m * b[2], b[1] + m * b[3], b[0] + b[2] * (1 - m), b[1] + b[3] * (1 - m)
    return None


def anchor(s, ar, R):
    """(cx, cy) for `engine.Slide`: the window of aspect ratio R cut in a photo of aspect ratio ar stays centred on the subject s.

    Without a subject: the middle, a third from the top for a photo taller than the window.
    """
    if not s:
        return 0.5, (0.5 if ar > R else 0.33)
    fx, fy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
    an = lambda f: min(1.0, max(0.0, (f - 0.2) / 0.6))  # noqa: E731  (with no cropping margin: the point the zoom moves towards)
    if ar > R:
        vw = R / ar
        return min(1.0, max(0.0, (fx - vw / 2) / max(1e-3, 1 - vw))), an(fy)
    vh = ar / R
    return an(fx), min(1.0, max(0.0, (fy - vh / 2) / max(1e-3, 1 - vh)))


def may_cut(s, ar, R, zoom=1.12):
    """True if the subject s may be cut when a photo of aspect ratio ar fills a window of aspect ratio R (with the slight zoom of a tracking move)."""
    if not s:
        return False
    vw, vh = (R / ar, 1.0) if ar > R else (1.0, ar / R)
    return (s[2] - s[0]) > vw / zoom or (s[3] - s[1]) > vh / zoom
