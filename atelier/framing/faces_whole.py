"""Framing a group: every face whole, hair included, preferably in the upper third of the frame; and the guard that says when a frame cuts one."""

from atelier.core import photos
from atelier.core.photos import IDX
from atelier.framing import face_guard


def framing(n, w, h, W, H):
    """Centre and largest zoom (cx, cy, zmax) that show every face of photo `n` (read at w x h) whole in a W x H frame.

    The box around the faces is widened by 40 % of the largest face on each side, 70 % above (the hair) and 35 % below
    (the chin); the centre is lowered so that the faces sit in the upper part of the frame. Without faces in the
    index: the centre of the subject (`photos.subject`), zoom 1.12 at most.
    """
    v = IDX.get(n, {}).get("visages") or []
    fw, fh = min(1, W / H / (w / h)), min(1, (w / h) / (W / H))
    if not v:
        x, y, bw, bh = photos.subject(n)
        return x + bw / 2, y + bh / 2, 1.12
    hm, wm = max(b[3] for b in v), max(b[2] for b in v)
    x0, y0, x1, y1 = (
        min(b[0] for b in v) - 0.4 * wm,
        max(0, min(b[1] for b in v) - 0.7 * hm),
        max(b[0] + b[2] for b in v) + 0.4 * wm,
        max(b[1] + b[3] for b in v) + 0.35 * hm,
    )
    z = max(1.0, min(fh / max(0.05, y1 - y0), fw / max(0.05, x1 - x0)))
    return (x0 + x1) / 2, max((y0 + y1) / 2, min(y0 + fh / 2 - 0.04, (y0 + y1) / 2 + fh * 0.16)), z


def window(a, W, H, cx, cy, z):
    """The part (x0, y0, x1, y1), in fractions, of image `a` that fills a W x H frame centred on (cx, cy) at zoom z (the centre pushed back inside)."""
    h, w = a.shape[:2]
    S = max(W / w, H / h) * z
    fw, fh = W / S / w, H / S / h
    x0, y0 = min(max(cx - fw / 2, 0), 1 - fw), min(max(cy - fh / 2, 0), 1 - fh)
    return x0, y0, x0 + fw, y0 + fh


def guarded(a, W, H, cx, cy, z, n, profile, alerts):
    """Image `a` of photo `n` filling W x H (`photos.view`); every face the frame cuts is added to `alerts` as (n, box rounded to 2 decimals)."""
    if n:
        for b, _ in face_guard.cut_faces(n, window(a, W, H, cx, cy, z), profile):
            alerts.add((n, tuple(round(v, 2) for v in b)))
    return photos.view(a, W, H, cx, cy, z)
