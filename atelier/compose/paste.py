"""Laying a print on a frame: a bordered photo, placed by a matrix, with a soft shadow behind it.

Every style lays prints on a table, a cloth, a map or a blurred backdrop. The gesture is the same everywhere; what
differs is how the shadow is computed, and that difference is visible, so each way keeps its own function:

    with_border(a, border, colour)                 the image with a plain border around it: a print
    paste_print(o, a, M, offset, blur, shadow)     the print placed by the 2 x 3 matrix M; shadow = a black veil pasted
                                                   through the blurred, shifted card (full size)
    quarter_shadow(o, M, w, h, strength, offset)   shadow alone, computed at a quarter of the frame, multiplied
    hang_print(o, a, M, offset, shadow)            print and shadow blended in floating point (soft, for swinging prints)
    paste_sticker(o, sticker, cx, cy, height)      a premultiplied float sticker (image, alpha), centre and height as fractions
    place_print(o, a, cx, cy, angle, z)            a print worked only inside its bounding box (fast for small prints),
                                                   with an optional vertical motion blur
    place_quad(o, a, corners)                      a print laid on any quadrilateral, with an edging that fades as it
                                                   fills the frame

Sizes are given by the caller as pixels computed from the frame (H * 0.012…): nothing here knows a film.
"""

import cv2
import numpy as np

from atelier.core.photos import paste as _paste


def with_border(a, border, colour):
    """The image `a` with a plain border of `border` pixels of `colour` (BGR) on every side."""
    return cv2.copyMakeBorder(a, border, border, border, border, cv2.BORDER_CONSTANT, value=colour)


def _card(a):
    """An opaque mask of the size of the image `a`."""
    return np.full(a.shape[:2], 255, np.uint8)


def paste_print(o, a, M, offset=None, blur=0.0, shadow=0.0, opacity=None, border=cv2.BORDER_CONSTANT):
    """The print `a` laid on the frame `o` by the affine matrix M (2 x 3, print -> frame), over its shadow; `o` is changed in place and returned.

    offset   (dx, dy) in pixels: how far the shadow falls from the print; None = no shadow
    blur     sigma of the shadow, in pixels
    shadow   darkness of the shadow, 0 to 1
    opacity  opacity of the print itself, 0 to 1 (None = opaque): a print that appears
    border   how the print is read beyond its edge (cv2.BORDER_REPLICATE avoids a dark fringe on a rotated edge)
    """
    H, W = o.shape[:2]
    card = _card(a)
    al = cv2.warpAffine(card, M, (W, H), flags=cv2.INTER_LINEAR)
    if offset is not None:
        sh = cv2.GaussianBlur(cv2.warpAffine(card, M + np.float32([[0, 0, offset[0]], [0, 0, offset[1]]]), (W, H)), (0, 0), blur)
        _paste(o, np.zeros_like(o), cv2.convertScaleAbs(sh, alpha=shadow), 0, 0)
    return _paste(
        o, cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=border), al if opacity is None else cv2.convertScaleAbs(al, alpha=opacity), 0, 0
    )


def quarter_shadow(o, M, w, h, strength=0.45, offset=(0.008, 0.014), blur=0.012):
    """Darkens `o` in place under a w x h card placed by M: the shadow is computed at a quarter of the frame, then enlarged.

    offset and blur are fractions of the height of the frame.
    """
    H, W = o.shape[:2]
    s = cv2.warpAffine(np.full((h, w), 255, np.uint8), (np.float32(M) + np.float32([[0, 0, H * offset[0]], [0, 0, H * offset[1]]])) * 0.25, (W // 4, H // 4))
    s = cv2.resize(cv2.GaussianBlur(s, (0, 0), H * blur / 4), (W, H))
    o[:] = (o * (1 - s.astype(np.float32)[..., None] / 255 * strength)).astype(np.uint8)


def hang_print(o, a, M, offset, shadow, sigma=5):
    """The print `a` placed by M on `o`, over a shadow shifted by `offset` = (dx, dy) pixels and of darkness `shadow`; -> a new frame.

    The shadow is computed on a frame reduced to about 320 pixels wide and the whole is blended in floating point: no
    banding when the print swings slowly.
    """
    H, W = o.shape[:2]
    k = cv2.warpAffine(_card(a), M, (W, H), flags=cv2.INTER_LINEAR)
    q = max(1, W // 320)
    so = cv2.warpAffine(k, np.float32([[1 / q, 0, offset[0] / q], [0, 1 / q, offset[1] / q]]), (W // q, H // q), flags=cv2.INTER_AREA)
    so = cv2.resize(cv2.GaussianBlur(so, (0, 0), sigma), (W, H))
    o = o * (1 - shadow * so[..., None].astype(np.float32) / 255)
    z = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    kk = k[..., None].astype(np.float32) / 255
    return np.clip(o * (1 - kk) + z * kk, 0, 255).astype(np.uint8)


def paste_sticker(o, sticker, cx, cy, height, angle=0.0, shadow=0.45, offset=0.012, blur=0.008):
    """A sticker = (premultiplied float image, float alpha 0-1) pasted on `o`; -> a new frame.

    cx, cy   centre, as fractions of the frame
    height   as a fraction of the height of the frame
    angle    degrees
    shadow   darkness of the shadow (0 = none); offset and blur as fractions of the height of the frame
    """
    rgb, al = sticker
    H, W = o.shape[:2]
    k = height * H / rgb.shape[0]
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, k)
    M[0, 2] += cx * W - w / 2
    M[1, 2] += cy * H - h / 2
    R = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_AREA if k < 0.6 else cv2.INTER_LINEAR)
    A = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_LINEAR)
    if shadow:
        d = int(H * offset)
        S = cv2.GaussianBlur(np.roll(np.roll(A, d, 0), d, 1), (0, 0), H * blur) * shadow
        o = (o * (1 - S[..., None])).astype(np.uint8)
    return np.clip(o * (1 - A[..., None]) + R, 0, 255).astype(np.uint8)


def place_print(o, a, cx, cy, angle, z=1.0, shadow=0.45, motion=0.0, offset=(0.010, 0.016), blur=None, margin=0.03):
    """The print `a` centred on (cx, cy), in pixels, turned by `angle` degrees, at scale z; only its bounding box is worked on. `o` is changed in place and returned.

    shadow   darkness of the shadow; offset as fractions of the height of the frame, margin as a fraction of its width
    blur     sigma of the shadow in pixels (None: the width of the frame / 150)
    motion   vertical motion blur, in pixels (below 1.5: none)
    """
    H, W = o.shape[:2]
    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, z)
    M[:, 2] += (cx - w / 2, cy - h / 2)
    R = (w * w + h * h) ** 0.5 / 2 * z + W * margin
    x0, y0, x1, y1 = int(max(0, cx - R)), int(max(0, cy - R)), int(min(W, cx + R)), int(min(H, cy + R))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return o
    M[:, 2] -= (x0, y0)
    s = (x1 - x0, y1 - y0)
    f = cv2.warpAffine(a, M, s, flags=cv2.INTER_AREA if z < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, s, flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    if motion > 1.5:
        k = int(motion) | 1
        f, m = cv2.blur(f, (1, k)), cv2.blur(m, (1, k))
    r = o[y0:y1, x0:x1].astype(np.float32)
    om = cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, H * offset[0]], [0, 1, H * offset[1]]]), s), (0, 0), W / 150 if blur is None else blur)
    r *= 1 - shadow * om[..., None]
    o[y0:y1, x0:x1] = np.clip(r * (1 - m[..., None]) + f * m[..., None], 0, 255).astype(np.uint8)
    return o


def place_quad(o, a, c, shadow=0.5, edging=0.010, colour=(238, 242, 245), offset=(0.008, 0.014), blur=None):
    """The image `a` laid on the quadrilateral c (top-left, top-right, bottom-right, bottom-left, in pixels); -> a new frame.

    edging   width of the light border, as a fraction of the width of `a`; it fades when the quadrilateral reaches the width of the frame
    shadow   darkness of the soft shadow behind; offset as fractions of the width of the frame
    blur     sigma of the shadow in pixels (None: the width of the frame / 420)
    A quadrilateral as wide as the frame returns the warped image alone.
    """
    H, W = o.shape[:2]
    h, w = a.shape[:2]
    width = np.linalg.norm(c[1] - c[0])
    b = edging * min(1.0, max(0.0, (W * 1.0 - width) / (W * 0.05)))
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), c)
    g = b * w
    M2 = cv2.getPerspectiveTransform(np.float32([[g, g], [w + g, g], [w + g, h + g], [g, h + g]]), c)
    w3, h3 = int(w + 2 * g), int(h + 2 * g)
    if shadow and width < W * 0.995:
        m = np.zeros((H // 6, W // 6), np.float32)
        cv2.fillConvexPoly(m, np.int32((c + [W * offset[0], W * offset[1]]) / 6), 1.0)
        m = cv2.resize(cv2.GaussianBlur(m, (0, 0), W / 420 if blur is None else blur), (W, H))
        o = (o * (1 - shadow * m[..., None])).astype(np.uint8)
    if g > 0.5:
        f = np.full((h3, w3, 3), colour, np.uint8)
        f[int(g) : int(g) + h, int(g) : int(g) + w] = a
        a, M = f, M2
    r = cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_AREA if width < W * 0.5 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ma = cv2.warpPerspective(np.full(a.shape[:2], 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
    if width >= W * 0.995:
        return r
    ma = ma[..., None] / 255.0
    return (o * (1 - ma) + r * ma).astype(np.uint8)
