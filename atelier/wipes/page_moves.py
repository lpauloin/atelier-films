"""Paper moves: the page turns, folds like a screen, is pulled away by a tab, cracks in two, drops like a sheet, is laid down like a print, or soaks like an ink stain."""

import math

import cv2
import numpy as np

from atelier.compose import easing, paste
from atelier.core import engine
from atelier.core.engine import smooth, ease_out
from atelier.core.photos import mask, ink_mask
from atelier.core import photos


def page_turn(A, B, e, back):
    """The page turns: the fold moves from right to left, the back of the page shows, B is underneath.

    back(W, H) -> the paper seen on the back of the page (an image the size of the frame).
    """
    H, W = A.shape[:2]
    xf = int(W - (W * 1.0) * smooth(e))
    o = A.copy()
    if xf < W:
        o[:, xf:] = B[:, xf:]
        l = min(W - xf, W // 3)  # noqa: E741
        g = np.linspace(0.55, 1.0, l, dtype=np.float32)[None, :, None]
        o[:, xf : xf + l] = (o[:, xf : xf + l] * g).astype(np.uint8)
    lw = min(W - xf, int(W * 0.5 * (1 - abs(2 * smooth(e) - 1)) + 2))
    x0 = max(0, xf - lw)
    if xf > x0:
        back_side = back(W, H)[:, : xf - x0].astype(np.float32)
        g = np.linspace(0.80, 1.06, xf - x0, dtype=np.float32) ** 1.5
        o[:, x0:xf] = np.clip(back_side * g[None, :, None], 0, 255).astype(np.uint8)
        s0 = max(0, x0 - W // 14)
        if x0 > s0:
            o[:, s0:x0] = (o[:, s0:x0] * np.linspace(1.0, 0.62, x0 - s0, dtype=np.float32)[None, :, None]).astype(np.uint8)
    return o


def fold_screen(A, B, e, quad, n=6):
    """Photo A folds like a folding screen of n leaves towards the left and uncovers B.

    quad(o, image, corners, shadow, light) -> o lays an image into a quadrilateral (top-left, top-right, bottom-right, bottom-left).
    """
    H, W = A.shape[:2]
    q = easing.smootherstep(e)
    o = B.copy()
    a = q * math.radians(84)
    L = W / n * math.cos(a) * (1 - 0.25 * q)
    x = -q * q * 0.30 * W
    P = [(x + L * i, 1 / (1 + math.sin(a) * 0.16 * (i % 2))) for i in range(n + 1)]
    sh = P[-1][0]
    k = int(0.06 * W)
    if 0 < sh < W:
        x1 = min(W, int(sh) + k)
        o[:, int(sh) : x1] = (o[:, int(sh) : x1] * np.linspace(0.55, 1, k, dtype=np.float32)[: x1 - int(sh)][None, :, None]).astype(np.uint8)
    for i in range(n):
        (xa, ra), (xb, rb) = P[i], P[i + 1]
        if xb > 0:
            o = quad(
                o,
                A[:, W * i // n : W * (i + 1) // n],
                [(xa, H / 2 - H / 2 * ra), (xb, H / 2 - H / 2 * rb), (xb, H / 2 + H / 2 * rb), (xa, H / 2 + H / 2 * ra)],
                0,
                1 - (0.34 if i % 2 else -0.05) * math.sin(a),
            )
    return o


def pull_tab(A, B, e, tab=(44, 64, 210)):
    """A paper tab (colour `tab`, BGR) sticks out on the right and is pulled: photo A leaves through the right, B was underneath."""
    soft = easing.smootherstep
    H, W = A.shape[:2]
    q = 0.035 * soft(e / 0.22) + 0.965 * soft((e - 0.20) / 0.80)
    dx = int(q * W * 1.12)
    z = 1 + 0.035 * (1 - soft(e))
    o = engine.zoomed(B, z).copy() if z > 1.001 else B.copy()
    k = int(0.05 * W)
    x0, x1 = max(0, dx - k), min(W, dx)
    if x1 > x0:
        o[:, x0:x1] = (o[:, x0:x1] * np.linspace(1, 0.45, k, dtype=np.float32)[x0 - dx + k : x1 - dx + k][None, :, None]).astype(np.uint8)
    if dx < W:
        o[:, dx:] = A[:, : W - dx]
        o[:, dx : min(W, dx + 5)] = (240, 247, 250)
    lw, lh = int(0.055 * W), int(0.20 * H)
    xl = int(W - lw * smooth(e / 0.15)) + max(0, dx - int(0.05 * W))  # the tab sticks out at the right edge then leaves with the photo
    if xl >= W:
        return o
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (xl + lh // 4, H // 2 - lh // 2), (W + lw, H // 2 + lh // 2), 255, -1)
    cv2.ellipse(m, (xl + lh // 4, H // 2), (lh // 4, lh // 2), 0, 90, 270, 255, -1, cv2.LINE_AA)
    s = cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, -5], [0, 1, 8]]), (W, H)), (0, 0), 7)[..., None] / 255.0 * 0.5
    o = o * (1 - s)
    mm = m[..., None] / 255.0
    o = np.ascontiguousarray(np.clip(o * (1 - mm) + np.float32(tab) * mm, 0, 255).astype(np.uint8))
    cv2.circle(o, (xl + int(lh * 0.30), H // 2), int(lh * 0.10), (225, 240, 250), -1, cv2.LINE_AA)
    return o


def slant_crack(A, B, e, glare=255):
    """The image cracks open in two along a slant, like ice; B is behind, whitened by `glare` at the very start."""
    H, W = A.shape[:2]
    x = smooth(e) ** 1.2
    dx = int(x * W * 0.62)
    sl = 0.07 * W
    m = mask(W, H, [(0, 0), (W / 2 + sl, 0), (W / 2 - sl, H), (0, H)])
    o = cv2.addWeighted(B, 1, np.full_like(B, glare), 0, 0) if e > 0.12 else cv2.addWeighted(B, e / 0.12, np.full_like(B, glare), 1 - e / 0.12, 0)
    for mm, s in ((m, -1), (255 - m, 1)):
        M = np.float32([[1, 0, s * dx], [0, 1, -s * dx * 0.12]])
        a = cv2.warpAffine(A, M, (W, H))
        k = cv2.warpAffine(mm, M, (W, H))
        o = photos.paste(o, a, k, 0, 0)
    return o


def sheet_drop(A, B, e):
    """B drops from above like a sheet being laid down, with a small bounce and a shadow along its lower edge."""
    H = A.shape[0]
    y = int(H * (1 - ease_out(e, 3) * (1 + 0.05 * math.sin(math.pi * e))))
    y = max(0, min(H, y))
    o = A.copy()
    if y < H:
        o[: H - y] = B[y:]
        o[max(0, H - y - 6) : H - y] = (o[max(0, H - y - 6) : H - y] * 0.5).astype(np.uint8)
    return o


def laid_print(A, B, e, border=(250, 250, 250)):
    """B arrives like a bordered print being laid down on a dimmed A, slightly turned, then fills the screen."""
    H, W = A.shape[:2]
    k = ease_out(e, 3)
    b = int(H * 0.03 * (1 - smooth(e)))
    Bb = paste.with_border(B, b, border) if b else B
    h, w = Bb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), (1 - k) * 11, (0.72 + 0.28 * k) * W / w)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2 + (1 - k) * H * 1.05
    return paste.paste_print(cv2.convertScaleAbs(A, alpha=1 - 0.35 * smooth(e)), Bb, M)


def ink_stain(A, B, e, ink=None, grain=40):
    """B spreads over A like an ink stain. ink(o, outline mask) -> o draws the wet edge of the stain (nothing when None)."""
    H, W = A.shape[:2]
    m, li = ink_mask(W, H, smooth(e) * 1.05, grain)
    o = photos.paste(A.copy(), B, m, 0, 0)
    return ink(o, li) if ink else o
