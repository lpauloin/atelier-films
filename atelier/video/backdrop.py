"""Replace the bare wall behind a scale model with a painted backdrop, keeping the real model and its subject.

A library without a command, written for one film of model trains: a layout filmed in front of a light wall,
which gets a model maker's backdrop. The thresholds (a wall with little color, light, without detail) are those
of that shoot; the tool has not been generalized. It is kept in working order to make that film again:
`backdrop_photos.py` uses it for the photos, `clips.py` for the clips (`Passage(…, decor="name")`).

Images are BGR (OpenCV). The mask `m` is the cutout of the subject (the train), the size of the image.

    wall_mask(a, m)                 (share of backdrop per pixel, 0 to 1; height of the bottom of the wall for each column)
    composite(a, background, m, …)  the photo `a` with the backdrop behind it: a finished image
    layers(a, background, m, …)     (graded foreground, share of backdrop 0 to 255, backdrop framed wider), to move the backdrop behind
    refine_mask(a, m, L)            the mask of the subject, pierced where the wall shows through (pantograph, between the bars)
    fit_line(col, ok)               the line of the bottom of the wall: a robust straight line through the reliable points
"""

import cv2
import numpy as np


def refine_mask(a, m, L=None, scale=1):
    """Refine the mask of the train (0..1): in the zone above the horizon L, what has the local color of the wall becomes transparent (pantograph diamond, between the bars)."""
    h, w = a.shape[:2]
    e = 1 / scale
    p = a if scale == 1 else cv2.resize(a, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    mm = m if scale == 1 else cv2.resize(m, p.shape[1::-1], interpolation=cv2.INTER_AREA)
    H, W = mm.shape
    lab = cv2.cvtColor(p, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    wall = ((hsv[..., 1] < 50) & (hsv[..., 2] > 110) & (mm < 0.04)).astype(np.float32)
    if L is not None:
        wall *= np.arange(H, dtype=np.float32)[:, None] < (cv2.resize(L[None].astype(np.float32), (W, 1))[0] * e)[None] - 4
    if wall.sum() < 200:
        return m
    k = int(W * 0.06) | 1
    den = cv2.blur(wall, (k, k))
    ref = cv2.blur(lab * wall[..., None], (k, k)) / np.maximum(den, 1e-4)[..., None]
    for _ in range(3):  # spread the color of the wall under the train
        empty = den < 1e-3
        ref2 = cv2.blur(ref * (~empty)[..., None], (k * 2 + 1, k * 2 + 1))
        d2 = cv2.blur((~empty).astype(np.float32), (k * 2 + 1, k * 2 + 1))
        ref = np.where(empty[..., None], ref2 / np.maximum(d2, 1e-4)[..., None], ref)
        den = np.where(empty, d2, den)
    dE = np.sqrt(((lab - ref) ** 2 * np.array([0.55, 1.6, 1.6], np.float32)).sum(2))
    wallness = np.clip(1 - (dE - 7) / 7, 0, 1) * (den > 1e-3)
    ys = np.where(mm.max(1) > 0.5)[0]
    if len(ys) == 0:
        return m
    zone = np.zeros((H, W), np.float32)
    y0, y1 = ys.min(), ys.max()
    if L is not None:
        zone = (np.arange(H, dtype=np.float32)[:, None] < (cv2.resize(L[None].astype(np.float32), (W, 1))[0] * e)[None] + (y1 - y0) * 0.03).astype(np.float32)
    else:
        zone[: int(y0 + (y1 - y0) * 0.40)] = 1
    # only the thin zones are pierced: where the train is not massive; the body stays solid
    solid = cv2.erode((mm > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(W * 0.035) | 1, int(W * 0.035) | 1)))
    body = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(W * 0.05) | 1, int(W * 0.05) | 1))).astype(np.float32)
    hole = cv2.GaussianBlur(wallness * zone * (1 - body), (0, 0), 0.8 if scale == 1 else 0.6)
    o = mm * (1 - np.clip(hole * 1.25, 0, 1))
    return (
        o
        if scale == 1
        else np.minimum(
            m,
            cv2.resize(o, (w, h), interpolation=cv2.INTER_LINEAR)
            + (1 - cv2.resize(np.clip(hole * 1.25, 0, 1), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5) * m,
        )
    )


def fit_line(col, ok):
    """Return the horizon line of the layout: a robust straight line through the visible bottom of the wall (None if too little of it shows)."""
    xs = np.arange(len(col))
    if ok.sum() < len(col) * 0.08:
        return None
    x, y = xs[ok].astype(np.float32), col[ok].astype(np.float32)
    for _ in range(4):
        p = np.polyfit(x, y, 1) if len(x) > 8 and np.ptp(x) > len(col) * 0.25 else np.array([0.0, np.median(y)])
        r = np.abs(np.polyval(p, x) - y)
        g = r <= max(2.5, np.percentile(r, 70))
        if g.all():
            break
        x, y = x[g], y[g]
    p[0] = np.clip(p[0], -0.25, 0.25)
    return np.polyval(p, xs).astype(np.float32)


def wall_mask(a, m=None):
    """Return (mask 0..1 of the background to replace: everything above the bottom of the wall, except the train; height of the bottom of the wall for each column)."""
    h, w = a.shape[:2]
    W = 480
    s = W / w
    H = int(h * s)
    p = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c = ((hsv[..., 1] < 46) & (hsv[..., 2] > 112) & (cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (0, 0), 2) < 5)).astype(np.uint8)
    c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    c = cv2.morphologyEx(c, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, l = cv2.connectedComponents(c)
    top = set(np.unique(l[:3])) - {0}
    k = np.isin(l, list(top))
    tr = np.zeros((H, W), bool) if m is None else cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) > 50
    col = np.where(k.any(0), H - 1 - np.argmax(k[::-1], axis=0), -1)
    xs = np.arange(W)
    ok = (col > 2) & ~tr[np.clip(col + 4, 0, H - 1), xs] & (col < H * 0.8)
    lim = fit_line(col, ok)
    lim = np.full(W, max(4.0, H * 0.06), np.float32) if lim is None else lim
    L = cv2.resize(lim[None], (w, 1))[0] / s
    yy = np.arange(h, dtype=np.float32)[:, None]
    K = np.clip((L[None] - yy) / (h * 0.03) + 0.5, 0, 1)
    K = K * K * (3 - 2 * K)
    if m is not None:
        al = refine_mask(a, cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255, L, 2)
        al = np.clip(cv2.GaussianBlur(al, (0, 0), 1.5) * 1.6 - 0.2, 0, 1)
        K = K * (1 - al)
    return K, L


def composite(a, background, m=None, night=0.0, blur=5.0, haze=0.5, horizon=0.70):
    """Return the photo `a` with the backdrop `background` behind it; night 0..1 matches the real scene to the backdrop; haze: a veil where layout and backdrop meet."""
    h, w = a.shape[:2]
    k, lim = wall_mask(a, m)
    k = k[..., None]
    bottom = float(np.median(lim))
    e = 1.12
    f = cv2.resize(background, (int(w * e), int(w * e * background.shape[0] / background.shape[1])), interpolation=cv2.INTER_CUBIC)
    f = f[:, (f.shape[1] - w) // 2 : (f.shape[1] - w) // 2 + w]
    fh = f.shape[0]
    y0 = int(fh * horizon - bottom)
    f = f[y0 : y0 + h] if y0 >= 0 else cv2.copyMakeBorder(f, -y0, 0, 0, 0, cv2.BORDER_REPLICATE)[:h]
    if f.shape[0] < h:
        f = cv2.copyMakeBorder(f, 0, h - f.shape[0], 0, 0, cv2.BORDER_REPLICATE)
    f = cv2.GaussianBlur(f, (0, 0), blur * w / 4000).astype(np.float32) if blur else f.astype(np.float32)
    r = a.astype(np.float32)
    amb = f[int(max(0, bottom - h * 0.25)) : int(bottom) + 1].reshape(-1, 3).mean(0)
    amb = amb / max(amb.max(), 1)  # color of the light of the backdrop
    if night:
        lum = np.clip((r.max(2, keepdims=True) - 215) / 35, 0, 1) * (1 if m is None else (cv2.resize(m, (w, h)) > 128)[..., None])
        d = r * (1 - 0.68 * night) * (1 - 0.5 * night + 0.5 * night * amb * 1.2)
        r = d * (1 - lum) + a * lum
    yy = np.arange(h, dtype=np.float32)[:, None]
    v = np.exp(-(((yy - lim[None]) / (h * 0.07)) ** 2)) * haze
    v = (v * (1 - (0 if m is None else cv2.resize(m, (w, h)) / 255.0) * 0.75))[..., None]
    o = r * (1 - k) + f * k
    hz = cv2.GaussianBlur(f, (0, 0), w / 40)[int(min(h - 1, max(0, bottom - h * 0.06)))].mean(0)
    o = o * (1 - v) + hz * v
    return np.clip(o, 0, 255).astype(np.uint8)


def layers(a, background, m=None, night=0.0, blur=5.0, haze=0.5, horizon=0.70, margin=1.14, shadow=0.0):
    """Return (graded foreground, K = share of backdrop 0..255, backdrop framed wider by `margin` so that it can move behind)."""
    h, w = a.shape[:2]
    k, lim = wall_mask(a, m)
    bottom = float(np.median(lim))
    e = 1.12 * margin
    W2, H2 = int(w * margin), int(h * margin)
    f = cv2.resize(background, (int(w * e), int(w * e * background.shape[0] / background.shape[1])), interpolation=cv2.INTER_CUBIC)
    x0 = (f.shape[1] - W2) // 2
    f = f[:, x0 : x0 + W2]
    fh = f.shape[0]
    y0 = int(fh * horizon - bottom - (H2 - h) / 2)
    f = f[y0 : y0 + H2] if y0 >= 0 else cv2.copyMakeBorder(f, -y0, 0, 0, 0, cv2.BORDER_REPLICATE)[:H2]
    if f.shape[0] < H2:
        f = cv2.copyMakeBorder(f, 0, H2 - f.shape[0], 0, 0, cv2.BORDER_REPLICATE)
    f = cv2.GaussianBlur(f, (0, 0), blur * w / 4000) if blur else f
    r = a.astype(np.float32)
    c = f[(H2 - h) // 2 : (H2 - h) // 2 + h, (W2 - w) // 2 : (W2 - w) // 2 + w].astype(np.float32)
    amb = c[int(max(0, bottom - h * 0.25)) : int(bottom) + 1].reshape(-1, 3).mean(0)
    amb = amb / max(amb.max(), 1)
    if night:
        lum = np.clip((r.max(2, keepdims=True) - 215) / 35, 0, 1) * (1 if m is None else (cv2.resize(m, (w, h)) > 128)[..., None])
        tr = 0.0 if m is None else (cv2.resize(m, (w, h)).astype(np.float32) / 255)[..., None]
        d = r * (1 - 0.68 * night * (1 - 0.38 * tr)) * (1 - 0.5 * night + 0.5 * night * amb * 1.2)
        r = d * (1 - lum) + a * lum
    if shadow and m is not None:  # studio lighting: the train in the light, the rest falls into half-darkness
        q = cv2.resize(m, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        near = cv2.resize(np.clip(cv2.GaussianBlur(q, (0, 0), w / 8 * 0.09) * 2.2, 0, 1), (w, h), interpolation=cv2.INTER_CUBIC)
        near = np.maximum(near, cv2.resize(m, (w, h)).astype(np.float32) / 255)[..., None]
        r = r * (1 - shadow * (1 - near)) * (1 - shadow * 0.25 * (1 - near) * (1 - amb))
    yy = np.arange(h, dtype=np.float32)[:, None]
    v = np.exp(-(((yy - lim[None]) / (h * 0.07)) ** 2)) * haze
    v = (v * (1 - (0 if m is None else cv2.resize(m, (w, h)) / 255.0) * 0.75))[..., None]
    hz = cv2.GaussianBlur(c, (0, 0), w / 40)[int(min(h - 1, max(0, bottom - h * 0.06)))].mean(0)
    r = r * (1 - v) + hz * v
    return np.clip(r, 0, 255).astype(np.uint8), (k * 255).astype(np.uint8), f
