"""Cutting a drawing out of its white background, without a white fringe. Three ways, each kept as the look that needed it wrote it.

soft(a, …)      for painted pictures: opacity from the distance to white, edge colours taken from inside the drawing; float results
inked(a, …)     for ink drawings: the white connected to the border and the designated holes go, the white mixed in the edge
                pixels is removed; uint8 results
flooded(a, …)   for flat pictures: the near-white reached from the four corners (and from the centre, on request) goes; the
                colours are left as they are
sheet(a, …)     a sheet of several ink drawings -> the list of cropped cut-outs
proof(…)        a check sheet of cut-outs on black, on magenta and on their setting
"""

import cv2
import numpy as np

from atelier.core.photos import paste


def soft(a, holes=0.030, principal=True, min_area=30):
    """Drawing on a white (or off-white) background -> (colour 0..1 with no white at the edge, opacity 0..1), both float32.

    The background is the white connected to the borders; an enclosed white area is pierced only when it is truly pure
    (mean deviation < holes) and larger than `min_area` pixels: smoke, foam and tusks stay. principal = keep only the significant pieces.
    """
    f = a.astype(np.float32)
    e = np.concatenate([f[:4].reshape(-1, 3), f[-4:].reshape(-1, 3)])
    f = np.clip(f / np.maximum(1, np.median(e, 0)), 0, 1)
    diff = 1 - f.min(2)
    h, w = diff.shape
    cl = (diff < 0.085).astype(np.uint8)
    nb, lab, st, _ = cv2.connectedComponentsWithStats(cl, connectivity=4)
    bo = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    background = np.isin(lab, list(bo))
    if holes:
        m_ = np.bincount(lab.ravel(), diff.ravel()) / np.maximum(1, np.bincount(lab.ravel()))
        background |= np.isin(lab, [i for i in range(1, nb) if i not in bo and st[i, 4] > min_area and m_[i] < holes])
    d = cv2.distanceTransform((~background).astype(np.uint8), cv2.DIST_L2, 3)
    al = np.where(background, 0, np.where(d <= 2.2, np.clip((diff - 0.10) / 0.42, 0, 1), 1.0))
    al = np.where(d <= 1.1, np.minimum(al, 0.62), al).astype(np.float32)
    if principal:
        nb, lab, st, _ = cv2.connectedComponentsWithStats((al > 0.3).astype(np.uint8))
        g = np.isin(lab, [i for i in range(1, nb) if st[i, 4] > 0.004 * st[1:, 4].max()]).astype(np.uint8)
        al = al * cv2.dilate(g, np.ones((3, 3), np.uint8))
    s_ = ((d > 2.6) & (al > 0.95)).astype(np.float32)
    c, p = f * s_[..., None], s_  # the edge colour is taken from inside the drawing
    for sg in (1.2, 2.5, 6.0, 16.0):
        g = cv2.GaussianBlur(s_, (0, 0), sg)
        q = cv2.GaussianBlur(f * s_[..., None], (0, 0), sg)
        v = (p <= 0) & (g > 0.02)
        c[v] = (q / np.maximum(g, 1e-4)[..., None])[v]
        p = np.where(v, 1, p)
    c[p <= 0] = f[p <= 0]
    k = np.clip((d - 1.6) / 1.4, 0, 1)[..., None]
    return np.clip(f * k + c * (1 - k), 0, 1).astype(np.float32), al


def inked(a, holes=(), solids=()):
    """Ink drawing on a white background -> (decontaminated colours, alpha), both uint8.

    The background is the white CONNECTED TO THE BORDER, plus the holes designated by one point each (`holes` = [(x, y)]); over the 3 edge
    pixels, opacity is measured between white and the nearest solid colour, then the mixed-in white is removed: no fringe.
    solids = outlines to keep filled: a white area that no line closes.
    """
    a = a.astype(np.float32)
    mi, ma = a.min(2), a.max(2)
    w = ((mi >= 226) & (ma - mi < 24)).astype(np.uint8)
    n, l = cv2.connectedComponents(w, connectivity=4)
    ids = set(np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])) | {l[y, x] for x, y in holes}
    ids.discard(0)
    background = np.isin(l, list(ids))
    d = cv2.distanceTransform((~background).astype(np.uint8), cv2.DIST_L2, 5)
    fr = d >= 3.2
    _, pr = cv2.distanceTransformWithLabels((~fr).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(fr)
    tab = np.zeros((pr.max() + 1, 3), np.float32)
    tab[pr[ys, xs]] = a[ys, xs]
    F = tab[pr]
    loc = cv2.erode(a.sum(2), np.ones((5, 5), np.uint8))
    so = np.minimum(F.sum(2), loc)  # darkest colour in the neighbourhood: the ink line
    al = np.where(fr, 1.0, np.clip((765 - a.sum(2)) / np.maximum(40, 765 - so), 0, 1))
    al = np.where(background, np.where(al < 0.06, 0, al) * (d > -1), al).astype(np.float32)
    al[background & (cv2.dilate((~background).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)] = 0
    for po in solids:
        m = cv2.fillPoly(np.zeros(al.shape, np.uint8), [np.int32(np.array(po))], 1)
        m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.0)
        al2 = np.maximum(al, m)
        F = np.where(m[..., None] > 0.3, a, F)
        al = al2
    C = np.where(al[..., None] > 0.02, (a - 255 * (1 - al[..., None])) / np.maximum(al[..., None], 0.02), F)
    C = np.where((al[..., None] < 0.35), F, C)
    return np.clip(C, 0, 255).astype(np.uint8), (al * 255).astype(np.uint8)


def sheet(a, cols=3, rows=3, holes=(), solids=()):
    """A sheet of ink drawings on white, cols x rows -> [(bgr, alpha)], each cropped to its drawing with a 2-pixel margin, cut out with `inked`."""
    H, W = a.shape[:2]
    C, A = inked(a, holes, solids)
    R = []
    for j in range(rows):
        for i in range(cols):
            c, m = [z[j * H // rows : (j + 1) * H // rows, i * W // cols : (i + 1) * W // cols] for z in (C, A)]
            x, y, w, h = cv2.boundingRect((m > 24).astype(np.uint8))
            x, y = max(0, x - 2), max(0, y - 2)
            R.append((c[y : y + h + 4, x : x + w + 4].copy(), m[y : y + h + 4, x : x + w + 4].copy()))
    return R


def proof(output, L, decor, k=2):
    """Writes the check sheet `output`: each cut-out (bgr, alpha) of L on black, on magenta and on the picture `decor`, enlarged k times."""
    h = max(a.shape[0] for a, _ in L)
    R = []
    for f in ((0, 0, 0), (255, 0, 255), None):
        l = []
        for a, m in L:
            o = np.full((h + 8, a.shape[1] + 8, 3), f or 0, np.uint8)
            o = cv2.resize(decor, (o.shape[1], o.shape[0])) if f is None else o
            l.append(paste(o, a, m, 4, 4))
        R.append(np.hstack(l))
    cv2.imwrite(output, cv2.resize(np.vstack(R), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))


def flooded(a, threshold=228, inside=False, gap=60):
    """White background -> transparent; -> BGRA, the colours untouched.

    Only the white connected to the corners goes, or also the white that touches the centre (inside). A pixel is white
    above `threshold` in every channel; gap = how much colour is tolerated (small: greys only, so the shadows on the
    white go too).
    """
    b = (((a.min(2) > threshold) & (a.max(2).astype(int) - a.min(2) < gap)) * 255).astype(np.uint8)
    m = np.zeros((a.shape[0] + 2, a.shape[1] + 2), np.uint8)
    h, w = b.shape
    for p in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] + ([(w // 2, h // 2)] if inside else []):
        if b[p[1], p[0]]:
            cv2.floodFill(b, m, p, 128, flags=4)
    al = cv2.GaussianBlur(np.where(b == 128, 0, 255).astype(np.uint8), (0, 0), 0.8)
    return np.dstack([a, al])
