"""Cut every sheet of illustrations (separate drawings on a plain background) into PNG elements with a transparent background.

    atelier split_visuals [SHEET.png ...]

SHEET.png: files of visuals/ to cut; without argument, every .png of visuals/.

The background is the colour of the edges of the sheet. Every drawing that stands out from it becomes an
element, enlarged twice; elements smaller than 1.2 % of the sheet are skipped, and so is a small mark in
the bottom right corner (the signature of an image generator). Elements are numbered row by row, from left
to right. The working sizes are fixed in pixels: a very small or very large sheet is cut less well.

Writes visuals/el/<sheet>_<i>.png (colour + transparency) and the check sheet work/elements.jpg: every
element on a blue background, with its name.
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

from atelier.project import D

BACKGROUND_GAP = 22  # colour difference (0-255) from which a point is no longer background
SMALLEST_SHARE = 0.012  # share of the sheet below which an element is skipped
BLUE = (170, 60, 30)  # background of the check sheet (blue, green, red)


def elements(a):
    """Return the elements of a BGR sheet: a list of (BGR image, transparency 0-255), enlarged twice, sorted by row then from left to right."""
    H, W = a.shape[:2]
    background = np.median(np.vstack([a[:12].reshape(-1, 3), a[-12:].reshape(-1, 3), a[:, :12].reshape(-1, 3)]), 0)
    d = np.abs(a.astype(np.float32) - background).max(2)
    m = (d > BACKGROUND_GAP).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((25, 25), np.uint8)), 8)  # dilated: nearby pieces make a single element
    E = []
    for i in sorted(range(1, n), key=lambda i: (st[i, 1] // max(1, H // 3), st[i, 0])):
        x, y, w, h, s = st[i]
        if s < SMALLEST_SHARE * H * W or (x > 0.88 * W and y > 0.8 * H and s < 0.03 * H * W):
            continue  # too small, or the image generator's mark in the bottom right corner
        x0, y0, x1, y1 = max(0, x - 6), max(0, y - 6), min(W, x + w + 6), min(H, y + h + 6)
        c = a[y0:y1, x0:x1]
        al = np.clip((d[y0:y1, x0:x1] - 10) * 9, 0, 255) * (lab[y0:y1, x0:x1] == i)
        solid = cv2.morphologyEx((al > 60).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cn, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pl = np.zeros_like(solid)
        cv2.drawContours(pl, cn, -1, 1, -1)  # the light inside of a drawing (white fur on a cream background) stays opaque
        al = np.maximum(al, cv2.GaussianBlur(cv2.erode(pl, np.ones((5, 5), np.uint8)).astype(np.float32) * 255, (0, 0), 1.2))
        c2 = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
        a2 = cv2.resize(al.astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        E.append((c2, np.clip(a2, 0, 255).astype(np.uint8)))
    return E


def cut(path):
    """Write the elements of the sheet `path` to visuals/el/; return the files written."""
    a = cv2.imread(path)
    if a is None:
        raise SystemExit(f"unreadable sheet: {path}")
    written = []
    for k, (color, alpha) in enumerate(elements(a)):
        o = f"{D}/visuals/el/{os.path.basename(path)[:-4]}_{k}.png"
        cv2.imwrite(o, np.dstack([color, alpha]))
        written.append(o)
    return written


def check_sheet(files):
    """Write work/elements.jpg: every element on a blue background, with its name, six per row; return its path."""
    r = []
    for o in files:
        x = cv2.imread(o, cv2.IMREAD_UNCHANGED)
        e = 300 / max(x.shape[:2])
        x = cv2.resize(x, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
        A = x[..., 3:] / 255.0
        c = np.full((320, 320, 3), BLUE, np.uint8).astype(np.float32)
        c[: x.shape[0], : x.shape[1]] = c[: x.shape[0], : x.shape[1]] * (1 - A) + x[..., :3] * A
        c = c.astype(np.uint8)
        cv2.putText(c, os.path.basename(o)[:-4][-22:], (4, 314), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        r.append(c)
    r += [r[0] * 0] * (-len(r) % 6)
    cv2.imwrite(D + "/work/elements.jpg", np.vstack([np.hstack(r[i : i + 6]) for i in range(0, len(r), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return D + "/work/elements.jpg"


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier split_visuals", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sheets", nargs="*", metavar="SHEET.png", help="files of visuals/ (default: every .png)")
    a = p.parse_args(argv)
    sheets = [f"{D}/visuals/{os.path.basename(f)}" for f in a.sheets] or sorted(glob.glob(glob.escape(D) + "/visuals/*.png"))
    if not sheets:
        raise SystemExit(f"no .png sheet in {D}/visuals")
    for f in sheets:
        if not os.path.isfile(f):
            raise SystemExit(f"sheet not found: {f}")
    os.makedirs(D + "/visuals/el", exist_ok=True)
    V = [o for f in sheets for o in cut(f)]
    if not V:
        raise SystemExit("no element found: the drawings must stand out from a plain background that reaches the edges of the sheet")
    check_sheet(V)
    print(len(V), "elements -> visuals/el/ ; check sheet: work/elements.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
