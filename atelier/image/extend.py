"""Give its real pixels back to a photo that an AI has extended beyond its edges: only the added surround comes from the AI.

    atelier extend NAME AI_IMAGE [--keep 0.83]

- NAME: short name of the original photo, in originals/ (DSCF1234);
- AI_IMAGE: the same photo enlarged by an image generator ("extend this photo on the sides");
- --keep K: share of the height that is kept, from the top (0.83 by default: the mark some generators put
  in the bottom right corner is cut off; 1 to keep everything).

An AI redraws everything, faces included. Here the original photo is located inside the AI image (SIFT
matching points), the AI image is enlarged to the scale of the original, its surround is given the colours
of the real photo (passed through `enhance.improve`) and the real pixels are pasted back on top, with
blended edges.

Writes visuals/<NAME>_long.png; in a montage the photo is called "V_<NAME>_long".
"""

import argparse
import os
import sys

import cv2
import numpy as np

from atelier import project
from atelier.core import photos
from atelier.image import enhance

LONG_SIDE = 1400  # size at which the photo is compared with the AI image
FEWEST_POINTS = 4  # matching points below which the photo cannot be located


def locate(o, g):
    """Return (the 2 x 3 transform that places photo `o` inside the AI image `g`: scale, rotation, shift; the number of matching points; the number kept)."""
    k0 = LONG_SIDE / max(o.shape[:2])
    small = cv2.resize(o, None, fx=k0, fy=k0, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(6000)
    ka, da = sift.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), None)
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        raise SystemExit("no recognisable detail in one of the two images: the photo cannot be located")
    mm = [a for a, b in cv2.BFMatcher().knnMatch(da, db, k=2) if a.distance < 0.72 * b.distance]
    if len(mm) < FEWEST_POINTS:
        raise SystemExit(f"only {len(mm)} matching points: the AI image does not contain this photo (or changed it too much)")
    M, inl = cv2.estimateAffinePartial2D(
        np.float32([ka[m.queryIdx].pt for m in mm]) / k0, np.float32([kb[m.trainIdx].pt for m in mm]), ransacReprojThreshold=3.0
    )
    if M is None:
        raise SystemExit("the photo could not be located inside the AI image")
    return M, len(mm), int(inl.sum())


def extend(n, ai_image, keep=0.83):
    """Write visuals/<n>_long.png and return the image (BGR)."""
    if n not in photos.FILES:
        raise SystemExit(f"unknown photo: {n} (no {n}.* in {project.D}/originals)")
    g = cv2.imread(ai_image) if os.path.isfile(ai_image) else None
    if g is None:
        raise SystemExit(f"AI image not found or unreadable: {ai_image}")
    raw = cv2.imread(f"{project.D}/originals/{photos.FILES[n]}")
    if raw is None:
        raise SystemExit(f"unreadable photo: originals/{photos.FILES[n]}")
    o = enhance.improve(raw, n)
    M, matching, kept = locate(o, g)
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if not 0.02 < scale < 50:
        raise SystemExit(f"the photo could not be located inside the AI image (absurd scale: {scale:.3g})")
    print(f"{matching} matching points, {kept} kept; the original covers {round(scale * o.shape[1] / g.shape[1] * 100)} % of the width")
    G = cv2.resize(g, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_LANCZOS4)  # the AI image at the scale of the original
    Mi = M.copy()
    Mi[:, :2] /= scale
    Mi[:, 2] /= scale
    H, W = G.shape[:2]
    ow = cv2.warpAffine(o, Mi, (W, H), flags=cv2.INTER_LANCZOS4)
    m = np.zeros(o.shape[:2], np.float32)  # mask of the real photo, blended over 2 % of its long side
    b = max(1, int(max(o.shape[:2]) * 0.02))
    m[b:-b, b:-b] = 1
    m = cv2.warpAffine(cv2.GaussianBlur(m, (0, 0), b * 0.5), Mi, (W, H))[..., None]
    ref = cv2.warpAffine(o, Mi, (W, H)).astype(np.float32)
    z = m[..., 0] > 0.9
    gain = np.clip(ref[z].mean(0) / np.maximum(G[z].astype(np.float32).mean(0), 1.0), 0.7, 1.4)  # the AI surround takes the colour of the real photo
    out = np.clip(G.astype(np.float32) * gain * (1 - m) + ow * m, 0, 255).astype(np.uint8)
    out = out[: int(out.shape[0] * keep)]  # the bottom, where some generators put their mark, is cut off
    os.makedirs(project.D + "/visuals", exist_ok=True)
    cv2.imwrite(f"{project.D}/visuals/{n}_long.png", out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier extend", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", metavar="NAME", help="short name of the original photo")
    p.add_argument("ai_image", metavar="AI_IMAGE", help="the photo extended by the AI")
    p.add_argument("--keep", type=float, default=0.83, help="share of the height that is kept, from the top (0.83)")
    a = p.parse_args(argv)
    if not 0 < a.keep <= 1:
        raise SystemExit("--keep is a share of the height: between 0 and 1")
    out = extend(a.name, a.ai_image, a.keep)
    print(f"visuals/{a.name}_long.png", out.shape[1], "x", out.shape[0], "(surround made by AI)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
