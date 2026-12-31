"""Set a backdrop behind the photos of a model train layout, at full resolution.

    atelier backdrop_photos

A tool for one film only: the photos (named by the time in a file name "PXL_20261223_<time>….jpg" of originals/),
their backdrop and their settings are the list `PHOTOS` of this file. Kept in working order to make that film
again; for another film, copy the list into a script of the film and call `composite_photo`. The image work is
in backdrop.py.

Each photo needs its mask `work/masks/<photo>.png` (the cutout of the train: `atelier matte`) and the
backdrop `visuals/<backdrop>.png`. Writes into work/backdrop/, for each photo (<t> = its time):

    <t>_<backdrop>_fg.jpg    the photo graded for the backdrop (night, shadow)
    <t>_<backdrop>_k.png     the share of backdrop at each point (0 = photo, 255 = backdrop)
    <t>_<backdrop>_bg.jpg    the backdrop, framed wider so that it can slide behind
    <t>_raw.jpg             the original photo
    <t>_m.png                the mask of the train, refined (the backdrop shows through the pantographs)

and `preview/backdrop_photos.jpg`, the contact sheet of all the photos with their backdrop.
"""

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from atelier.project import D
from atelier.sheets import contact_sheet
from atelier.video.backdrop import layers, refine_mask, wall_mask

# (time of the photo, backdrop, night from 0 to 1, height of the horizon of the backdrop)
PHOTOS = [
    (135222, "depot", 0.8, 0.74),
    (135253, "depot", 0.8, 0.74),
    (135349, "depot", 0.8, 0.74),
    (135408, "depot", 0.8, 0.74),
    (135826, "depot", 0.8, 0.74),
    (135829, "depot", 0.8, 0.74),
    (135924, "depot", 0.8, 0.74),
    (135616, "alps", 0.35, 0.66),
    (135640, "countryside", 0.12, 0.60),
    (135643, "alps", 0.35, 0.66),
    (135644, "countryside", 0.12, 0.60),
    (140029, "alps", 0.4, 0.66),
    (140042, "countryside", 0.12, 0.60),
    (140050, "countryside", 0.12, 0.60),
    (135453, "countryside", 0.12, 0.60),
]


def files_of(x):
    """Return (photo, mask, backdrop) for one line of PHOTOS; stop, saying what is missing."""
    h, backdrop_name, _, _ = x
    f = sorted(glob.glob(f"{glob.escape(D)}/originals/PXL_20261223_{h}*.jpg"))
    if not f:
        raise SystemExit(f"photo not found: {D}/originals/PXL_20261223_{h}….jpg (this tool belongs to the film of model trains)")
    mask, backdrop = f"{D}/work/masks/{os.path.basename(f[0])[:-4]}.png", f"{D}/visuals/{backdrop_name}.png"
    for g, what in ((mask, "mask of the train not found (`atelier matte`)"), (backdrop, "backdrop not found")):
        if not os.path.isfile(g):
            raise SystemExit(f"{what}: {g}")
    return f[0], mask, backdrop


def composite_photo(x):
    """Write the layers of one photo `x` = (time, backdrop, night, horizon) into work/backdrop/; return the photo with its backdrop in 640x480, for the contact sheet."""
    h, backdrop_name, nu, hz = x
    f, mask, backdrop = files_of(x)
    a = cv2.imread(f)
    m = cv2.imread(mask, 0)
    m = cv2.resize(m, a.shape[1::-1])
    B = f"{D}/work/backdrop/{h}"
    fg, K, bg = layers(a, cv2.imread(backdrop), m, nu, horizon=hz, shadow=0.25 if backdrop_name == "depot" else 0.55)
    cv2.imwrite(f"{B}_{backdrop_name}_fg.jpg", fg, [1, 96])
    cv2.imwrite(f"{B}_{backdrop_name}_k.png", K)
    cv2.imwrite(f"{B}_{backdrop_name}_bg.jpg", bg, [1, 95])
    cv2.imwrite(f"{B}_raw.jpg", a, [1, 96])
    _, L = wall_mask(a, m)
    cv2.imwrite(f"{B}_m.png", (refine_mask(a, m.astype(np.float32) / 255, L, 2) * 255).astype(np.uint8))
    hh, ww = a.shape[:2]
    c = bg[(bg.shape[0] - hh) // 2 : (bg.shape[0] - hh) // 2 + hh, (bg.shape[1] - ww) // 2 : (bg.shape[1] - ww) // 2 + ww]
    k = K[..., None] / 255.0
    return cv2.resize((fg * (1 - k) + c * k).astype(np.uint8), (640, 480))


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier backdrop_photos", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args(argv)
    for x in PHOTOS:
        files_of(x)
    os.makedirs(f"{D}/work/backdrop", exist_ok=True)
    os.makedirs(f"{D}/preview", exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        t = list(ex.map(composite_photo, PHOTOS))
    contact_sheet.write(f"{D}/preview/backdrop_photos.jpg", contact_sheet.grid(t, 5))
    print(len(PHOTOS), "photos composited -> work/backdrop/; contact sheet: preview/backdrop_photos.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
