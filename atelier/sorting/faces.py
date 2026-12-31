"""Cut out every head (face and hair) found in the photos, to tell who is in which photo.

    atelier faces

The faces come from the index; those covering less than 0.12 % of the photo are skipped, and so are the
photos listed in work/floues.json (optional: a list of file names to leave out).

Reads work/index.jsonl (made by `atelier index`) and the photos in originaux/.
Writes:
- work/tetes.json: [[file, [x, y, width, height]], ...], the face box as fractions of the photo;
- work/tetes/NNNNN.jpg: head number N of that list, 256 pixels wide (missing if the crop is smaller than
  60 pixels or if the photo cannot be read).
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2

from atelier import project
from atelier.sorting import contact

SMALLEST_FACE = 0.0012  # area of the face, as a fraction of the photo: below it the head would be unreadable
ENLARGE = 2.3  # side of the crop, in multiples of the longest side of the face
WIDTH = 256  # width of the heads written, in pixels


def crop_head(job):
    """Write work/tetes/<i>.jpg for job = (i, file, face box); return i, or None if nothing was written."""
    i, f, box = job
    im = cv2.imread(f"{project.D}/originaux/{f}")
    if im is None:
        return None
    H, W = im.shape[:2]
    x, y, w, h = box
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    s = max(w * W, h * H) * ENLARGE
    x0, y0, x1, y1 = (
        int(max(0, cx - s / 2)),
        int(max(0, cy - s * 0.5)),
        int(min(W, cx + s / 2)),
        int(min(H, cy + s * 0.75)),
    )  # more room below: neck and shoulders
    c = im[y0:y1, x0:x1]
    if min(c.shape[:2]) < 60:
        return None
    head = cv2.resize(c, (WIDTH, int(WIDTH * c.shape[0] / c.shape[1])), interpolation=cv2.INTER_AREA)
    return i if cv2.imwrite(f"{project.D}/work/tetes/{i:05d}.jpg", head, [cv2.IMWRITE_JPEG_QUALITY, 90]) else None


def faces():
    """Return [(file, box)] for every face that is large enough in the sharp photos of the index."""
    blurred = set(contact.read_json("floues.json", default=[]))
    return [
        (x["f"], b)
        for x in contact.read_index()
        if x["f"] not in blurred and contact.is_jpeg(x["f"])
        for b in x.get("visages") or []
        if b[2] * b[3] > SMALLEST_FACE
    ]


def main(argv=None):
    argparse.ArgumentParser(prog="atelier faces", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    found = faces()
    contact.write_json("tetes.json", found)
    if not found:
        print("no face in the index: no head to cut out (work/tetes.json is empty)")
        return 0
    os.makedirs(project.D + "/work/tetes", exist_ok=True)
    with ProcessPoolExecutor(10) as ex:
        n = sum(1 for r in ex.map(crop_head, [(i, f, b) for i, (f, b) in enumerate(found)], chunksize=30) if r is not None)
    print(f"{len(found)} faces, {n} heads cut out -> work/tetes/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
