"""Measure the real sharpness of every photo, on the face or the subject, and show the most blurred ones.

    atelier sharpness

The photo is brought down to 2000 pixels on its long side, then the fine detail (Laplacian) is measured
around the faces of the index (otherwise the subject, otherwise the centre) and over the whole image: the
better of the two scores is kept. Landmark: `atelier selection` takes a photo as fully sharp from 8
(landscape) or 10 (face, animal).

Reads work/index.jsonl and work/thumbnails/ (made by `atelier index`) and the photos in originals/.
Writes:
- work/sharpness.json: {file: sharpness} (0 for a photo that cannot be read); `atelier selection` uses it;
- work/blurred_check.jpg: the 40 most blurred photos, then 20 photos around 4 %, 8 % and 15 % of the
  ranking, with their score: to decide by eye where blur begins.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from atelier import project
from atelier.sorting import contact

LONG_SIDE = 2000  # long side every photo is brought down to before measuring: same score whatever the camera
CENTRE = [0.2, 0.2, 0.6, 0.6]  # box (x, y, width, height) looked at when the index has neither face nor subject
COLUMNS = 10
WIDTH, IMAGE_HEIGHT, HEIGHT = 256, 171, 190  # one cell of the check sheet


def _detail(gray):
    """Return the fine detail of a gray image: absolute value of the Laplacian after a light smoothing."""
    return np.abs(cv2.Laplacian(cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0), cv2.CV_32F))


def sharpness(record):
    """Return (file, sharpness) for a record of the index; (file, 0.0) if the photo cannot be read."""
    a = cv2.imread(f"{project.D}/originals/{record['f']}", cv2.IMREAD_GRAYSCALE)
    if a is None:
        return record["f"], 0.0
    e = LONG_SIDE / max(a.shape)
    a = cv2.resize(a, None, fx=e, fy=e, interpolation=cv2.INTER_AREA) if e < 1 else a
    h, w = a.shape
    boxes = record.get("faces") or record.get("obj") or record.get("attention") or [CENTRE]
    best = 0.0
    for x, y, bw, bh in boxes[:4]:  # the box widened by 20 % on every side
        c = a[int(max(0, y - bh * 0.2) * h) : int(min(1, y + bh * 1.2) * h), int(max(0, x - bw * 0.2) * w) : int(min(1, x + bw * 1.2) * w)]
        if min(c.shape) < 48:
            continue
        d = _detail(c)
        n = max(1, d.shape[0] // 32), max(1, d.shape[1] // 32)  # mean over tiles (32 per side), then the best tiles
        t = d[: d.shape[0] // n[0] * n[0], : d.shape[1] // n[1] * n[1]].reshape(d.shape[0] // n[0], n[0], d.shape[1] // n[1], n[1]).mean((1, 3))
        best = max(best, float(np.percentile(t, 90)))
    whole = cv2.resize(_detail(a), (64, 48), interpolation=cv2.INTER_AREA)
    return record["f"], max(best, float(np.percentile(whole, 92)))


def measure(workers=10):
    """Measure every .jpg photo of the index; return {file: sharpness}."""
    records = [x for x in contact.read_index() if contact.is_jpeg(x["f"])]
    if not records:
        raise SystemExit("the index holds no .jpg photo: put the photos in originals/ then run `atelier index`")
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(sharpness, records, chunksize=40))


def to_show(scores):
    """Return [(file, sharpness)] for the check sheet: the 40 most blurred, then 20 around 4 %, 8 % and 15 % of the ranking."""
    s = sorted(scores.items(), key=lambda x: x[1])
    return s[:40] + [x for share in (0.04, 0.08, 0.15) for x in s[int(len(s) * share) : int(len(s) * share) + 20]]


def check_sheet(scores):
    """Write work/blurred_check.jpg and return its path."""

    def draw(x):
        f, n = x
        image = contact.fitted(contact.thumbnail(f), WIDTH, IMAGE_HEIGHT, cv2.INTER_LINEAR)
        return contact.cell(image, WIDTH, HEIGHT, f"{n:.2f} {f[:-4][-13:]}", (3, 185))

    return contact.write_image(f"{project.D}/work/blurred_check.jpg", contact.mosaic([draw(x) for x in to_show(scores)], COLUMNS))


def main(argv=None):
    argparse.ArgumentParser(prog="atelier sharpness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    N = measure()
    v = np.array(list(N.values()))
    print("sharpness: median", round(float(np.median(v)), 2), "percentiles 3/5/10/20:", [round(float(np.percentile(v, p)), 2) for p in (3, 5, 10, 20)])
    contact.write_json("sharpness.json", N)
    check_sheet(N)
    print(len(N), "photos -> work/sharpness.json, work/blurred_check.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
