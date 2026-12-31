"""Make the contact sheets of all the photos, in shooting order, with their sharpness score.

    atelier contact_sheets [START]

START: number of the first sheet to redo (0 by default: all of them). `atelier index` runs this tool after
analysing the photos.

Reads work/index.jsonl and work/thumbnails/ (made by `atelier index`) and the photos in originals/.
Writes:
- work/subject_sharpness.json: {file: sharpness of the subject}, measured at full resolution; a photo that already has
  a score is not measured again (delete the file to redo everything). Below about 7 the photo is soft;
- work/sheet_NN.jpg: 48 photos per sheet. Under each photo: its name, the day and time, the beauty
  score of the index (b) and the sharpness (n).
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from atelier import project
from atelier.sorting import contact

COLUMNS, ROWS = 8, 6
WIDTH, HEIGHT = 316, 211  # room for one thumbnail, in pixels of the sheet
BAND, BASELINE = 18, 13  # height of the caption band; baseline of the text below the image
QUALITY = 88
TILE = 48  # sharpness is judged on 48-pixel tiles: the best ones are kept
DEFAULT_SUBJECT = [0.25, 0.25, 0.5, 0.5]  # box (x, y, width, height) used when the index found no subject


def subject_sharpness(record):
    """Return (file, sharpness of the subject of the photo at full resolution); 0 if the photo cannot be read.

    Fine detail (Laplacian) inside the subject box, summed up by its best tiles (92nd percentile) and
    divided by the contrast: a soft-toned but sharp photo is not punished."""
    a = cv2.imread(f"{project.D}/originals/{record['f']}", cv2.IMREAD_GRAYSCALE)
    if a is None:
        return record["f"], 0
    h, w = a.shape
    x, y, bw, bh = (record.get("obj") or record.get("attention") or [DEFAULT_SUBJECT])[0]
    c = a[int(max(0, y) * h) : int(min(1, y + bh) * h), int(max(0, x) * w) : int(min(1, x + bw) * w)]
    if min(c.shape) < 64:
        c = a
    g = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.2)
    detail = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    n = detail.shape[0] // TILE, detail.shape[1] // TILE
    if min(n) < 1:
        return record["f"], float(detail.mean())
    tiles = cv2.resize(detail, (n[1], n[0]), interpolation=cv2.INTER_AREA)
    return record["f"], round(float(np.percentile(tiles, 92) / (c.std() + 12) * 100), 2)  # best areas of the subject, at equal contrast


def score(records, workers=8):
    """Complete and rewrite work/sharp.json: measure the photos that have no score yet; return {file: sharpness}."""
    scores = contact.read_json("subject_sharpness.json", default={})
    todo = [r for r in records if r["f"] not in scores]
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            scores.update(dict(ex.map(subject_sharpness, todo, chunksize=4)))
    contact.write_json("subject_sharpness.json", scores)
    return scores


def caption(record, scores):
    """Return "1234 05 08h30 b0.45 n12": number or end of the name, day and time, beauty, sharpness."""
    f = record["f"]
    name = f[4:8] if f.startswith(("IMG_", "MVI_", "DSC_")) else contact.stem(f)[-13:]
    when = (record.get("date") or "")[8:16].replace(":", "h")
    return f"{name} {when} b{record.get('beauty', 0):.2f} n{scores[f]:.0f}"


def make(start=0):
    """Score the sharpness, then write the sheets from number `start`; return (number of photos, files written)."""
    records = contact.by_date(contact.read_index())
    if not records:
        raise SystemExit("the index holds no photo: put the photos in originals/ then run `atelier index`")
    scores = score(records)
    path = lambda p: f"{project.D}/work/sheet_{p:02d}.jpg"
    return len(records), contact.write_sheets(records, lambda r: caption(r, scores), path, COLUMNS, ROWS, WIDTH, HEIGHT, BAND, BASELINE, QUALITY, start)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier contact_sheets", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", nargs="?", type=int, default=0, metavar="START", help="number of the first sheet to redo (0: all)")
    a = p.parse_args(argv)
    if a.start < 0:
        raise SystemExit("START is a sheet number: 0 or more")
    photos, written = make(a.start)
    total = (photos - 1) // (COLUMNS * ROWS) + 1
    if not written:
        raise SystemExit(f"nothing to redo: there are only {total} contact sheet(s), numbered from 0")
    print(f"{photos} photos, {total} contact sheet(s) -> {os.path.relpath(written[0], project.D)}" + (" ..." if len(written) > 1 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
