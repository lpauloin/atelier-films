"""Make the contact sheets of phone photos, by date: one photo per series shot at the same moment.

    atelier phone_summary [FOLDER] [--output phone]

- FOLDER: folder of the photos, inside the film folder (originals/Portable by default);
- --output NAME: start of the names of the sheets (phone).

These photos are not in the index: the date comes from the file name (20240518_143000.jpg,
IMG_20240518_143000.jpg, IMG-20240518-WA0007.jpg), otherwise from the date of the file. Those that follow
each other by less than 40 seconds form a series, of which the middle photo is shown.

Writes work/<NAME>_N.jpg: 60 photos per sheet, with the date taken from the name and the number of photos
in the series (x3).

See also `atelier summary` (by photo number) and `atelier summary2` (by place or source).
"""

import argparse
import datetime
import glob
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

from atelier import project
from atelier.sheets import contact_sheet
from atelier.sorting import contact

GAP = 40  # seconds between two photos of the same series
PER_SHEET, COLUMNS = 60, 10
WIDTH, IMAGE_HEIGHT, HEIGHT = 256, 200, 218  # one cell: the thumbnail fits in 256 x 200, the caption below


def timestamp(path):
    """Return the moment of the photo in seconds, read from its name; failing that, the date of the file."""
    name = os.path.basename(path)
    try:
        m = re.search(r"(20\d{6})[_-](\d{6})", name)
        if m:
            return datetime.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
        m = re.search(r"IMG-(20\d{6})-WA(\d+)", name)  # picture received in a chat: the day, then its rank in the day
        if m:
            return datetime.datetime.strptime(m.group(1), "%Y%m%d").timestamp() + int(m.group(2)) * 3600
    except ValueError:  # digits that do not make a date
        pass
    return os.path.getmtime(path)


def label(path):
    """Return the part of the name that carries the date: "0518_143000" or "20240518_143000"."""
    name = os.path.basename(path)
    return name[4:15] if re.match(r"20\d\d", name) else name[4:19]


def thumbnail(path):
    """Return the photo turned upright and reduced to fit in a cell, in BGR."""
    with Image.open(path) as image:
        im = ImageOps.exif_transpose(image)
        im.thumbnail((WIDTH, IMAGE_HEIGHT))
        return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def summarize(folder="originals/Portable", output="phone"):
    """Write the sheets of the photos of the folder; return (number of photos, number of series, files written)."""
    d = os.path.join(project.D, folder)
    if not os.path.isdir(d):
        raise SystemExit(f"folder not found: {d}")
    files = sorted(sorted(glob.glob(glob.escape(d) + "/*.jp*g")), key=timestamp)
    groups = contact.bursts(files, timestamp, GAP)

    def draw(group):
        f = group[len(group) // 2]
        return contact_sheet.cell(thumbnail(f), WIDTH, HEIGHT, f"{label(f)} x{len(group)}", (2, 214))

    written = contact.write_mosaics(groups, draw, PER_SHEET, COLUMNS, lambda k: f"{project.D}/work/{output}_{k}.jpg")
    return len(files), len(groups), written


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier phone_summary", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "folder", nargs="?", default="originals/Portable", metavar="FOLDER", help="folder of the photos, inside the film folder (originals/Portable)"
    )
    p.add_argument("--output", default="phone", help="start of the sheet names: work/<output>_N.jpg (tel)")
    a = p.parse_args(argv)
    photos, groups, written = summarize(a.folder, a.output)
    print(f"{photos} photos, {groups} series" + (f" -> work/{a.output}_N.jpg" if written else ""))
    if not written:
        print(f"no .jpg photo in {a.folder}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
