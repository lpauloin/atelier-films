"""Make summary contact sheets: a single photo per burst, the best one, starting from a photo number.

    atelier summary [START] [--prefix DSCF]

- START: number of the first photo to show (0 by default: all of them);
- --prefix P: start of the camera's file names, followed by four digits (DSCF by default, as in
  DSCF1234.JPG; `--prefix IMG_` for IMG_1234.JPG).

Photos are taken in the order of their names; those that follow each other by less than 25 seconds form a
burst, of which the most beautiful is kept (score "beauty" of the index).

Reads work/index.jsonl and work/thumbnails/ (made by `atelier index`).
Writes work/summary_N.jpg: 48 photos per sheet. Under each photo: its number, the day, the time and the
number of photos in the burst (x3).

See also `atelier summary2` (by place or source) and `atelier phone_summary` (phone photos).
"""

import argparse
import re
import sys

from atelier import project
from atelier.sheets import contact_sheet
from atelier.sorting import contact

GAP = 25  # seconds between two photos of the same burst
PER_SHEET, COLUMNS = 48, 8
WIDTH, IMAGE_HEIGHT, HEIGHT = 320, 213, 235  # one cell: the thumbnail fits in 320 x 213, the caption below


def number(filename, prefix):
    """Return the four-digit number that follows the prefix in the file name, or None."""
    m = re.match(re.escape(prefix) + r"(\d{4})", filename)
    return int(m.group(1)) if m else None


def best(group):
    """Return the photo of a burst with the highest beauty score."""
    return max(group, key=lambda x: x.get("beauty", 0))


def summarize(start=0, prefix="DSCF"):
    """Write the summary sheets; return (number of photos, number of bursts, files written)."""
    numbered = [(number(x["f"], prefix), x) for x in contact.read_index() if contact.is_jpeg(x["f"])]
    records = sorted([x for n, x in numbered if n is not None and n >= start], key=lambda x: x["f"])
    groups = contact.bursts(records, contact.timestamp, GAP)

    def draw(group):
        x = best(group)
        day = x.get("date") or ""
        text = f"{number(x['f'], prefix):04d} {day[8:10]} {day[11:16]} x{len(group)}"
        return contact_sheet.cell(contact_sheet.fitted(contact.thumbnail(x["f"]), WIDTH, IMAGE_HEIGHT), WIDTH, HEIGHT, text, (3, 230), 0.45)

    written = contact.write_mosaics(groups, draw, PER_SHEET, COLUMNS, lambda k: f"{project.D}/work/summary_{k}.jpg")
    return len(records), len(groups), written


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier summary", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", nargs="?", type=int, default=0, metavar="START", help="number of the first photo (0: all)")
    p.add_argument("--prefix", default="DSCF", help="start of the photo names, before the four digits (DSCF)")
    a = p.parse_args(argv)
    photos, groups, written = summarize(a.start, a.prefix)
    print(f"{photos} photos, {groups} bursts, {len(written)} contact sheet(s)" + (" -> work/summary_N.jpg" if written else ""))
    if not written:
        print(f"no photo named {a.prefix}NNNN.jpg from number {a.start} on in the index (another camera: --prefix)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
