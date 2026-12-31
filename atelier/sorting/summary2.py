"""Make summary contact sheets by place or by source: one photo per burst, the most beautiful.

    atelier summary2 FILTER PREFIX [MAX]

- FILTER: text looked for in the place of each photo ("beach" keeps "North beach");
- PREFIX: start of the names of the sheets written;
- MAX: largest number of photos shown (999 by default); beyond it only the most beautiful stay, still in
  shooting order.

Photos are sorted by date; those that follow each other by less than 30 seconds form a burst.

Reads work/index.jsonl and work/thumbnails/ (made by `atelier index`) and work/places.json, which you write
yourself: {"DSCF1234.JPG": "name of the place or of the source", ...}.
Writes work/<PREFIX>_N.jpg: 60 photos per sheet, with the end of the name, the day and the time.

See also `atelier summary` (by photo number) and `atelier phone_summary` (phone photos).
"""

import argparse
import sys

from atelier import project
from atelier.sheets import contact_sheet
from atelier.sorting import contact
from atelier.sorting.summary import best

GAP = 30  # seconds between two photos of the same burst
PER_SHEET, COLUMNS = 60, 10
WIDTH, IMAGE_HEIGHT, HEIGHT = 256, 171, 190  # one cell: the thumbnail fits in 256 x 171, the caption below


def summarize(place, prefix, limit=999):
    """Write the summary sheets of the place; return (number of photos, number of bursts, number of photos shown, files written)."""
    places = contact.read_json("places.json", hint='write this file yourself: {"file.jpg": "place or source", ...}')
    records = [x for x in contact.read_index() if place in places.get(x["f"], "") and contact.is_jpeg(x["f"])]
    records.sort(key=lambda x: (contact.timestamp(x), x["f"]))
    groups = contact.bursts(records, contact.timestamp, GAP, need_date=True)
    chosen = [best(g) for g in groups]
    if len(chosen) > limit:
        kept = {id(x) for x in sorted(chosen, key=lambda x: -x.get("beauty", 0))[:limit]}
        chosen = [x for x in chosen if id(x) in kept]

    def draw(x):
        day = x.get("date") or ""
        text = f"{contact.stem(x['f'])[-8:]} {day[8:10]} {day[11:16]}"
        return contact_sheet.cell(contact_sheet.fitted(contact.thumbnail(x["f"]), WIDTH, IMAGE_HEIGHT), WIDTH, HEIGHT, text, (3, 185))

    written = contact.write_mosaics(chosen, draw, PER_SHEET, COLUMNS, lambda k: f"{project.D}/work/{prefix}_{k}.jpg")
    return len(records), len(groups), len(chosen), written


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier summary2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("filter", metavar="FILTER", help="text looked for in the place of each photo (work/places.json)")
    p.add_argument("prefix", metavar="PREFIX", help="start of the sheet names: work/<prefix>_N.jpg")
    p.add_argument("max", nargs="?", type=int, default=999, metavar="MAX", help="largest number of photos shown (999)")
    a = p.parse_args(argv)
    if a.max < 1:
        raise SystemExit("MAX is a number of photos: 1 or more")
    photos, groups, shown, written = summarize(a.filter, a.prefix, a.max)
    print(f"{photos} photos, {groups} bursts, {shown} shown" + (f" -> work/{a.prefix}_N.jpg" if written else ""))
    if not written:
        print(f'no photo whose place contains "{a.filter}" in work/places.json', file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
