"""What the sorting tools share: the photo index, thumbnails, bursts, and the contact sheets of the photos of the index.

A library for the sorting tools (`contact_sheets`, `theme_sheets`, `summary`, `summary2`, `phone_summary`, `selection`,
`sharpness`); it is not run on its own.

    from atelier.sorting import contact
    from atelier.sheets import contact_sheet

    records = contact.by_date(contact.read_index())            # work/index.jsonl, made by `atelier index`
    groups = contact.bursts(records, contact.timestamp, 25)    # photos shot less than 25 s apart
    cells = [contact_sheet.cell(contact_sheet.fitted(contact.thumbnail(g[0]["f"]), 256, 171), 256, 190, g[0]["f"], (3, 185)) for g in groups]
    contact_sheet.write(contact.film_path("work", "test.jpg"), contact_sheet.grid(cells, 10))

Drawing the sheets themselves is the job of `atelier.sheets.contact_sheet`. Two layouts are used for photos, both
kept exactly as the tools have always drawn them:
- `sheet`, `write_sheets`: a grid of fixed size (empty cells stay grey), for `contact_sheets` and `theme_sheets`;
- `write_mosaics`: captioned cells glued together, the last row padded with black, for the summary sheets.
"""

import datetime
import json
import os

import cv2

from atelier import project
from atelier.sheets import contact_sheet


def film_path(*parts):
    """Return a path inside the film folder: film_path("work", "sharp.json")."""
    return os.path.join(project.D, *parts)


def stem(filename):
    """Return the file name without its extension: "DSCF1234.JPG" -> "DSCF1234"."""
    return filename.rsplit(".", 1)[0]


def is_jpeg(filename):
    """Return True for a .jpg or .jpeg photo (videos and raw files of the index are left out)."""
    return filename.lower().endswith(("jpg", "jpeg"))


def read_index():
    """Return the records of work/index.jsonl, one per photo, in file order."""
    f = film_path("work", "index.jsonl")
    if not os.path.exists(f):
        raise SystemExit(f"photo index not found ({f}): run `atelier index` in the film folder")
    with open(f, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def read_json(name, default=None, hint=None):
    """Return the content of work/<name>. If the file is missing: `default`, or, when no default is given, an error that says how to make it (`hint`)."""
    f = film_path("work", name)
    if not os.path.exists(f):
        if default is not None:
            return default
        raise SystemExit(f"{f} not found" + (f": {hint}" if hint else ""))
    with open(f, encoding="utf-8") as file:
        return json.load(file)


def write_json(name, content, **options):
    """Write work/<name> and return its path."""
    f = film_path("work", name)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, "w", encoding="utf-8") as file:
        json.dump(content, file, **options)
    return f


def by_date(records):
    """Return the records in shooting order; those without a date come last, by name."""
    return sorted(records, key=lambda r: ((r.get("date") or "9"), r["f"]))


def shot_date(record):
    """Return the shooting date of the record (datetime), or None if it is missing or unreadable."""
    try:
        return datetime.datetime.strptime(record["date"][:19], "%Y:%m:%d %H:%M:%S")
    except (KeyError, TypeError, ValueError):
        return None


def timestamp(record):
    """Return the shooting date in seconds, 0 if it is missing."""
    d = shot_date(record)
    return d.timestamp() if d else 0


def bursts(items, timestamp, gap, need_date=False):
    """Group consecutive items shot less than `gap` seconds after the previous one; return the list of groups.

    `timestamp(item)` returns seconds. With `need_date`, an item without a date (timestamp 0) always starts
    a new group; otherwise it joins the current group, like two undated photos that follow each other."""
    groups = []
    for x in items:
        if groups and (timestamp(x) or not need_date) and timestamp(x) - timestamp(groups[-1][-1]) < gap:
            groups[-1].append(x)
        else:
            groups.append([x])
    return groups


def thumbnail(filename, gray=False):
    """Return the thumbnail of photo `filename` (work/thumbnails/<stem>.jpg, made by `atelier index`), in BGR or in gray."""
    f = film_path("work", "thumbnails", stem(filename) + ".jpg")
    a = cv2.imread(f, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if a is None:
        raise SystemExit(f"thumbnail missing or unreadable: {f}\nrun `atelier index` again in the film folder")
    return a


def sheet(records, caption, columns, rows, width, height, band, baseline):
    """Return one fixed-grid contact sheet of columns x rows cells: the thumbnail of each record above `caption(record)` (see `contact_sheet.fixed_grid`)."""
    return contact_sheet.fixed_grid(((thumbnail(r["f"]), caption(r)) for r in records), columns, rows, width, height, band, baseline)


def write_sheets(records, caption, path, columns, rows, width, height, band, baseline, quality, start=0):
    """Write every fixed-grid sheet of `records`, from sheet number `start`, as `path(number)`; return the files written."""
    build = lambda page: sheet(page, caption, columns, rows, width, height, band, baseline)
    return contact_sheet.write_pages(records, columns * rows, build, path, quality, start)


def write_mosaics(items, draw, per_sheet, columns, path, quality=None):
    """Cut `items` into sheets of `per_sheet` cells (`draw(item)` returns a cell) and write `path(number)`; return the files written."""
    return contact_sheet.write_pages(items, per_sheet, lambda page: contact_sheet.grid([draw(e) for e in page], columns), path, quality)


# the names these functions had here, before they moved to atelier.sheets.contact_sheet
CAPTION, SHEET_CAPTION, GAP = contact_sheet.CAPTION, contact_sheet.SHEET_CAPTION, contact_sheet.GAP
fitted, cell, mosaic, write_image = contact_sheet.fitted, contact_sheet.cell, contact_sheet.grid, contact_sheet.write
