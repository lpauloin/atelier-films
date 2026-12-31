"""Make contact sheets by theme: the animals, the photos of each day, or any words of the index.

    atelier theme_sheets                              the two original themes: animals and days
    atelier theme_sheets animals                      only one of the known themes (animals, days)
    atelier theme_sheets birds --words bird gull      a theme of your own: the photos where the index saw these words
    atelier theme_sheets lake --prefix LAKE_          or the photos whose name starts that way

- THEME: name of the theme, used in the names of the files written;
- --words WORD...: words of the index (the labels of Apple Vision: `mountain`, `bird`...);
- --threshold T: lowest confidence accepted for a word, from 0 to 1 (0.25 by default);
- --prefix P: start of the file names. The theme "days" is `--prefix DAY`: photos renamed DAY01_..., DAY02_...
  for each day of the trip, sorted by name.

Reads work/index.jsonl, work/thumbnails/ and work/subject_sharpness.json (made by `atelier index`).
Writes work/f_<theme>_N.jpg: 35 photos per sheet, with the name, the beauty (b) and the sharpness (s).
"""

import argparse
import sys

from atelier import project
from atelier.sorting import contact

COLUMNS, ROWS = 7, 5
WIDTH, HEIGHT = 360, 240  # room for one thumbnail, in pixels of the sheet
BAND, BASELINE = 20, 14  # height of the caption band; baseline of the text below the image
QUALITY = 85
THRESHOLD = 0.25
ANIMALS = ("animal", "mammal", "deer", "ungulates", "bird", "gull", "fox", "seal", "bear", "canine", "reindeer", "marine_mammal", "whale", "walrus")
THEMES = {"animals": dict(words=ANIMALS), "days": dict(prefix="DAY")}  # the theme names are part of the file names written


def has_word(record, *words, threshold=THRESHOLD):
    """Return True if the index saw one of these words in the photo with a confidence above `threshold`."""
    return any(m in words and p > threshold for m, p in record.get("words", []))


def choose(records, words=(), prefix=None, threshold=THRESHOLD):
    """Return the records of the theme: by words (sorted by date) or by start of name (sorted by name)."""
    if words:
        records = contact.by_date([r for r in records if has_word(r, *words, threshold=threshold)])
    if prefix:
        records = sorted([r for r in records if r["f"].startswith(prefix)], key=lambda r: r["f"])
    return records


def write_theme(records, name, scores):
    """Write the sheets work/f_<name>_N.jpg of these records; return the files written (none if the list is empty)."""
    caption = lambda r: f"{contact.stem(r['f'])[:22]} b{r.get('beauty', 0):.1f} s{scores.get(r['f'], 0):.0f}"
    written = contact.write_sheets(records, caption, lambda p: f"{project.D}/work/f_{name}_{p}.jpg", COLUMNS, ROWS, WIDTH, HEIGHT, BAND, BASELINE, QUALITY)
    print(f"{name}: {len(records)} photos, {len(written)} contact sheet(s) -> work/f_{name}_N.jpg" if written else f"{name}: no photo for this theme")
    return written


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier theme_sheets", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("theme", nargs="?", metavar="THEME", help="name of the theme (default: animals then days)")
    p.add_argument("--words", nargs="+", default=[], metavar="WORD", help="words of the index that define the theme")
    p.add_argument("--prefix", help="start of the file names of the theme")
    p.add_argument("--threshold", type=float, default=THRESHOLD, help="lowest confidence accepted for a word (0.25)")
    a = p.parse_args(argv)
    if a.theme is None and (a.words or a.prefix):
        raise SystemExit("give the theme a name: atelier theme_sheets NAME --words ... (or --prefix ...)")
    if a.theme and not (a.words or a.prefix) and a.theme not in THEMES:
        raise SystemExit(f"unknown theme: {a.theme}. Known themes: {', '.join(THEMES)}; or define your own with --words or --prefix")
    records = contact.read_index()
    scores = contact.read_json("subject_sharpness.json", hint="run `atelier contact_sheets` (or `atelier index`), which measures the sharpness")
    if a.words or a.prefix:
        themes = {a.theme: dict(words=a.words, prefix=a.prefix)}
    else:
        themes = {n: t for n, t in THEMES.items() if a.theme in (None, n)}
    written = [f for name, t in themes.items() for f in write_theme(choose(records, threshold=a.threshold, **t), name, scores)]
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
