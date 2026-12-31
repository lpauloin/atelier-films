"""Score and classify every photo, set duplicates aside, and show the best ones of each chapter of the trip.

    atelier selection [--counter DATED:UNDATED] [--unsure-orientation PREFIX ...]

For each photo: a category (face, people, animal, landscape) and a score from 0 to 1 made of its sharpness
(34 %), the beauty score of the index (30 %), its exposure (14 %) and its subject (22 %: size of the face,
confidence in the animal). Inside a chapter, two photos that look very much alike are duplicates: only the
one with the best score stays.

Chapters: work/chapitres.json if it exists, [["1 The lake", "2024-10-01"], ["2 The track", "2024-10-08"],
["3 The forest", "2024-10-17T11:00"]] (name, start); a photo goes into the last chapter started at its
date. Otherwise, one chapter per shooting day. A photo without a date (or from before the first chapter)
takes the chapter of the dated photo that looks most like it.

- --counter DATED:UNDATED: the undated photos whose name starts with UNDATED get a date from their
  7-digit number, read on those whose name starts with DATED (same camera, two exports);
- --unsure-orientation PREFIX...: sources that do not record which way up the photo was taken; their
  upright photos are flagged ("couchee"), to be checked by eye.

Reads work/index.jsonl and work/vignettes/ (`atelier index`), work/nettete.json (`atelier sharpness`) and,
if they exist, lists of file names written by hand: work/floues.json (blurred: left out),
work/un_peu_floues.json (slightly blurred: score lowered by 0.06), work/favorites.json (score raised by 0.04).
Writes:
- work/selection.json: one record per photo, from the best score to the worst. Keys: f (file), auteur
  (start of the name before "_"), date, ch (chapter number, from 0), cat ("visage" face, "gens" people,
  "animal", "paysage" landscape), note (score), net (sharpness), beau (beauty), visage (face, in % of the
  photo), couchee, floue (blurred), favorite, doublon (duplicate), ch_devine (chapter guessed);
- work/sel_<N>.jpg: the best photos of chapter N (from 1), by category, with their score.
"""

import argparse
import base64
import bisect
import collections
import datetime
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from atelier import project
from atelier.sheets import contact_sheet
from atelier.sorting import contact

ANIMALS = ("animal", "mammal", "lemur", "primate", "reptile", "lizard", "bird", "insect", "chameleon", "cattle", "frog")  # words of the index
PER_CATEGORY = (("visage", 22), ("gens", 22), ("animal", 16), ("paysage", 20))  # number of photos shown per chapter
LIKENESS = 0.90  # above it, two photos of the same chapter are duplicates
COLUMNS, QUALITY = 10, 82
WIDTH, IMAGE_HEIGHT, HEIGHT = 256, 171, 192  # one cell of a sheet
GREEN = (120, 255, 120)  # caption of a favorite photo
FAVORITE_MARK = " *"  # added to the caption of a favorite photo


def exposure(filename):
    """Return (file, exposure from 0 to 1, width / height), read on the thumbnail; (file, 0.5, 1.5) if it is missing.

    Exposure drops with the share of burnt (250 and above) or blocked (below 6) points: 1 if there are none, 0 from one third."""
    a = cv2.imread(f"{project.D}/work/vignettes/{contact.stem(filename)}.jpg", cv2.IMREAD_GRAYSCALE)
    if a is None:
        return filename, 0.5, 1.5
    h = np.bincount(a.ravel(), minlength=256) / a.size
    return filename, float(1 - min(1, 3 * (h[250:].sum() + h[:6].sum()))), a.shape[1] / a.shape[0]


def counter(filename):
    """Return the 7-digit number of the file name (the camera's counter), or None."""
    m = re.search(r"(\d{7})", filename)
    return int(m.group(1)) if m else None


def dates_from_counter(records, dated, undated):
    """Return {file: date} for the undated photos whose name starts with `undated`: the date is read, from the counter, on those starting with `dated`."""
    ref = sorted((counter(x["f"]), contact.shot_date(x).timestamp()) for x in records if x["f"].startswith(dated) and contact.shot_date(x) and counter(x["f"]))
    if not ref:
        print(f"--counter: no dated and numbered photo starts with {dated}; no date is set that way", file=sys.stderr)
        return {}
    numbers, moments = np.array([a for a, b in ref]), np.array([b for a, b in ref])
    return {
        x["f"]: datetime.datetime.fromtimestamp(float(np.interp(counter(x["f"]), numbers, moments)))
        for x in records
        if contact.shot_date(x) is None and x["f"].startswith(undated) and counter(x["f"])
    }


def read_chapters():
    """Return [(name, start)] from work/chapitres.json, sorted by date; None if the file does not exist."""
    c = contact.read_json("chapitres.json", default=[])
    if not c:
        return None
    try:
        return sorted(((str(name), datetime.datetime.fromisoformat(start)) for name, start in c), key=lambda x: x[1])
    except (TypeError, ValueError):
        raise SystemExit('work/chapitres.json: expected [["chapter name", "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM"], ...]') from None


def chapters_by_day(dates):
    """Return [(name, start)]: one chapter per day on which a photo was taken."""
    days = sorted({d.date() for d in dates if d})
    return [(f"day {i + 1} ({j.isoformat()})", datetime.datetime.combine(j, datetime.time.min)) for i, j in enumerate(days)]


def chapter_of(d, chapters):
    """Return the number of the last chapter started at date `d`; None before the first one."""
    k = bisect.bisect_right([start for _, start in chapters], d) - 1
    return k if k >= 0 else None


def feature_prints(records):
    """Return {file: image feature print, of norm 1} for the records that have one (field "fp", from Apple Vision)."""
    V = {x["f"]: np.frombuffer(base64.b64decode(x["fp"]), np.float32) for x in records if x.get("fp")}
    return {f: v / (np.linalg.norm(v) + 1e-9) for f, v in V.items()}


def rate(x, sharpness, exposed, slightly_blurred, favorite):
    """Return (category, score, share of the largest face) of a record of the index."""
    vis = max([b[2] * b[3] for b in x.get("visages") or []] + [0])
    ani = max([p for m, p in x.get("mots") or [] if any(k in m for k in ANIMALS)] + [0])
    people = len(x.get("gens") or [])
    cat = "visage" if vis > 0.012 else "animal" if ani > 0.4 and vis < 0.004 else "gens" if (people or vis > 0) else "paysage"
    nn = min(1.0, sharpness / 10) if cat != "paysage" else max(0.55, min(1.0, sharpness / 8))  # a slightly soft landscape can still be shown
    subject = 0.22 * min(1.0, vis / 0.05) if cat == "visage" else 0.22 * min(1.0, ani) if cat == "animal" else 0.12
    note = 0.34 * nn + 0.30 * (x.get("beau") or 0) + 0.14 * exposed + subject
    if slightly_blurred:
        note -= 0.06
    if favorite:
        note += 0.04
    return cat, note, vis


def analyse(counter_prefixes=None, unsure_orientation=()):
    """Score every photo; return (scored records from the best to the worst, chapter names)."""
    I = [x for x in contact.read_index() if contact.is_jpeg(x["f"])]
    if not I:
        raise SystemExit("the index holds no .jpg photo: put the photos in originaux/ then run `atelier index`")
    N = contact.read_json("nettete.json", hint="run `atelier sharpness` first")
    blurred = set(contact.read_json("floues.json", default=[]))
    slightly_blurred = set(contact.read_json("un_peu_floues.json", default=[]))
    favorites = {(h["f"] if isinstance(h, dict) else h) for h in contact.read_json("favorites.json", default=[])}
    with ProcessPoolExecutor(10) as ex:
        E = {f: (e, ar) for f, e, ar in ex.map(exposure, [x["f"] for x in I], chunksize=60)}
    dates = {x["f"]: contact.shot_date(x) for x in I}
    if counter_prefixes:
        dates.update(dates_from_counter(I, *counter_prefixes))
    chapters = read_chapters() or chapters_by_day(dates.values())
    V = feature_prints(I)
    if len(V) < len(I):
        print(f"{len(I) - len(V)} photos have no feature print in the index: their duplicates are not looked for", file=sys.stderr)
    R = []
    for x in I:
        f, d = x["f"], dates[x["f"]]
        n = N.get(f, 0)
        e, ar = E[f]
        cat, note, vis = rate(x, n, e, f in slightly_blurred, f in favorites)
        R.append(
            dict(
                f=f,
                auteur=f.split("_")[0],
                date=d.isoformat() if d else None,
                ch=chapter_of(d, chapters) if d else None,
                cat=cat,
                note=round(float(note), 3),
                net=round(n, 1),
                beau=x.get("beau") or 0,
                visage=round(vis * 100, 2),
                couchee=bool(ar < 1 and x.get("ori") in (None, 1) and unsure_orientation and f.startswith(tuple(unsure_orientation))),
                floue=f in blurred,
                favorite=f in favorites,
            )
        )
    # no date, or from before the first chapter: chapter of the dated photo that looks most like it
    D = [r for r in R if r["ch"] is not None and r["f"] in V]
    M = np.stack([V[r["f"]] for r in D]) if D else None
    for r in R:
        if r["ch"] is None and M is not None and r["f"] in V:
            r["ch"] = D[int(np.argmax(M @ V[r["f"]]))]["ch"]
            r["ch_devine"] = True
        elif r["ch"] is None:  # nothing to guess from: a last chapter of its own
            r["ch"] = len(chapters)
    names = [name for name, _ in chapters] + ["no chapter"] * any(r["ch"] == len(chapters) for r in R)
    # duplicates: same chapter, very much alike -> the best score is kept
    R.sort(key=lambda r: -r["note"])
    G = collections.defaultdict(list)
    for r in R:
        v = V.get(r["f"])
        r["doublon"] = v is not None and any(float(v @ V[g]) > LIKENESS for g in G[r["ch"]][:400])
        if v is not None and not r["doublon"] and not r["floue"]:
            G[r["ch"]].append(r["f"])
    return R, names


def sheet(L):
    """Return the image of the best photos of a chapter (`L` already sorted by score), by category; None if the list is empty."""
    top = []
    for cat, k in PER_CATEGORY:
        top += [r for r in L if r["cat"] == cat][:k]
    cells = []
    for r in top:
        text = f"{r['note']:.2f} {r['cat'][:3]} {contact.stem(r['f'])[-13:]}" + (FAVORITE_MARK if r["favorite"] else "")
        image = contact_sheet.fitted(contact.thumbnail(r["f"]), WIDTH, IMAGE_HEIGHT, cv2.INTER_LINEAR)
        cells.append(contact_sheet.cell(image, WIDTH, HEIGHT, text, (3, 187), 0.4, GREEN if r["favorite"] else contact_sheet.CAPTION))
    return contact_sheet.grid(cells, COLUMNS) if cells else None


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier selection", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--counter", metavar="DATED:UNDATED", help="name prefixes of the dated and of the undated photos of the same camera")
    p.add_argument("--unsure-orientation", nargs="+", default=[], metavar="PREFIX", help="sources whose upright photos must be checked")
    a = p.parse_args(argv)
    if a.counter and a.counter.count(":") != 1:
        raise SystemExit('--counter expects two name prefixes separated by ":", for example  --counter A7p:A7g')
    R, names = analyse(tuple(a.counter.split(":")) if a.counter else None, a.unsure_orientation)
    contact.write_json("selection.json", R, indent=0)
    print(f"{len(R)} photos; {sum(r['doublon'] for r in R)} duplicates; {sum(r['floue'] for r in R)} blurred")
    for c, name in enumerate(names):
        L = [r for r in R if r["ch"] == c and not r["doublon"] and not r["floue"]]
        print(
            f"{name}: {len(L)} unique photos;", dict(collections.Counter(r["cat"] for r in L)), "; authors", dict(collections.Counter(r["auteur"] for r in L))
        )
        image = sheet(L)
        if image is not None:
            contact_sheet.write(f"{project.D}/work/sel_{c + 1}.jpg", image, QUALITY)
    return 0


if __name__ == "__main__":
    sys.exit(main())
