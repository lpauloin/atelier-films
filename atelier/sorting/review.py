"""Review the montage without rendering the film: two frames of every shot, or the energy of the music under every shot.

    atelier review plans       every shot at its start and near its end -> work/revue_N.jpg
    atelier review musique     print, for each piece of music, the bar and the energy each shot falls on

("shots" and "music" are accepted for "plans" and "musique".) The montage is the film's own (`story.py`,
or `atelier --montage other review ...`).

- plans: 27 shots per sheet, three per row; on every shot its number, its time, its length, its photo, its
  direction and its entry transition. The frames are computed at 1280 x 720;
- musique: nothing is written. Use it to see whether the strong shots fall on the strong passages; the
  energy (dB) comes from work/rythme.json (`atelier rhythm`).
"""

import argparse
import os
import sys

import cv2
import numpy as np

from atelier import project
from atelier.core import engine, montage
from atelier.media import timeline
from atelier.sheets import contact_sheet
from atelier.sorting import contact

PER_SHEET, COLUMNS = 27, 3
MOMENTS = (0.22, 0.85)  # fractions of the shot's length where it is looked at: after the entry transition, before the exit one


def view_name(shot):
    """Return the name of the photo of the shot, or the kind of its view."""
    return os.path.basename(str(getattr(shot.vue, "n", engine.class_key(shot.vue))))


def shots(L, T):
    """Write the sheets work/revue_N.jpg (start and end of every shot); return the files written."""

    def draw(numbered):
        i, p = numbered
        a, b = (cv2.resize(montage.frame(L, T, p.t0 + (p.t1 - p.t0) * u, 1280, 720), (400, 225), interpolation=cv2.INTER_AREA) for u in MOMENTS)
        text = f"{i} {p.t0:.0f}s {p.t1 - p.t0:.1f}s {view_name(p)[:12]} {getattr(p.vue, 'sens', '')} tr={p.tr}"
        return contact_sheet.banner(np.hstack([a, b]), text, 17, scale=0.42)

    return contact.write_mosaics(list(enumerate(L)), draw, PER_SHEET, COLUMNS, lambda k: f"{project.D}/work/revue_{k}.jpg", 80)


def music(L, S):
    """Print, one piece of music after the other, the bar and the energy under the start of every shot."""
    for m, d0, t0, dur, *_ in S:
        r = montage.R[m]
        bars = np.array(r["mesures"])
        db = r.get("db")
        if not db:
            print(f"\n{m}: no energy measured in work/rythme.json (silent rhythm, no music)")
            continue
        per_4 = [round(float(np.mean(db[i : i + 4]))) for i in range(0, len(db), 4)]
        print(f"\n{m}: used {d0:.1f} -> {d0 + dur:.1f} s out of {r['dur']:.1f} s; energy per 4 bars {per_4}")
        for p in [p for p in L if t0 <= p.t0 < t0 + dur]:
            k = int(np.searchsorted(bars, p.t0 - t0 + d0 + 0.05)) - 1
            print(f"  {p.t0:6.1f}s bar {k:3d} ({db[min(len(db) - 1, max(0, k))]:4} dB) {(p.t1 - p.t0):4.1f}s {str(p.tr):7} {view_name(p)[:14]}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier review", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("plans", "musique", "shots", "music"), help="plans (shots): sheets of frames; musique (music): the energy under every shot")
    a = p.parse_args(argv)
    _, L, S, T, _ = timeline.laid_out_montage()
    if a.what in ("plans", "shots"):
        written = shots(L, T)
        print(f"{len(L)} shots ->", " ".join(os.path.relpath(f, project.D) for f in written))
    else:
        music(L, S)
    return 0


if __name__ == "__main__":
    sys.exit(main())
