"""The true time of every photo: several cameras, each with its own clock, put back on the local time of the trip.

    atelier chronology [--night 5]

The photos of a trip come from several cameras. One stayed on the time of home, another was never set and dates its
photos years back, a phone names its files by the time instead of recording it. A film told in the order of the
journey needs the true local time of each photo: this tool writes it.

Reads work/index.jsonl (`atelier index`: "f" the file, "date" the recorded date `YYYY:MM:DD HH:MM:SS`, "camera" the
model) and, if it exists, `clocks.json` at the root of the film folder, one entry per camera model to correct:

    {"CAMERA X": {"hours": -8},                                  this clock was 8 hours ahead of local time
     "CAMERA Y": {"showed": "2011-01-01", "was": "2024-06-10"},  a clock never set: what it showed on a known day
     "CAMERA Z": {"showed": "2011-01-01", "was": "2024-06-10", "hours": -8}}   both

A photo without a recorded date takes the time written in its file name (`…20240612_021949…`), if any, with the
correction of its camera. Writes work/chronology.json: {photo name without extension: "YYYY-MM-DD HH:MM"}, and
prints how many photos each camera gave and how many have no time at all.

In a montage:

    from atelier.sorting import chronology
    TIMES = chronology.read()                          # {} if the tool was never run
    day, night = chronology.evening(TIMES["P1010272"])  # the date, and True for a photo taken before 5 in the morning:
                                                        # it belongs to the evening of the day before
    chronology.shot_day(shot, TIMES)                    # (date, night) of the first photo a shot names, or None

    true_time(date, camera, name, clocks)   one photo -> datetime or None
    true_times(records, clocks)             the records of the index -> {name: "YYYY-MM-DD HH:MM"}
    evening(text, until=5)                  (datetime.date, bool)
    names_in(view)                          every text found in the settings of a view (photo names among them)
    shot_day(shot, times, until=5)          see above

The library functions need no film; `read` and the tool read the current one.
"""

import argparse
import collections
import datetime
import json
import os
import re
import sys

STAMP = re.compile(r"(20\d{6})_(\d{6})")  # a date and a time in a file name
FORMAT = "%Y-%m-%d %H:%M"


def recorded(date):
    """Return the datetime of a date recorded by a camera (`YYYY:MM:DD HH:MM:SS`), or None."""
    try:
        return datetime.datetime.strptime(date[:19], "%Y:%m:%d %H:%M:%S")
    except (TypeError, ValueError):
        return None


def in_name(name):
    """Return the datetime written in a file name (`…YYYYMMDD_HHMMSS…`), or None."""
    m = STAMP.search(name or "")
    try:
        return datetime.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S") if m else None
    except ValueError:
        return None


def true_time(date, camera, name="", clocks=None):
    """Return the true local time of a photo: its recorded `date` (or the time in its `name`), corrected for its `camera`."""
    t = recorded(date) or in_name(name)
    if t is None:
        return None
    c = (clocks or {}).get(camera) or {}
    if "showed" in c:
        t += datetime.date.fromisoformat(c["was"]) - datetime.date.fromisoformat(c["showed"])
    return t + datetime.timedelta(hours=c.get("hours", 0))


def true_times(records, clocks=None):
    """Return {photo name without extension: "YYYY-MM-DD HH:MM"} for the records of the index that have a time."""
    out = {}
    for r in records:
        name = os.path.splitext(r["f"])[0]
        t = true_time(r.get("date"), r.get("camera"), name, clocks)
        if t is not None:
            out[name] = t.strftime(FORMAT)
    return out


def evening(text, until=5):
    """Return (date, night) of a time "YYYY-MM-DD HH:MM": before `until` o'clock, the date of the day before and True."""
    t = datetime.datetime.strptime(text, FORMAT)
    return ((t - datetime.timedelta(days=1)).date(), True) if t.hour < until else (t.date(), False)


def names_in(view, depth=0):
    """Return every text found in the settings of a view, in order: its attributes, and the lists and views they hold."""
    out = []
    values = vars(view).values() if hasattr(view, "__dict__") else view if isinstance(view, (list, tuple)) else view.values() if isinstance(view, dict) else ()
    for x in values:
        if isinstance(x, str):
            out.append(x)
        elif depth < 4 and (isinstance(x, (list, tuple, dict)) or hasattr(x, "__dict__")) and not callable(x):
            out += names_in(x, depth + 1)
    return out


def shot_day(shot, times, until=5):
    """Return (date, night) of the first photo named by the view of `shot` that has a time in `times`, or None."""
    for n in names_in(shot.view):
        if n in times:
            return evening(times[n], until)
    return None


def read():
    """Return the times written by the tool for the current film: {name: "YYYY-MM-DD HH:MM"}, {} if there are none."""
    from atelier import project

    f = project.D + "/work/chronology.json"
    return json.load(open(f)) if os.path.exists(f) else {}


def main(argv=None):
    from atelier import project

    p = argparse.ArgumentParser(prog="atelier chronology", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--night", type=int, default=5, help="photos taken before this hour count for the evening before (only for the summary printed)")
    a = p.parse_args(argv)
    D = project.D
    if not os.path.exists(D + "/work/index.jsonl"):
        raise SystemExit("no index of the photos: run `atelier index` first")
    records = [json.loads(line) for line in open(D + "/work/index.jsonl") if line.strip()]
    clocks = json.load(open(D + "/clocks.json")) if os.path.exists(D + "/clocks.json") else {}
    unknown = sorted(set(clocks) - {r.get("camera") for r in records})
    if unknown:
        print("clocks.json names cameras that took no photo:", ", ".join(unknown))
    times = true_times(records, clocks)
    with open(D + "/work/chronology.json", "w") as f:
        json.dump(times, f, indent=0, sort_keys=True)
    by_camera = collections.Counter(r.get("camera") or "(no camera)" for r in records)
    for camera, n in sorted(by_camera.items()):
        c = clocks.get(camera)
        print(f"  {camera:28s} {n:5d} photos" + (f"  corrected: {json.dumps(c)}" if c else ""))
    days = collections.Counter(str(evening(t, a.night)[0]) for t in times.values())
    print(
        f"{len(times)} photos with a time over {len(days)} days ({min(days, default='-')} to {max(days, default='-')}), {len(records) - len(times)} without -> work/chronology.json"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
