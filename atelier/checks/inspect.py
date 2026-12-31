"""Check the pacing of the montage: photos shown twice, same-shape shots in a row, shots too short or too long, music.

    atelier inspect [-p]
    atelier --montage voyage inspect -p      a montage other than story.py

-p, --shots: also list every shot (start, duration, chapter, shape, transition, photos).

Completes `atelier verify`. Reads the montage, writes no file. Prints:

- the number of shots and the duration of the film;
- the photos, and those shown more than once (with the seconds where they appear): a reminder, not a fault;
- `!! more than three "shape" shots in a row`: the shape of a shot is the `form` attribute of its view, else its class;
- `!! N s shot`: a shot shorter than 0.7 s or longer than 9 s;
- for each chapter, where its music starts and ends, in the film and in the track.

With the ivory_cartouche style, each shot is also computed at three moments to collect the faces cut off during the
movement, and the labels shown too briefly or too close to a face. A group photo split into niches reports
the neighbours of each portrait as "cut off": this is expected, look at the image.

Exit code: 1 if there is at least one "!!" line, 0 otherwise.
"""

import sys

from atelier.checks import _common
from atelier.media import timeline

MAX_SAME_SHAPE = 3  # beyond this many same-shape shots in a row, the film repeats itself
SHORTEST_SHOT, LONGEST_SHOT = 0.7, 9  # seconds
PHOTO_ATTRIBUTES = ("n", "ns", "nd", "nr")  # where views keep the names of their photos
TRIAL_MOMENTS = (0.02, 0.5, 0.99)  # fractions of the shot where the ivory_cartouche style is computed to collect its alerts
TRIAL_SIZE = (640, 360)


def ivory_cartouche_style():
    """Return the module of the ivory_cartouche style if the montage uses it, else None."""
    return sys.modules.get("atelier.themes.ivory_cartouche")


def photo_names(view):
    """Return the names of the photos a view shows."""
    ivory_cartouche = ivory_cartouche_style()
    if ivory_cartouche:
        return list(ivory_cartouche.names(view))
    found = []
    for attribute in PHOTO_ATTRIBUTES:
        value = getattr(view, attribute, None)
        if isinstance(value, str):
            found.append(value)
            continue
        try:
            found += [x for x in value or [] if isinstance(x, str)]
        except TypeError:  # neither a name nor a list: a number, for example
            pass
    return found


def shape(shot):
    """Return the shape of a shot: the `form` attribute of its view, else the name of its class."""
    return getattr(shot.view, "form", _common.class_name(shot.view))


def photo_appearances(shots):
    """Return {photo: [seconds where it appears]}, in the order the photos first appear."""
    appearances = {}
    for shot in shots:
        for name in dict.fromkeys(photo_names(shot.view)):
            appearances.setdefault(name, []).append(round(shot.t0))
    return appearances


def pacing_faults(shots):
    """Return the pacing faults, in film order: runs of same-shape shots, shots too short or too long."""
    faults, run = [], 0
    for i, shot in enumerate(shots):
        run = run + 1 if i and shape(shots[i - 1]) == shape(shot) else 1
        duration = shot.t1 - shot.t0
        if run == MAX_SAME_SHAPE + 1:
            faults.append(f'more than three "{shape(shot)}" shots in a row, at {shot.t0:.0f} s')
        if duration < SHORTEST_SHOT or duration > LONGEST_SHOT:
            faults.append(f"{duration:.1f} s shot at {shot.t0:.0f} s ({shape(shot)})")
    return faults


def ivory_cartouche_alerts(shots, ivory_cartouche):
    """Return (cut faces, faulty labels) collected by the ivory_cartouche style, after computing each shot at a small size."""
    for shot in shots:
        duration = shot.t1 - shot.t0 + 0.5
        for fraction in TRIAL_MOMENTS:
            shot.view.image(fraction * duration, duration, *TRIAL_SIZE)
    faces = sorted(ivory_cartouche.ALERTS | getattr(sys.modules.get("atelier.themes.colour_plates"), "ALERTS", set()))
    return faces, ivory_cartouche.labels(shots)


def shot_line(shot):
    """Return one line of the list of shots: start, duration, chapter, shape, transition, photos."""
    transition = _common.transition_name(shot.tr)
    return f"{shot.t0:6.1f} {shot.t1 - shot.t0:4.1f} s {shot.chapter:12s} {shape(shot):10s} {transition:7s} {' '.join(photo_names(shot.view))[:80]}"


def main(argv=None):
    parser = _common.argument_parser("inspect", __doc__)
    parser.add_argument("-p", "--shots", action="store_true", help="also list every shot")
    options = parser.parse_args(argv)
    film = timeline.laid_out_montage()
    shots, problems = film.shots, len(film.warnings)
    print(len(shots), "shots,", f"{int(film.duration // 60)} min {film.duration % 60:.0f} s")

    appearances = photo_appearances(shots)
    repeated = {name: seconds for name, seconds in appearances.items() if len(seconds) > 1}
    print(len(appearances), "photos,", len(repeated), "shown more than once", *[f"\n   {name} at {seconds} s" for name, seconds in repeated.items()])

    faults = pacing_faults(shots)
    for fault in faults:
        print(f"  !! {fault}")
    problems += len(faults)

    ivory_cartouche = ivory_cartouche_style()
    if ivory_cartouche:
        faces, labels = ivory_cartouche_alerts(shots, ivory_cartouche)
        print(len(faces), "faces cut off", *[f"\n  !! {alert}" for alert in faces])
        print(len(labels), "faulty labels", *[f"\n  !! {alert}" for alert in labels])
        problems += len(faces) + len(labels)

    for music, track_start, film_start, duration, *_ in film.sounds:
        print(f"  music {music:10s} film {film_start:6.1f} -> {film_start + duration:6.1f} s ; track {track_start:6.1f} -> {track_start + duration:6.1f} s")
    if options.shots:
        for shot in shots:
            print(shot_line(shot))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
