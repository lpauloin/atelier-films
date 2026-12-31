"""Check the montage before rendering: photos and masks present, video clips long enough, faces fully on screen, durations.

    atelier verify
    atelier --montage voyage verify      a montage other than story.py

No argument. Reads the montage, `originals/`, `work/masks/` and `work/index.jsonl` (the faces found by
`atelier index`); writes no file. Each problem is a line that starts with "!!":

- `missing file`: the photo or the video of a shot is not in originals/;
- `missing mask`: a cutout subject (dark_epic.Hero) has no work/masks/<name>.png (`atelier matte`);
- `video too short`: the clip (dark_epic.Film) ends before its shot does;
- `face cut off`: at the strongest zoom of a full-frame photo of the dark_epic style (FullFrame, Hero), a face leaves
  the visible band; then come its box (x, y, width, height) and the top and bottom of the band, as fractions of the photo;
- music too short: a chapter lasts longer than what is left of its track (this line comes from the engine).

The last line gives the duration of each chapter in seconds, the total, the number of shots and of problems.
Exit code: 1 if there is at least one problem, 0 otherwise. `atelier inspect` completes this check.
"""

import os
import sys

from atelier import project
from atelier.checks import _common
from atelier.media import timeline

SCREEN_RATIO = 1.778  # width / height of the screen (16:9)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".heic")
TINY_FACE = 0.0006  # area, as a fraction of the photo, under which a distant face is ignored
SIDE_MARGIN = 0.002  # how far a face may stick out on the left or right, as a fraction of the photo
HAIR = 0.15  # fraction of the face height to keep above it
ZOOM_OVERSHOOT = 0.022  # dark_epic.FullFrame goes briefly beyond its final zoom: entry momentum and beat punch
SHOT_OVERLAP = 0.5  # seconds computed beyond the duration of a shot, for its transitions (montage.shot_frame)
VIDEO_MARGIN = 0.4  # seconds a video clip has beyond its stated duration (dark_epic.Film)


def single_views(view):
    """Return the views of a shot: those in the cells of a split screen (engine.Split), else the view itself."""
    from atelier.core import engine

    if isinstance(view, engine.Split):
        return [v for cell in view.panels for v in single_views(cell[0])]
    return [view]


def photo_name(name):
    """Return the name without its image extension: this is how originals/ and the index file the photos."""
    return str(name).rsplit(".", 1)[0] if str(name).lower().endswith(IMAGE_EXTENSIONS) else name


def visible_band(cx, cy, zoom, aspect, bands):
    """Return what is seen of a photo framed on (cx, cy): (x0, y0, width, height), as fractions of the photo.

    aspect: width / height of the photo; bands: ratio of the film between its black bands (2.35),
    or 0 / None for a full-screen film.
    """
    width = min(1.0, SCREEN_RATIO / aspect) / zoom
    height = min(1.0, aspect / SCREEN_RATIO) / zoom  # height of the 16:9 window, bands included
    between_bands = height * SCREEN_RATIO / (bands or SCREEN_RATIO)
    band = (height - between_bands) / 2
    x0 = min(max(cx - width / 2, 0), 1 - width)
    y0 = min(max(cy - height / 2, -band), 1 - height + band) + band
    return x0, y0, width, between_bands


def face_is_cut(face, x0, y0, width, height):
    """Return True if the box of a face (x, y, width, height), hair included, leaves the visible band."""
    x, y, w, h = face[:4]
    return x < x0 - SIDE_MARGIN or x + w > x0 + width + SIDE_MARGIN or y - HAIR * h < y0 or y + h > y0 + height


def cut_face(view, name):
    """For a full-frame photo of the dark_epic style, return (box of the first cut face, top of the band, bottom), or None."""
    from atelier.core import engine, photos

    record = photos.IDX.get(name, {})
    faces = record.get("faces") or []
    if not faces:
        return None
    aspect = record["w"] / record["h"]
    cx, cy, max_zoom = photos.framing(name, aspect)
    if view.anchor:
        cx, cy = view.anchor
    zoom = max(1.0, view.z[1] if view.anchor else min(view.z[1] + ZOOM_OVERSHOOT, max_zoom))
    x0, y0, width, height = visible_band(cx, cy, zoom, aspect, engine.BANDS)
    for face in faces:
        if face[2] * face[3] < TINY_FACE:
            continue
        if face_is_cut(face, x0, y0, width, height):
            return face, y0, y0 + height
    return None


def problems(shots):
    """Return the problems of the montage, one text each, in film order."""
    from atelier.core import engine, photos

    dark_epic = sys.modules.get("atelier.themes.dark_epic")  # already loaded if the montage uses it; importing it here would set the engine to that style
    Hero, Film, FullFrame = (dark_epic.Hero, dark_epic.Film, dark_epic.FullFrame) if dark_epic else ((), (), ())
    found = []
    for shot in shots:
        for view in single_views(shot.view):
            name = getattr(view, "n", None)
            if name is None:
                continue
            name = photo_name(name)
            if name not in photos.FILES:
                found.append(f"missing file {name}")
                continue
            if isinstance(view, Hero) and not os.path.exists(f"{project.D}/work/masks/{name}.png"):
                found.append(f"missing mask {name}")
            if isinstance(view, Film):
                if (shot.t1 - shot.t0 + SHOT_OVERLAP) * view.speed > view.duration + VIDEO_MARGIN:
                    found.append(f"video too short {name} {shot.chapter}")
                continue
            if not isinstance(view, (FullFrame, Hero)) or isinstance(shot.view, engine.Split):
                continue
            cut = cut_face(view, name)
            if cut:
                face, top, bottom = cut
                found.append(f"face cut off {name} {shot.chapter} {shot.t0:.0f}s {[round(x, 2) for x in face]} band {round(top, 2)} {round(bottom, 2)}")
    return found


def chapter_durations(shots):
    """Return {chapter: duration in seconds}, in film order."""
    total = {}
    for shot in shots:
        total[shot.chapter] = total.get(shot.chapter, 0) + shot.t1 - shot.t0
    return total


def main(argv=None):
    _common.argument_parser("verify", __doc__).parse_args(argv)
    film = timeline.laid_out_montage()
    found = problems(film.shots)
    for problem in found:
        print("!!", problem)
    count = len(found) + len(film.warnings)
    print(
        {chapter: round(duration) for chapter, duration in chapter_durations(film.shots).items()},
        "TOTAL",
        round(film.duration),
        "s",
        len(film.shots),
        "shots,",
        count,
        "problems",
    )
    return 1 if count else 0


if __name__ == "__main__":
    sys.exit(main())
