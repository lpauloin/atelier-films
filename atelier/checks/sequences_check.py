"""List the 3D sequences of the montage and flag those whose full-size version is missing or incomplete; run it before the 4K.

    atelier sequences_check [MODULE]
    atelier --montage voyage sequences_check        same as: atelier sequences_check voyage

MODULE: name of the montage, without ".py" (by default the one of `atelier --montage`, else story).

A sequence is a folder `visuals/<name>/` of numbered frames (0001.jpg...), rendered for the preview; its
version for the 4K film is `visuals/<name>_4k/`. For each shot that shows one, a line gives the time, the name,
the number of frames, and "full size N", or "!! FULL SIZE N" when the full-size version has fewer frames.
The last line counts the sequences still to render at full size. Writes no file.

Exit code: 1 if a sequence is still to render at full size, 0 otherwise.
"""

import os
import sys

from atelier import project
from atelier.checks import _common
from atelier.media import timeline
from atelier.sheets import contact_sheet

MAX_DEPTH = 5  # how deep to search inside the views, the lists and the objects they hold
FULL_SIZE_SUFFIX = "_4k"


def frame_count(name):
    """Return the number of numbered frames in visuals/<name>/ (0 if the folder does not exist)."""
    folder = f"{project.D}/visuals/{name}"
    return len([f for f in os.listdir(folder) if f[:4].isdigit()]) if os.path.isdir(folder) else 0


def sequences(item, seen=None, depth=0):
    """Return the sequence names (folders of visuals/) found in a view and in everything it holds."""
    seen = set() if seen is None else seen
    if id(item) in seen or depth > MAX_DEPTH:
        return []
    seen.add(id(item))
    if isinstance(item, str):
        return [item] if item and "/" not in item and os.path.isdir(f"{project.D}/visuals/{item}") else []
    if isinstance(item, (list, tuple)):
        content = item
    elif isinstance(item, dict):
        content = item.values()
    elif hasattr(item, "__dict__"):
        content = vars(item).values()
    else:
        content = ()
    return [name for element in content for name in sequences(element, seen, depth + 1)]


def main(argv=None):
    parser = _common.argument_parser("sequences_check", __doc__)
    parser.add_argument("module", nargs="?", help="name of the montage, without .py")
    options = parser.parse_args(argv)
    film = timeline.laid_out_montage(options.module)
    to_render = set()
    for shot in film.shots:
        for name in dict.fromkeys(sequences(shot.view)):
            frames, full_size = frame_count(name), frame_count(name + FULL_SIZE_SUFFIX)
            if full_size < frames:
                to_render.add(name)
            print(contact_sheet.timestamp(shot.t0), name, frames, "frames,", f"full size {full_size}" if full_size >= frames else f"!! FULL SIZE {full_size}")
    print(len(to_render), "sequences to render at full size")
    return 1 if to_render else 0


if __name__ == "__main__":
    sys.exit(main())
