"""Render a Blender sequence: the camera rushes down a corridor of prints and ends full frame on the last one.

    atelier tunnel NAME FRAMES WIDTH HEIGHT PHOTO_1 PHOTO_2 … PHOTO_LAST

  NAME            name of the sequence
  FRAMES          number of frames to render
  WIDTH HEIGHT    size of the frames, in pixels
  PHOTO_…         names of the photos of the film (as in the montage), in the order of the corridor; the last
                  one is the photo the camera ends on

Run it from the film folder. Writes:
  work/tunnel_NAME/000.jpg …      the prints given to Blender (900 x 600, the last one at the size of the frames)
  visuels/NAME/0001.jpg …         the rendered frames, to show with the view tropique.Sequence(NAME)
Both folders are emptied first. Blender (blender/architecture/print_corridor.py) is started through the queue and its watchdog.
"""

import argparse
import os
import shutil
import subprocess
import sys

import cv2

from atelier import paths, project

PRINT_SIZE = (900, 600)  # pixels: the prints of the corridor
PRINT_SOURCE = 1200  # pixels: width of the photo they are cut from
LAST_SOURCE = 2400  # pixels: smallest width of the last photo, the one that fills the screen
MARGIN = 1.15  # the last photo is read 15 % wider than the frame


def prepare_prints(folder, names, W, H):
    """Write the prints of the corridor in `folder`: each photo framed on its subject; the last one at W x H. Return the files."""
    from atelier.core.photos import framing, photo, view

    files = []
    for i, n in enumerate(names):
        last = i == len(names) - 1
        a = photo(n, max(LAST_SOURCE, int(W * MARGIN)) if last else PRINT_SOURCE)
        cx, cy, _ = framing(n, a.shape[1] / a.shape[0])
        w, h = (W, H) if last else PRINT_SIZE
        files.append(f"{folder}/{i:03d}.jpg")
        cv2.imwrite(files[-1], view(a, w, h, cx, cy, 1.0), [cv2.IMWRITE_JPEG_QUALITY, 93])
    return files


def render(name, frames, W, H, names):
    """Prepare the prints and render the sequence `name` with Blender; return the folder of the rendered frames."""
    tex = f"{project.D}/work/tunnel_{name}"
    out = f"{project.D}/visuels/{name}"
    shutil.rmtree(tex, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(tex)
    os.makedirs(out)
    prepare_prints(tex, names, W, H)
    try:
        r = subprocess.run(
            [*paths.QUEUE, "blender", "-b", "-P", paths.BLENDER + "/architecture/print_corridor.py", "--", tex, out, str(frames), str(W), str(H)],
            stdout=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        raise SystemExit("Blender is missing (`atelier doctor` lists what is installed)") from None
    if r.returncode:
        raise SystemExit(f"Blender stopped with code {r.returncode}; frames already rendered are in {out}")
    print(len(os.listdir(out)), "frames ->", out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier tunnel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", metavar="NAME", help="name of the sequence (visuels/NAME)")
    p.add_argument("frames", metavar="FRAMES", type=int, help="number of frames")
    p.add_argument("width", metavar="WIDTH", type=int, help="width of the frames in pixels")
    p.add_argument("height", metavar="HEIGHT", type=int, help="height of the frames in pixels")
    p.add_argument("photos", metavar="PHOTO", nargs="+", help="photos of the corridor, the last one being the final photo")
    a = p.parse_args(argv)
    if min(a.frames, a.width, a.height) <= 0:
        p.error("FRAMES, WIDTH and HEIGHT must be greater than 0")
    render(a.name, a.frames, a.width, a.height, a.photos)
    return 0


if __name__ == "__main__":
    sys.exit(main())
