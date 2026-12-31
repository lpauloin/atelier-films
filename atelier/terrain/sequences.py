"""Turn rendered 3D frames into a 30 fps image sequence for the film: motion smoothed, film finish.

    atelier sequences NAME FOLDER[:START[:END]] [FPS]

  NAME     name of the image sequence: visuels/suites/NAME/ in the film folder
  FOLDER   folder of the rendered frames, named iNNNN.jpg; START and END keep the frames START <= NNNN < END
  FPS      rate of the rendered frames: 15 (default) = every other frame was rendered, the missing ones are made
           up by motion interpolation; 12 = slower; 30 = every frame was rendered, nothing is made up — required
           when the camera moves more than 60 pixels between two rendered frames

Writes visuels/suites/NAME/00001.jpg … at 30 frames per second, 1920 x 1080, with the film finish of
`atelier film_look`. An existing sequence of the same name is replaced. Needs ffmpeg.

French names (`fabriquer`, `lire`) are kept as aliases for existing montages.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2

from atelier import project
from atelier.image.film_look import pellicule

FILM_FPS = 30
# ffmpeg filter that makes up the missing frames by following the motion (rather than blending neighbours)
INTERPOLATION = f"minterpolate=fps={FILM_FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none,"


def build(nom, ims, ips=15, L=1920, H=1080, folder=None):
    """Write the image sequence `nom` from the images `ims` rendered at `ips` frames per second; return its folder.

    L, H: size of the sequence; folder: the film folder (default: the current film)."""
    if not len(ims):
        raise SystemExit(f"image sequence {nom}: no frame to start from")
    d = os.path.join(folder or project.D, "visuels/suites", nom)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    h, w = ims[0].shape[:2]
    try:
        p = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(ips),
                "-i",
                "-",
                "-vf",
                ("" if ips >= FILM_FPS else INTERPOLATION) + f"scale={L}:{H}:flags=lanczos",
                "-q:v",
                "1",
                d + "/%05d.jpg",
            ],
            stdin=subprocess.PIPE,
        )
    except FileNotFoundError:
        raise SystemExit("ffmpeg is missing: it is needed to make an image sequence (`atelier doctor` lists what is installed)") from None
    try:
        for a in list(ims) + [ims[-1]] * 2:  # the last frame three times: the interpolation needs something after it
            p.stdin.write(a.tobytes())
        p.stdin.close()
    except BrokenPipeError:
        pass
    if p.wait() != 0:
        raise SystemExit(f"image sequence {nom}: ffmpeg failed (its message is above)")

    def finish(q):
        a = cv2.imread(q)
        cv2.imwrite(q, pellicule(a), [cv2.IMWRITE_JPEG_QUALITY, 94])

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(finish, sorted(glob.glob(d + "/*.jpg"))))
    print(f"{nom}: {len(os.listdir(d)) / FILM_FPS:.2f} s of film in {d}", flush=True)
    return d


fabriquer = build


def read_frames(dos, a=0, b=10**9):
    """Return the rendered frames iNNNN.jpg of the folder `dos` with a <= NNNN < b, in order."""
    return [cv2.imread(f) for f in sorted(glob.glob(dos + "/i*.jpg")) if a <= int(f[-8:-4]) < b]


lire = read_frames


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier sequences", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", metavar="NAME", help="name of the image sequence (visuels/suites/NAME)")
    p.add_argument("frames", metavar="FOLDER[:START[:END]]", help="folder of the rendered frames iNNNN.jpg, and the range to keep")
    p.add_argument("fps", metavar="FPS", nargs="?", type=float, default=15, help="rate of the rendered frames (15 by default; 30: nothing is made up)")
    a = p.parse_args(argv)
    q = a.frames.split(":")
    try:
        span = [int(x) for x in q[1:]]
    except ValueError:
        p.error(f"START and END must be frame numbers: {a.frames}")
    if not os.path.isdir(q[0]):
        raise SystemExit(f"folder of rendered frames not found: {os.path.abspath(q[0])}")
    ims = read_frames(q[0], *span)
    if not ims:
        raise SystemExit(f"no frame iNNNN.jpg in {os.path.abspath(q[0])}" + (f" in the range {span}" if span else ""))
    build(a.name, ims, a.fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
