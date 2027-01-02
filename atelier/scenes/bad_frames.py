"""Find the failed 3D frames of a scene (black ground, unreadable file, something missing in one frame) and set them aside to be rendered again.

    atelier bad_frames SCENE [--show] [--folder work/3d]

  SCENE      name of the scene: its rendered frames are <folder>/SCENE/iNNNN.jpg
  --show     only list the suspect frames with their score; move nothing
  --folder   where the scenes are, in the film folder (default: the ROUT variable, else work/3d)

Each frame is compared with its neighbours: a frame much darker than those around it has lost its ground; a frame
that differs from the mean of its two neighbours far more than the frames around do has lost one element (mist,
bus, water); a frame with a black patch where its neighbours are lit was cut short. The failed frames are moved to work/t/black/SCENE_iNNNN.jpg, so that the renderer sees a gap and
renders them again. A renderer that works by chunks of 60 frames resumes at the first gap of a chunk only if the
last frame of the chunk is missing too: that one is moved as well.

Exit code: 1 if frames were moved, 0 if there was nothing to move, or with --show.
"""

import argparse
import glob
import os
import shutil
import sys

import cv2
import numpy as np

from atelier import project

CHUNK = 60  # the renderer works by chunks of 60 frames…
LAST_OF_CHUNK = 58  # … and the last frame it renders in a chunk is number 58 (one frame out of two)
DARKER = 0.6  # a frame under 60 % of the brightness of its neighbours has lost its ground
PATCH = 0.01  # a black patch over more than this part of the frame, lit in its neighbours: the render was cut short
ODD = 2.6  # a frame this many times less like its neighbours than usual has lost something


def frame_number(f):
    """Return the number NNNN of a rendered frame …/iNNNN.jpg."""
    return int(f[-8:-4])


def tiny(file):
    """Return the frame at 96 x 54 (float), or None when it cannot be read."""
    a = cv2.imread(file, cv2.IMREAD_REDUCED_COLOR_8)
    return None if a is None else cv2.resize(a, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def black_patch(files, i, around=3):
    """Tell whether frame `i` is black over a patch where the median of the frames around it is lit."""
    a = tiny(files[i])
    near = [b for b in (tiny(f) for f in files[max(0, i - around) : i] + files[i + 1 : i + 1 + around]) if b is not None]
    if len(near) < 2:
        return False
    return bool(((np.median(near, 0).max(2) > 40) & (a.max(2) < 14)).mean() > PATCH)


def find_failed(files):
    """Return (indices of the failed frames in `files`, score of each frame).

    The score is the difference between a frame and the mean of its two neighbours."""
    # 1. black ground or unreadable file: the lower half far darker than in the neighbouring frames
    L = []
    for f in files:
        a = cv2.imread(f, cv2.IMREAD_COLOR)
        L.append(-1 if a is None else float(cv2.resize(a[a.shape[0] // 2 :], (64, 18), interpolation=cv2.INTER_AREA).mean()))
    L = np.array(L)
    R = []
    for i in range(len(L)):
        v = np.concatenate([L[max(0, i - 7) : i], L[i + 1 : i + 8]])
        m = np.median(v) if len(v) else L[i]
        if L[i] < 0 or L[i] < DARKER * m - 2:
            R.append(i)
        if L[i] >= 0 and i not in R and black_patch(files, i):
            R.append(i)
    # 2. an element that vanishes for a single frame: difference to the mean of the two neighbours, compared with the frames around
    V = [None if L[i] < 0 else cv2.resize(cv2.imread(f), (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32) for i, f in enumerate(files)]
    readable = [v for v in V if v is not None]
    for i in range(len(V)):  # an unreadable frame counts as a copy of the nearest readable one: it must not make its neighbours look odd
        if V[i] is None and readable:
            V[i] = next((V[j] for d in range(1, len(V)) for j in (i - d, i + d) if 0 <= j < len(V) and V[j] is not None), readable[0])
    if not readable:
        return R, np.zeros(len(files))
    E = np.array([0.0] + [np.abs(V[i] - (V[i - 1] + V[i + 1]) / 2).mean() for i in range(1, len(V) - 1)] + [0.0])[: len(V)]
    for i in range(1, len(V) - 1):
        v = np.concatenate([E[max(1, i - 9) : max(1, i - 1)], E[i + 2 : i + 10]])
        m = np.median(v) if len(v) else 0
        if E[i] > ODD * m + 2.5 and E[i] >= max(E[i - 1], E[i + 1]) and i not in R:
            R.append(i)
    return sorted(R), E


def with_chunk_ends(files, R):
    """Return R plus, for each failed frame, the index of the last frame of its chunk of 60 (so that the renderer resumes there)."""
    R = list(R)
    by_number = {os.path.basename(g)[1:5]: g for g in files}
    for i in list(R):
        q = min(frame_number(files[i]) // CHUNK * CHUNK + LAST_OF_CHUNK, frame_number(files[-1]))
        j = files.index(by_number[f"{q:04d}"]) if f"{q:04d}" in by_number else None
        if j is not None and j not in R:
            R.append(j)
    return R


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier bad_frames", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", metavar="SCENE", help="name of the scene")
    p.add_argument("--show", action="store_true", help="only list the suspect frames; move nothing")
    p.add_argument(
        "--folder", default=os.environ.get("ROUT", "work/3d"), help="folder of the scenes, in the film folder (default: the ROUT variable, else work/3d)"
    )
    a = p.parse_args(argv)
    d = os.path.join(project.D, a.folder, a.scene)
    if not os.path.isdir(d):
        raise SystemExit(f"scene not found: {d}\n(rendered frames are expected in <film folder>/{a.folder}/{a.scene}/iNNNN.jpg)")
    G = sorted(glob.glob(f"{d}/i*.*"))
    R, E = find_failed(G)
    if a.show:
        print(a.scene, "suspect frames:", [(G[i][-8:-4], round(float(E[i]), 1)) for i in R])
        return 0
    R = with_chunk_ends(G, R)
    aside = project.D + "/work/t/black"
    os.makedirs(aside, exist_ok=True)
    for i in R:
        shutil.move(G[i], f"{aside}/{a.scene}_{os.path.basename(G[i])}")
    print(a.scene, len(G), "frames, failed:", [G[i][-8:-4] for i in R])
    return 1 if R else 0


if __name__ == "__main__":
    sys.exit(main())
