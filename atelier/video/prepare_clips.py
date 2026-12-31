"""Prepare ahead of time every clip of the montage: stabilization, cutout, backdrop.

    atelier prepare_clips                      the clips of the film's montage (story.py)
    atelier --montage draft prepare_clips      those of another montage

A render does this work by itself; running it first lets you do it apart, and look at the images before
rendering. The clips are the shots whose view is a `Clip(Passage(…))` (see clips.py). Writes, for each one, its
images into work/video/<name>_<code>/; what is already done is not redone.
"""

import argparse
import sys
import time

from atelier.media import ffmpeg, timeline


def clips_of(shots):
    """Return the clips (clips.Passage) of the shots whose view is a Clip."""
    from atelier.core.engine import Clip

    return [p.view.p for p in shots if isinstance(p.view, Clip)]


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier prepare_clips", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args(argv)
    ffmpeg.require()
    L = timeline.laid_out_montage(rhythm_first=True).shots
    from atelier.video import clips

    c = clips_of(L)
    t = time.time()
    clips.prepare_all(c)
    print(len(c), "clips prepared in", round(time.time() - t), "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
