"""Patches a film already rendered by `atelier final`: renders a few segments again after a small correction, then assembles the film with the sound already mixed.

    atelier patch A [B] [--name NAME] [--montage MODULE] [--size 3840x2160] [--no-1080p]
    atelier patch --preview T0 T1 FILE.jpg

    atelier patch 12              renders segment 12 again (seconds 48 to 52 of the film)
    atelier patch 12 15           renders segments 12 to 15 again
    atelier patch --preview 48 52 trial.jpg     nine trial images between two moments, before deciding

For a correction that changes no duration: a typo in a title, the framing of a photo, a colour. The segments are
those of `atelier final`: 120 frames, that is 4 seconds; segment n covers seconds 4n to 4n + 4 (`--preview` tells
which segments hold the moments looked at). Every other segment must be there and complete, otherwise it is a job
for `atelier final`.

- `A [B]`: first and last segments to render again (B = A if it is left out);
- `--name NAME`: the name of the files of the film (by default, the name of the film folder);
- `--montage MODULE`: the montage module (by default `story`, or the one given to `atelier --montage`);
- `--size WxH`: the size given to `atelier final`, if it was not 4K;
- `--no-1080p`: do not make the 1080p copy again;
- `--processes N`: views prepared in parallel (3); the segments themselves are rendered one after the other;
- `--segments FOLDER`, `--segment-frames N`: for segments kept elsewhere or of another length. Those of
  `atelier 4k` are 300 frames long: `--segments "work/seg/NAME - 4K" --segment-frames 300`.

Writes the new segments in `work/seg4k`, then `NAME - 4K.mp4` and `NAME - 1080p.mp4` in the film folder. The sound
is not mixed again: it is `sound.m4a`, kept next to the segments. Only the segments rendered here are marked as
current (see the fingerprints of `atelier final`): if the correction also changed other segments, the film assembled
here still shows them as they were, a note says which, and `atelier final` renders them again. Since `atelier final`
itself renders only the segments a correction touches, `atelier patch` is for the cases it cannot see: a cache of
`work/` remade, a segment to force.
"""

import argparse
import os
import sys

from atelier import project
from atelier.render import final


def preview(module, t0, t1, file, segment_frames=final.SEGMENT_FRAMES):
    """nine images of the film between the moments t0 and t1 (seconds), as a 3 x 3 sheet; returns the numbers of the first and last segments involved"""
    import cv2
    import numpy as np

    from atelier.core import montage
    from atelier.sheets import contact_sheet

    shots, _, length = montage.layout(montage.load(module, None))
    if not 0 <= t0 <= t1 < length:
        raise SystemExit(f"moments {t0:g} to {t1:g}: the film goes from 0 to {length:.1f} s")
    montage.prepare(shots, 1280, 720, 4)
    images = [cv2.resize(montage.frame(shots, length, t, 1280, 720), (640, 360)) for t in np.linspace(t0, t1, 9)]
    contact_sheet.write(file, contact_sheet.grid(images, 3))
    return int(t0 * montage.FPS) // segment_frames, int(t1 * montage.FPS) // segment_frames


def patch(a, b, name, module, w=final.WIDTH, h=final.HEIGHT, folder=None, segment_frames=final.SEGMENT_FRAMES, processes=final.PROCESSES, copy_1080p=True):
    """renders segments a to b again, then assembles the film; returns 0 if every file written has the expected number of frames"""
    final.require_tools()
    from atelier.core import montage

    folder = folder or final.segments_folder(w, h)
    shots, _, length = montage.layout(montage.load(module, None))
    frames = round(length * montage.FPS)
    plan = final.segments(frames, w, h, module, folder, segment_frames)
    if not 0 <= a <= b < len(plan):
        raise SystemExit(f"segments {a} to {b}: the film has {len(plan)}, from 0 to {len(plan) - 1}")
    missing = final.incomplete(plan[:a] + plan[b + 1 :])
    if missing:
        which = ", ".join(str(s[0]) for s in missing[:12]) + ("…" if len(missing) > 12 else "")
        raise SystemExit(
            f"{final.plural(len(missing), 'segment')} of {folder} missing or no longer of the right length ({which}): the film was not rendered at this size, "
            "or a duration has changed. It is a job for `atelier final`"
        )

    known = any(os.path.exists(final.marker(s)) for s in plan)  # segments of `atelier final`: each has its fingerprint beside it
    prints = dict(zip((s[0] for s in plan), final.fingerprints(plan, shots, module, w, h))) if known else None
    montage.prepare(shots, w, h, processes)
    for s in plan[a : b + 1]:
        if os.path.exists(final.marker(s)):
            os.remove(final.marker(s))
        montage.segment(s)
        n = final.frame_count(s[8])
        if n != s[2] - s[1]:
            raise SystemExit(f"segment {s[0]} ({s[8]}): {n} frames written instead of {s[2] - s[1]}")
        if known:
            final.mark(s, prints[s[0]])  # only what was rendered here is marked as current
        print(f"segment {s[0]} rendered again: {s[8]}", flush=True)

    sound = folder + "/sound.m4a"
    if not os.path.exists(sound):
        sound = None
        print(f"no sound.m4a in {folder}: silent film")
    film = final.assemble([s[8] for s in plan], folder, final.film_file(name, w, h), sound)
    written = [film]
    if copy_1080p and h > 1080:
        written.append(final.downscale(film, final.film_file(name, 1920, 1080)))
    if known:
        other = [s[0] for s in plan if not final.marked(s, prints[s[0]])]
        if other:
            which = ", ".join(str(n) for n in other[:12]) + ("…" if len(other) > 12 else "")
            print(
                f"note: {final.plural(len(other), 'segment')} not rendered here no longer match the montage ({which}): `atelier final` will render them again"
            )
    return final.report(frames, written)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier patch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("numbers", nargs="*", type=int, metavar="A [B]", help="first and last segments to render again")
    p.add_argument(
        "--preview",
        nargs=3,
        metavar=("T0", "T1", "FILE.jpg"),
        help="nine trial images between two moments (seconds), without rendering anything again",
    )
    p.add_argument("--name", default=project.NAME, help="name of the files of the film (default: the name of the film folder)")
    p.add_argument("--montage", default=project.MONTAGE, help="montage module, without .py")
    p.add_argument("--size", type=final.size, default=(final.WIDTH, final.HEIGHT), metavar="WxH", help="size of the film (3840x2160 by default)")
    p.add_argument("--segments", dest="folder", metavar="FOLDER", help="folder of the segments (default: the one of atelier final)")
    p.add_argument("--segment-frames", type=int, metavar="N", help=f"frames per segment ({final.SEGMENT_FRAMES} by default)")
    p.add_argument("--processes", type=int, default=final.PROCESSES, help=f"views prepared in parallel ({final.PROCESSES})")
    p.add_argument("--no-1080p", action="store_true", help="do not make the 1080p copy again")
    a = p.parse_args(argv)
    module = a.montage.removesuffix(".py")
    segment_frames = a.segment_frames or final.SEGMENT_FRAMES
    if segment_frames < 1:
        p.error("--segment-frames: at least 1")
    if a.preview:
        try:
            t0, t1 = float(a.preview[0]), float(a.preview[1])
        except ValueError:
            p.error("--preview T0 T1 FILE.jpg: T0 and T1 are moments in seconds")
        s0, s1 = preview(module, t0, t1, a.preview[2], segment_frames)
        print(f"{a.preview[2]}: nine images from {t0:g} to {t1:g} s; to render this part again: atelier patch {s0}" + (f" {s1}" if s1 != s0 else ""))
        return 0
    if not 1 <= len(a.numbers) <= 2:
        p.error("give the segment to render again, or the first and the last: atelier patch 12 15")
    folder = os.path.abspath(a.folder) if a.folder else None
    return patch(a.numbers[0], a.numbers[-1], a.name, module, *a.size, folder, segment_frames, a.processes, not a.no_1080p)


if __name__ == "__main__":
    sys.exit(main())
