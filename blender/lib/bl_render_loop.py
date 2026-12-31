"""bl_render_loop.py: the frame loop that can be resumed, shared by the brick toolbox, the paper studio and the thread
workshop.

A job is cut into slices and may be stopped by the queue watchdog: a frame already on disk is skipped (unless
"--refaire" is on the command line), and each frame is rendered under a temporary name then renamed, so that a file
that exists is always a whole frame.

    for i, f in pending_frames(OUT, I0, I1, ARG):
        ...place everything for frame i...
        render_frame(sc, f, f[:-4] + "_tmp.jpg")
"""

import os

import bpy


def pending_frames(OUT, I0, I1, ARG, step=1):
    """Yield (i, f) for each frame i of range(I0, I1, step) still to render; f = OUT/NNNN.jpg is where it goes."""
    for i in range(I0, I1, step):
        f = f"{OUT}/{i:04d}.jpg"
        if os.path.exists(f) and "--refaire" not in ARG:
            continue
        yield i, f


def render_frame(sc, f, tmp):
    """Render the current frame of the scene to `tmp`, then rename it `f`."""
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    os.replace(tmp, f)
