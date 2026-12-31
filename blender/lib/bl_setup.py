"""bl_setup.py: the first lines of a scene script: read the command line after "--", start an empty Cycles scene on the
graphics card.

Imported by the scene scripts after `sys.path.insert(0, <this folder>)`. Each function holds lines that were repeated,
identical, in several scripts. What differs from one scene to the next (bounces, clamps, samples, colour management)
stays in the scene: Cycles settings are per scene.

    script_args()        the arguments after "--"
    frame_range_args()   scenario.json out/ start end W H samples [frame_step]   (terrain, temples, bridge)
    frame_list_args()    scenario.json out/ 0,1,2… W H samples                   (light scenes, lantern field)
    metal_devices(use)   turn on the Metal devices of Cycles chosen by `use`: only_metal, not_cpu or every_device
    cycles_scene(use)    empty scene + Cycles + those devices + GPU -> (scene, Cycles preferences, scene.cycles)
    linker(scene)        the function that links an object to the scene and returns it
"""

import json, os, sys

import bpy


def script_args():
    """The arguments that follow "--" on the Blender command line."""
    return sys.argv[sys.argv.index("--") + 1 :]


def frame_range_args():
    """Read `scenario.json out/ start end W H samples [frame_step]` and create out/.

    Returns (A, S, OUT, I0, I1, W, H, N, FRAME_STEP): the arguments, the scenario, the output folder, the first frame, the
    frame after the last one, the size of the picture, the samples and the frame step (1 when it is not given)."""
    A = sys.argv[sys.argv.index("--") + 1 :]
    S = json.load(open(A[0]))
    OUT = A[1]
    I0, I1, W, H, N = map(int, A[2:7])
    FRAME_STEP = int(A[7]) if len(A) > 7 else 1
    os.makedirs(OUT, exist_ok=True)
    return A, S, OUT, I0, I1, W, H, N, FRAME_STEP


def frame_list_args():
    """Read `scenario.json out/ 0,1,2… W H samples` and create out/.

    Returns (a, S, OUT, IM, W, H, SP): the arguments, the scenario, the output folder, the list of frames to render, the
    size of the picture and the samples."""
    a = sys.argv[sys.argv.index("--") + 1 :]
    S = json.load(open(a[0]))
    OUT = a[1]
    IM = [int(x) for x in a[2].split(",")]
    W, H, SP = map(int, a[3:6])
    os.makedirs(OUT, exist_ok=True)
    return a, S, OUT, IM, W, H, SP


def only_metal(d):
    return d.type == "METAL"


def not_cpu(d):
    return d.type != "CPU"


def every_device(d):
    return True


def metal_devices(use):
    """Choose Metal in the Cycles preferences and turn each device on or off: use(device) -> bool. Returns the preferences."""
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = "METAL"
    pr.get_devices()
    for d in pr.devices:
        d.use = use(d)
    return pr


def cycles_scene(use):
    """Start from an empty file, with Cycles on the graphics card. Returns (scene, Cycles preferences, scene.cycles)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    pr = metal_devices(use)
    cy = sc.cycles
    cy.device = "GPU"
    return sc, pr, cy


def linker(sc):
    """Returns link(o): link the object o to the scene and return it."""

    def link(o):
        sc.collection.objects.link(o)
        return o

    return link
