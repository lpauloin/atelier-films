"""Prepares the animated figures of the sea map (cart, sledge, longship): turns their silhouettes into polygons and describes their skeletons for Blender.

    atelier figures [NAME …] [--output FOLDER]

    atelier figures                 every figure
    atelier figures luge            only one

For each figure, reads the silhouette `data/figures/NAME.png` (black on a white background) and writes, in
`data/figures` or in the folder given by `--output`:
- `vecteurs/NAME.svg`: the silhouette as polygons, to look at it;
- `NAME.json`: the polygons, the bones, the wheel: everything Blender needs.

Nothing is rendered here. Next, for each figure, Blender makes the loop of 36 transparent images that
`sea_chart.SeaMap` puts at the tip of the track (in `NAME/0001.png` … `0036.png`, next to the JSON file); the command is
printed at the end:

    atelier queue blender -b -P blender/maps/figures.py -- data/figures/NAME.json

To add a figure: draw `data/figures/NAME.png`, then describe its bones in `SKELETONS` below. Positions are
fractions of the image (x to the right, y downwards); `bone` makes a bone that swings, `leg` a two-bone leg led by
its foot. `sea_chart.draw_figure` picks the figure from the terrain (see `sea_chart.terrain`).

This module needs neither a film nor the engine: it can be run from anywhere.
"""

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

from atelier import paths

FIGURES_DIR = paths.DATA + "/figures"  # silhouettes, descriptions and animated loops
PI = math.pi
HEIGHT = 900  # height of the silhouette turned into polygons, in pixels (without its margin)
FRAMES = 36  # length of the loop: three seconds at 12 poses per second


def bone(n, a, b, parent=None, sig=0.04, amp=0.0, per=9, ph=0.0, tx=0.0, ty=0.0, pt=36, bend=0.0):
    """a bone named n from point a to point b, which holds the matter closer than `sig` to it (the arguments are the keys of the JSON file)

    It swings by `amp` degrees every `per` frames (phase `ph`, in radians) and slides by (tx, ty) every `pt` frames.
    """
    return dict(n=n, a=a, b=b, parent=parent, sig=sig, amp=amp, per=per, ph=ph, tx=tx, ty=ty, pt=pt, bend=bend)


def leg(name, hip, knee, foot, phase, step=0.07, lift=0.045, period=12, sig=0.026, stance=0.62):
    """a two-bone leg led by its foot (inverse kinematics)

    phase: moment of the cycle (0 to 1) when the foot lands; step: length of a step; lift: how high the foot rises
    (fractions of the image); period: frames per cycle; stance: share of the cycle spent on the ground.
    """
    return [
        bone(name + "_h", hip, knee, sig=sig),
        dict(
            bone(name + "_b", knee, foot, parent=name + "_h", sig=sig * 0.9), ik=dict(phase=phase, step=step, lift=lift, per=period, stance=stance, x0=hip[0])
        ),
    ]


SKELETONS = {
    "cart": dict(  # the cart
        wheel=(0.805, 0.635, 0.236),  # centre (x, y) and radius of the wheel, as fractions of the width, the height, the height
        ground=0.868,  # the ground
        bones=leg("front_leg", (0.128, 0.62), (0.106, 0.74), (0.095, 0.87), 0.0, step=0.050, lift=0.035, sig=0.028)
        + leg("back_leg", (0.150, 0.62), (0.168, 0.74), (0.205, 0.86), 0.5, step=0.050, lift=0.035, sig=0.028)  # the man: two steps per cycle
        + [
            bone("stick", (0.105, 0.50), (0.135, 0.84), sig=0.014, amp=5, per=12, ph=PI),
            bone("torso", (0.14, 0.58), (0.14, 0.22), sig=0.060, amp=1.4, per=6, ph=0.5, ty=0.004, pt=6),
        ]
        + leg("post1", (0.525, 0.60), (0.524, 0.74), (0.500, 0.86), 0.0, step=0.070, lift=0.040)
        + leg("ant1", (0.350, 0.58), (0.345, 0.70), (0.365, 0.83), 0.25, step=0.070, lift=0.050)  # the horse at a walk: hind leg, fore leg of the same side,
        + leg("post2", (0.600, 0.58), (0.622, 0.73), (0.620, 0.86), 0.5, step=0.070, lift=0.040)
        + leg("ant2", (0.392, 0.60), (0.388, 0.73), (0.400, 0.87), 0.75, step=0.070, lift=0.050)  # then the other side, a quarter of a cycle apart
        + [
            bone("neck", (0.330, 0.34), (0.250, 0.38), sig=0.070, amp=2.4, per=6, ph=1.0),
            bone("queue", (0.618, 0.52), (0.635, 0.72), sig=0.026, amp=7, per=18),
        ],
    ),
    "sled": dict(  # the sledge
        ground=0.875,
        bones=leg("p1", (0.150, 0.62), (0.124, 0.74), (0.115, 0.85), 0.0, step=0.050, lift=0.040, period=9, stance=0.5)
        + leg(
            "p2", (0.205, 0.64), (0.202, 0.76), (0.215, 0.88), 0.5, step=0.050, lift=0.040, period=9, stance=0.5
        )  # the reindeer at a trot: diagonal legs land together
        + leg("p3", (0.300, 0.66), (0.306, 0.77), (0.290, 0.87), 0.5, step=0.050, lift=0.032, period=9, stance=0.5)
        + leg("p4", (0.360, 0.65), (0.384, 0.76), (0.385, 0.85), 0.0, step=0.050, lift=0.032, period=9, stance=0.5)
        + leg("p5", (0.420, 0.64), (0.402, 0.75), (0.400, 0.85), 0.25, step=0.050, lift=0.040, period=9, stance=0.5)
        + leg("p6", (0.470, 0.62), (0.492, 0.75), (0.490, 0.86), 0.75, step=0.050, lift=0.032, period=9, stance=0.5)
        + [
            bone("head1", (0.180, 0.46), (0.080, 0.50), sig=0.085, amp=2.2, per=9, ph=0.0),
            bone("head2", (0.290, 0.47), (0.170, 0.52), sig=0.075, amp=2.2, per=9, ph=1.5),
            bone("sled", (0.70, 0.86), (0.70, 0.60), sig=0.16, tx=0.006, pt=18),
            bone("driver", (0.835, 0.70), (0.815, 0.12), parent="sled", sig=0.060, amp=3.2, per=36),
            bone("knees", (0.850, 0.70), (0.850, 0.86), parent="sled", sig=0.030, amp=2.5, per=18, ph=1.0),
            bone("cape", (0.865, 0.33), (0.910, 0.54), parent="driver", sig=0.035, amp=9, per=9),
            bone("renes", (0.78, 0.33), (0.50, 0.50), sig=0.020, amp=0.8, per=9),
        ],
    ),
    "black_longship": dict(  # the longship
        hull=True,  # whatever no bone holds follows the hull
        bones=[
            bone("hull", (0.50, 0.86), (0.50, 0.66), sig=9.0, amp=2.4, per=36, ty=0.010, pt=36),
            bone("sail1", (0.50, 0.24), (0.50, 0.38), parent="hull", sig=0.16, amp=1.5, per=18),
            bone("sail2", (0.50, 0.38), (0.50, 0.52), parent="sail1", sig=0.16, amp=3.0, per=18, ph=-0.9),
            bone("sail3", (0.50, 0.52), (0.50, 0.64), parent="sail2", sig=0.16, amp=4.0, per=18, ph=-1.8),
        ]
        + [
            bone(f"rame{i}", (x, 0.815), (x + 0.030, 0.900), parent="hull", sig=0.020, amp=16, per=18)
            for i, x in enumerate(np.linspace(0.365, 0.785, 10).round(3).tolist())
        ],
    ),
}
SMALLEST_HOLE = {"sled": 2600}  # area, in pixels, under which a hole of the silhouette is filled (900 otherwise)


def silhouette(name, h):
    """the silhouette figures/NAME.png (black on white), cropped, h pixels high plus a 10 % margin: (image, mask); None if the file is missing"""
    p = f"{FIGURES_DIR}/{name}.png"
    if not os.path.exists(p):
        return None
    a = cv2.imread(p)
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    hh0, ww0 = g.shape
    g[int(hh0 * 0.84) :, int(ww0 * 0.88) :] = 255  # without the mark in the corner
    m = cv2.GaussianBlur(((g < 140).astype(np.uint8) * 255), (0, 0), 0.8)  # every dark part; the white lines stay open
    x, y, w, hh = cv2.boundingRect((m > 60).astype(np.uint8))
    pad = int(hh * 0.10)
    a = cv2.copyMakeBorder(a[y : y + hh, x : x + w], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    m = cv2.copyMakeBorder(m[y : y + hh, x : x + w], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    k = h / hh
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return a, cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)


def vectorize(m, smallest_hole=900):
    """mask -> smoothed shapes [[outline, hole, hole…], …], as fractions of the image

    Lines thinner than a hair are removed (they give degenerate polygons); small holes (engraving lines) are filled:
    the silhouette is solid.
    """
    h, w = m.shape
    g = cv2.GaussianBlur(cv2.resize(m, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC), (0, 0), 1.6)
    b = cv2.morphologyEx((g > 128).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cts, hi = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

    def points(c):
        return (cv2.approxPolyDP(c, 0.45, True)[:, 0, :].astype(np.float32) / (w * 2, h * 2)).round(5).tolist()

    F = {}
    for i, c in enumerate(cts):  # the outer outlines
        if hi[0][i][3] == -1 and cv2.contourArea(c) >= 90 and len(c) >= 8:
            F[i] = [points(c)]
    for i, c in enumerate(cts):  # their holes
        p = hi[0][i][3]
        if p in F and cv2.contourArea(c) >= smallest_hole and len(c) >= 8:
            F[p].append(points(c))
    return [[p for p in f if len(p) >= 3] for f in F.values() if len(f[0]) >= 3]


def svg(shapes, w, h):
    """the text of a w x h SVG file that draws these shapes in black"""
    d = " ".join("M" + " L".join(f"{x * w:.1f},{y * h:.1f}" for x, y in p) + " Z" for f in shapes for p in f)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><path fill="#1a1410" fill-rule="evenodd" d="{d}"/></svg>'


def new_wheel(r):
    """the mask of a wheel of radius r pixels: rim, hub, eight spokes"""
    S = int(r * 2.3)
    R = np.zeros((S, S), np.uint8)
    c = S // 2
    cv2.circle(R, (c, c), int(r * 0.93), 255, max(2, int(r * 0.13)), cv2.LINE_AA)
    cv2.circle(R, (c, c), int(r * 0.20), 255, -1, cv2.LINE_AA)
    for i in range(8):
        q = i * PI / 4
        cv2.line(R, (c, c), (int(c + r * 0.9 * math.cos(q)), int(c + r * 0.9 * math.sin(q))), 255, max(1, int(r * 0.075)), cv2.LINE_AA)
    return R


def prepare(name, output):
    """turns the figure `name` into polygons and writes output/NAME.json and output/vecteurs/NAME.svg; returns its description"""
    read = silhouette(name, HEIGHT)
    if read is None:
        raise SystemExit(f"silhouette missing: {FIGURES_DIR}/{name}.png (a black image on a white background)")
    m = read[1]
    h, w = m.shape
    os.makedirs(output + "/vectors", exist_ok=True)

    def write_svg(n, shapes, width, height):
        with open(f"{output}/vectors/{n}.svg", "w") as f:
            f.write(svg(shapes, width, height))
        return shapes

    f = dict(SKELETONS[name])
    f.update(w=w, h=h, output=f"{output}/{name}/", images=FRAMES)
    if "wheel" in f:  # the original wheel is erased (under the body of the cart); a new wheel, in polygons, will turn in its place
        cx, cy, r = f["wheel"][0] * w, f["wheel"][1] * h, f["wheel"][2] * h
        yy, xx = np.mgrid[0:h, 0:w]
        m = m.copy()
        m[(np.hypot(xx - cx, yy - cy) < r * 1.04) & (yy > cy - 0.40 * r)] = 0
        R = new_wheel(r)
        f["wheel"] = dict(cx=cx / w, cy=cy / h, size=R.shape[0] / h, polys=write_svg(name + "_wheel", vectorize(R), *R.shape[::-1]), turns=0.75)
    f["polys"] = write_svg(name, vectorize(m, SMALLEST_HOLE.get(name, 900)), w, h)
    with open(f"{output}/{name}.json", "w") as file:
        json.dump(f, file)
    return f


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier figures", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figures", nargs="*", metavar="NAME", help=f"figures to prepare (all of them by default: {', '.join(SKELETONS)})")
    p.add_argument("--output", metavar="FOLDER", help="where to write the files, and where Blender will render the loops (default: data/figures)")
    a = p.parse_args(argv)
    unknown = [n for n in a.figures if n not in SKELETONS]
    if unknown:
        raise SystemExit(f"unknown figure: {', '.join(unknown)}; described figures: {', '.join(SKELETONS)}")
    output = os.path.abspath(a.output) if a.output else FIGURES_DIR
    for name in a.figures or SKELETONS:
        f = prepare(name, output)
        print(name, f["w"], f["h"], len(f["bones"]), "bones,", len(f["polys"]), "shapes,", sum(len(p) for g in f["polys"] for p in g), "points")
    print(f"written in {output}\nnext, for each figure:\n  atelier queue blender -b -P {paths.BLENDER}/maps/figures.py -- {output}/NAME.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
