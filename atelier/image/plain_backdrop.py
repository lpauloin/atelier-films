"""Draw a plain night background, without a single line: night-blue sky, warm haze on the horizon, blurred lights far away.

    atelier plain_backdrop [OUTPUT] [--width 2688] [--seed 11]

- OUTPUT: name of the file written in visuals/ (depot.png by default);
- --width W: width of the image in pixels, in 16:9 (2688 by default); the whole drawing follows;
- --seed S: draw of the lights (11 by default); another seed places them differently.

Writes visuals/OUTPUT (in a montage: "V_depot") and a preview work/plain_backdrop.jpg at 1280 x 720.
"""

import argparse
import os
import sys

import cv2
import numpy as np

from atelier import project

WIDTH = 2688  # reference width: the pixel sizes below are given for it
HORIZON = 0.74  # height of the horizon, as a fraction of the image from the top
SKY_TOP, SKY_LOW = (34, 22, 12), (78, 54, 32)  # colours in blue, green, red
HAZE, GROUND = (112, 96, 84), (20, 17, 15)
LIGHTS = [
    (255, 190, 120),
    (250, 205, 150),
    (245, 220, 185),
    (235, 215, 205),
    (215, 205, 200),
    (190, 200, 225),
]  # night blues, cold white, a very pale touch of warmth
ODDS = [0.30, 0.26, 0.20, 0.12, 0.07, 0.05]  # chances of each of these colours
COUNT = 46  # lights far away


def background(width=WIDTH, seed=11):
    """Return the image of the background (BGR, 16:9, uint8); the same at every call for a given seed."""
    W, H = width, width * 9 // 16
    e = W / WIDTH
    r = np.random.default_rng(seed)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    top, low, haze, ground = (np.array(c, np.float32) for c in (SKY_TOP, SKY_LOW, HAZE, GROUND))
    t = np.clip(y / HORIZON, 0, 1)
    c = top * (1 - t) ** 1.2 + low * (1 - (1 - t) ** 1.2)  # sky: from night blue to the blue of the horizon
    g = np.exp(-(((y - HORIZON) / 0.16) ** 2))
    c = c * (1 - g * 0.75) + haze * g * 0.75  # band of haze on the horizon
    s = np.clip((y - HORIZON) / 0.05, 0, 1)
    c = c * (1 - s) + ground * s  # almost black ground below
    a = np.repeat(c[:, None, :], W, 1).astype(np.float32)
    x = np.linspace(-1, 1, W, dtype=np.float32)[None]
    a *= (1 - 0.22 * x**2)[..., None]  # left and right edges darkened
    L = np.zeros((H, W, 3), np.float32)
    for _ in range(COUNT):  # discs just above the horizon, smaller when they are higher (farther)
        px = int(r.uniform(0.02, 0.98) * W)
        py = int((HORIZON - abs(r.normal(0, 0.075)) - 0.012) * H)
        radius = int(r.uniform(5, 24) * (1.5 - (HORIZON - py / H) * 3) * e)
        color = np.array(LIGHTS[r.choice(len(LIGHTS), p=ODDS)], np.float32)
        glow = r.uniform(0.30, 0.85)
        cv2.circle(L, (px, py), max(max(1, int(3 * e)), radius), (color * glow).tolist(), -1, cv2.LINE_AA)
    L = cv2.GaussianBlur(L, (0, 0), 5 * e) * 0.85 + cv2.GaussianBlur(L, (0, 0), 38 * e) * 1.5 + cv2.GaussianBlur(L, (0, 0), 120 * e) * 1.6  # core, halo, glow
    a = 255 - (255 - a) * (1 - np.clip(L, 0, 250) / 255)  # the lights add up as on a screen, without burning
    a += r.normal(0, 1.2, a.shape).astype(np.float32)  # light grain: no banding in the gradients
    return np.clip(a, 0, 255).astype(np.uint8)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier plain_backdrop", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", nargs="?", default="depot.png", metavar="OUTPUT", help="name of the file written in visuals/ (depot.png)")
    p.add_argument("--width", type=int, default=WIDTH, help="width in pixels, 16:9 (2688)")
    p.add_argument("--seed", type=int, default=11, help="draw of the lights (11)")
    a = p.parse_args(argv)
    if a.width < 320:
        raise SystemExit("--width is too small: 320 pixels at least")
    image = background(a.width, a.seed)
    for d in ("visuals", "work"):
        os.makedirs(f"{project.D}/{d}", exist_ok=True)
    try:
        written = cv2.imwrite(f"{project.D}/visuals/{a.output}", image)
    except cv2.error:
        written = False
    if not written:
        raise SystemExit(f"cannot write visuals/{a.output}: the name must end with .png or .jpg")
    cv2.imwrite(project.D + "/work/plain_backdrop.jpg", cv2.resize(image, (1280, 720)))
    print(f"visuals/{a.output}", image.shape[1], "x", image.shape[0], "; preview: work/plain_backdrop.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
