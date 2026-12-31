"""tiger_texture.py: the face of the baby tiger (home-made drawing, generic), in the same hand as the two figurines.
K pixels per stud; a 360-degree strip, the front in the centre.

Usage:
    python tiger_texture.py
The images are written to data/bricks/tex/.
"""

import math, os
from PIL import Image, ImageDraw, ImageFilter
from figurine_textures import O, K, STROKE

GOLD, CR, NO = (250, 138, 28), (255, 246, 228), (38, 24, 22)
E = 2
W, H = 2680 * E, 640 * E
k = K * E


def face(ex):
    im = Image.new("RGB", (W, H), GOLD)
    X = lambda y: W / 2 + y * k
    Z = lambda z: H - z * k
    d = ImageDraw.Draw(im)
    for s in (-1, 1):
        d.ellipse([X(s * 0.46 - 0.80), Z(1.62), X(s * 0.46 + 0.80), Z(0.28)], fill=CR)
        d.ellipse([X(s * 0.86 - 0.40), Z(3.02), X(s * 0.86 + 0.40), Z(2.42)], fill=CR)
    j = Image.new("RGBA", (W, H), (255, 110, 100, 0))
    q = ImageDraw.Draw(j)
    [q.ellipse([X(s * 1.62) - 0.36 * k, Z(1.42) - 0.22 * k, X(s * 1.62) + 0.36 * k, Z(1.42) + 0.22 * k], fill=(255, 96, 96, 190)) for s in (-1, 1)]
    im = Image.alpha_composite(im.convert("RGBA"), j.filter(ImageFilter.GaussianBlur(0.08 * k))).convert("RGB")
    d = ImageDraw.Draw(im)

    def teardrop(x, z, dx, dz, w):  # stripe: wide at the edge, pointed towards the face
        for i in range(60):
            u = i / 59
            r = w * (1 - u) ** 0.7 * k + 2
            a, b = X(x + dx * u), Z(z + dz * u)
            d.ellipse([a - r, b - r, a + r, b + r], fill=NO)

    for x, l in ((0, 0.95), (-0.46, 0.62), (0.46, 0.62)):
        teardrop(x, 3.75, 0, -l, 0.15)
    for s in (-1, 1):
        [teardrop(s * 3.1, z, -s * l, 0.06, 0.17) for z, l in ((2.55, 0.95), (1.95, 0.72), (1.0, 0.80))]
    for c in range(-3, 4):
        X0 = 5.6 + c * 0.8
        [teardrop(s * X0, 3.6, 0, -2.4, 0.16) for s in (-1, 1)]

    def arc(cx, cz, rx, rz, a, b, w, c=STROKE):
        for i in range(61):
            t = math.radians(a + (b - a) * i / 60)
            x, y = X(cx + rx * math.cos(t)), Z(cz + rz * math.sin(t))
            r = w * k / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=c)

    for s in (-1, 1):
        if ex == "wink":
            arc(s * 0.92, 2.02, 0.34, 0.20, 200, 340, 0.11)
        elif ex == "laugh":
            arc(s * 0.92, 1.86, 0.36, 0.34, 15, 165, 0.13)
        else:
            d.ellipse([X(s * 0.92 - 0.37), Z(2.42), X(s * 0.92 + 0.37), Z(1.46)], fill=NO)
            d.ellipse([X(s * 0.92 - 0.24), Z(2.32), X(s * 0.92 + 0.06), Z(1.98)], fill=(255, 255, 255))
            d.ellipse([X(s * 0.92 + 0.08), Z(1.80), X(s * 0.92 + 0.24), Z(1.64)], fill=(255, 255, 255))
    if ex == "laugh":
        d.polygon([(X(0.44 * math.cos(math.radians(a))), Z(0.98 + 0.56 * math.sin(math.radians(a)))) for a in range(180, 361, 4)], fill=(120, 26, 30))
        d.ellipse([X(-0.24), Z(0.76), X(0.24), Z(0.46)], fill=(240, 110, 110))
        [d.polygon([(X(s * 0.30 - 0.09), Z(0.99)), (X(s * 0.30 + 0.09), Z(0.99)), (X(s * 0.30), Z(0.80))], fill=(255, 255, 255)) for s in (-1, 1)]
    [arc(s * 0.24, 1.10, 0.24, 0.22, 180, 360, 0.08) for s in (-1, 1)]
    d.line([X(0), Z(1.30), X(0), Z(1.08)], fill=STROKE, width=int(0.08 * k))
    d.polygon([(X(-0.27), Z(1.52)), (X(0.27), Z(1.52)), (X(0), Z(1.22))], fill=(236, 92, 110))
    d.ellipse([X(-0.29), Z(1.60), X(0.29), Z(1.36)], fill=(236, 92, 110))
    for s in (-1, 1):
        [
            d.ellipse([X(s * x) - 0.045 * k, Z(z) - 0.045 * k, X(s * x) + 0.045 * k, Z(z) + 0.045 * k], fill=(150, 110, 80))
            for x, z in ((0.62, 1.04), (0.82, 1.16), (0.80, 0.90))
        ]
    im.resize((W // E, H // E), Image.LANCZOS).save(f"{O}/v_tigre_{ex}.png")


if __name__ == "__main__":
    [face(e) for e in ("smile", "wink", "laugh")]
