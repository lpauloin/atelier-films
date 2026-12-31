"""figurine_textures.py: the drawn faces and clothes of the two figurines (generic, no portrait). Face: a 360-degree strip, the
front in the centre.

Usage:
    python figurine_textures.py
The images are written to data/bricks/tex/.
"""

import os, math
from PIL import Image, ImageDraw, ImageFilter

O = os.path.dirname(os.path.abspath(__file__)) + "/../../data/bricks/tex"
os.makedirs(O, exist_ok=True)
SKIN, STROKE = (255, 205, 74), (38, 24, 22)
K = 172  # K pixels per stud
E = 2


def face(who, ex):
    W, H = 2064 * E, 640 * E
    k = K * E
    im = Image.new("RGB", (W, H), SKIN)
    X = lambda y: W / 2 + y * k
    Z = lambda z: H - z * k
    j = Image.new("RGBA", (W, H), (255, 120, 96, 0))
    d = ImageDraw.Draw(j)
    for s in (-1, 1):
        d.ellipse([X(s * 1.12) - 0.34 * k, Z(1.28) - 0.20 * k, X(s * 1.12) + 0.34 * k, Z(1.28) + 0.20 * k], fill=(255, 120, 96, 190 if who == "her" else 120))
    im.paste(Image.alpha_composite(im.convert("RGBA"), j.filter(ImageFilter.GaussianBlur(0.07 * k))).convert("RGB"))
    d = ImageDraw.Draw(im)
    L = lambda w: int(w * k)

    def arc(cx, cz, rx, rz, a, b, w, c=STROKE):  # stroke with round ends
        P = [(X(cx + rx * math.cos(math.radians(a + (b - a) * i / 40))), Z(cz + rz * math.sin(math.radians(a + (b - a) * i / 40)))) for i in range(41)]
        for x, y in P:
            d.ellipse([x - L(w) / 2, y - L(w) / 2, x + L(w) / 2, y + L(w) / 2], fill=c)
        d.line(P, fill=c, width=L(w))

    oe, oz = 0.70, 1.92
    f = ex in ("wink", "kiss")
    for s in (-1, 1):
        if f:
            arc(s * oe, oz + 0.10, 0.27, 0.20, 200, 340, 0.10)
        elif ex == "laugh":
            arc(s * oe, oz - 0.08, 0.28, 0.27, 20, 160, 0.11)
        else:
            r, h = (0.25, 0.33) if ex != "oh" else (0.28, 0.38)
            d.ellipse([X(s * oe - r), Z(oz + h), X(s * oe + r), Z(oz - h)], fill=STROKE)
            d.ellipse([X(s * oe - 0.13), Z(oz + 0.24), X(s * oe + 0.05), Z(oz + 0.06)], fill=(255, 255, 255))
            d.ellipse([X(s * oe + 0.06), Z(oz - 0.08), X(s * oe + 0.15), Z(oz - 0.17)], fill=(255, 255, 255))
        if who == "her" and ex != "laugh":
            for a, l in ((25, 0.2), (55, 0.17)):
                z0 = oz + (0 if f else 0.20)
                d.line(
                    [X(s * (oe + 0.2)), Z(z0), X(s * (oe + 0.2 + l * math.cos(math.radians(a)))), Z(z0 + l * math.sin(math.radians(a)))],
                    fill=STROKE,
                    width=L(0.07),
                )
        up = 0.18 if ex == "oh" else (0.06 if ex == "laugh" else 0)
        br = (92, 58, 30) if who == "him" else STROKE
        arc(s * oe, oz + 0.32 + up, 0.34, 0.30, 55 if s > 0 else 65, 115 if s > 0 else 125, 0.12 if who == "him" else 0.07, br)
    lips = (205, 38, 52) if who == "her" else STROKE
    if ex == "kiss":
        d.ellipse([X(-0.13), Z(1.08), X(0.13), Z(0.80)], fill=(205, 38, 52) if who == "her" else (190, 80, 60))
    elif ex == "oh":
        d.ellipse([X(-0.20), Z(1.12), X(0.20), Z(0.62)], fill=(110, 24, 28))
        d.ellipse([X(-0.13), Z(0.82), X(0.13), Z(0.64)], fill=(232, 96, 96))
    elif ex == "laugh":
        P = [(X(0.62 * math.cos(math.radians(a))), Z(1.16 + 0.60 * math.sin(math.radians(a)))) for a in range(180, 361, 4)]
        d.polygon(P, fill=(110, 24, 28))
        d.polygon([(X(-0.56), Z(1.16)), (X(0.56), Z(1.16)), (X(0.50), Z(1.0)), (X(-0.50), Z(1.0))], fill=(255, 255, 255))
        d.ellipse([X(-0.27), Z(0.84), X(0.27), Z(0.58)], fill=(232, 96, 96))
        arc(0, 1.16, 0.62, 0.60, 180, 360, 0.06, lips)
        d.line([X(-0.62), Z(1.16), X(0.62), Z(1.16)], fill=lips, width=L(0.06))
    else:
        arc(0, 1.30, 0.58, 0.50, 205, 335, 0.10, lips)
    im.resize((W // E, H // E), Image.LANCZOS).save(f"{O}/v_{who}_{ex}.png")


def outfit(name, f, background):
    W, H = 1000, 1000
    im = Image.new("RGB", (W, H), background)
    f(ImageDraw.Draw(im))
    im.save(f"{O}/h_{name}.png")


def suit(d, r=(10, 28, 78)):
    d.polygon([(330, 0), (670, 0), (500, 560)], fill=(250, 250, 250))
    d.polygon([(455, 60), (545, 60), (530, 130), (556, 430), (500, 520), (444, 430), (470, 130)], fill=(93, 180, 242))
    d.polygon([(455, 60), (545, 60), (525, 130), (475, 130)], fill=(60, 140, 220))
    d.polygon([(330, 0), (220, 0), (300, 250), (360, 265), (330, 320), (500, 600), (500, 560)], fill=r)
    d.polygon([(670, 0), (780, 0), (700, 250), (640, 265), (670, 320), (500, 600), (500, 560)], fill=r)
    d.line([500, 600, 500, 1000], fill=r, width=10)
    [d.ellipse([478, y - 22, 522, y + 22], fill=(200, 215, 240)) for y in (680, 830)]
    for a in range(8):
        x, y = 735 + 34 * math.cos(a * math.tau / 8), 330 + 34 * math.sin(a * math.tau / 8)
        d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=(247, 184, 15))
    d.ellipse([713, 308, 757, 352], fill=(110, 66, 24))


def dress(d):
    d.polygon([(250, 0), (750, 0), (690, 130), (600, 230), (500, 270), (400, 230), (310, 130)], fill=SKIN)
    g = (205, 217, 236)
    for i in range(23):
        x = 235 + 24 * i
        y = 285 * max(0, 1 - ((x - 500) / 262) ** 2) ** 0.5
        d.ellipse([x - 17, y - 17, x + 17, y + 17], fill=(255, 255, 255), outline=g, width=5)
    for a in range(5):
        for b_ in range(7):
            x, y = 110 + 130 * b_ + 65 * (a % 2), 390 + 82 * a
            [
                d.ellipse(
                    [
                        x + 19 * math.cos(n * math.tau / 5) - 12,
                        y + 19 * math.sin(n * math.tau / 5) - 12,
                        x + 19 * math.cos(n * math.tau / 5) + 12,
                        y + 19 * math.sin(n * math.tau / 5) + 12,
                    ],
                    outline=g,
                    width=5,
                )
                for n in range(5)
            ]
    d.rectangle([0, 820, 1000, 885], fill=(170, 205, 240))


def aodai(d, gold=(247, 196, 60)):
    d.rectangle([410, 0, 590, 70], fill=gold)
    d.line([500, 70, 640, 190, 760, 330], fill=gold, width=16)
    cx, cy, r = 500, 540, 150
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=gold, width=16)
    [
        d.ellipse(
            [
                cx + 70 * math.cos(a * math.tau / 6) - 42,
                cy + 70 * math.sin(a * math.tau / 6) - 42,
                cx + 70 * math.cos(a * math.tau / 6) + 42,
                cy + 70 * math.sin(a * math.tau / 6) + 42,
            ],
            outline=gold,
            width=10,
        )
        for a in range(6)
    ]
    for x in (130, 870):
        [d.arc([x - 60, y - 40, x + 60, y + 60], 180, 360, fill=gold, width=11) for y in (300, 480, 660, 840)]


def summer(d):
    d.polygon([(380, 0), (620, 0), (500, 260)], fill=SKIN)
    d.polygon([(380, 0), (300, 0), (420, 250), (500, 260)], fill=(205, 226, 250))
    d.polygon([(620, 0), (700, 0), (580, 250), (500, 260)], fill=(205, 226, 250))
    d.line([500, 260, 500, 1000], fill=(180, 208, 240), width=9)
    [d.ellipse([486, y, 514, y + 28], fill=(120, 170, 225)) for y in (400, 560, 720, 880)]


if __name__ == "__main__":
    EX = ("smile", "wink", "laugh", "oh", "kiss")
    [face(q, e) for q in ("her", "him") for e in EX]
    HA = dict(
        suit=(suit, (16, 42, 107)),
        dress=(dress, (250, 250, 252)),
        aodai_red=(aodai, (200, 20, 30)),
        aodai_blue=(aodai, (20, 90, 200)),
        summer=(summer, (245, 249, 254)),
    )
    [outfit(k, *v) for k, v in HA.items()]
    s = Image.new("RGB", (1900, 1040))
    for i, f in enumerate([f"v_{q}_{e}" for q in ("her", "him") for e in EX]):
        s.paste(Image.open(f"{O}/{f}.png").crop((692, 0, 1372, 640)).resize((350, 330)), ((i % 5) * 380, i // 5 * 330))
    for i, f in enumerate(HA):
        s.paste(Image.open(f"{O}/h_{f}.png").resize((360, 360)), (i * 380, 670))
    s.save(O + "/_view.jpg")
