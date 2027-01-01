"""style_trial.py: test sheet for the white_page theme (white page, shards of ice, contour lines)"""

import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

W, H = 1920, 1080
SNOW = (243, 246, 248)
INK = (22, 38, 52)
ICE = (88, 170, 200)
AV = "/System/Library/Fonts/Avenir Next Condensed.ttc"


def font(t, i=0):
    return ImageFont.truetype(AV, t, index=i)


def find(name):
    for i in range(12):
        try:
            f = ImageFont.truetype(AV, 20, index=i)
            if f.getname()[1] == name:
                return i
        except Exception:
            break
    return 0


UL, HV, MD = find("Ultra Light"), find("Heavy"), find("Medium")


def open_photo(n):
    return ImageOps.exif_transpose(Image.open(f"originals/{n}.JPG")).convert("RGB")


def cover(im, w, h, cx=0.5, cy=0.5):
    k = max(w / im.width, h / im.height)
    a = im.resize((round(im.width * k) + 1, round(im.height * k) + 1), Image.LANCZOS)
    x = int(min(max(cx * a.width - w / 2, 0), a.width - w))
    y = int(min(max(cy * a.height - h / 2, 0), a.height - h))
    return a.crop((x, y, x + w, y + h))


def relief(seed=3, step=14, strength=34):
    r = np.random.default_rng(seed)
    z = cv2.resize(r.random((9, 16)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    z = cv2.GaussianBlur(z, (0, 0), 40)
    q = (z * step * 3) % 1
    l = (np.abs(q - 0.5) > 0.47).astype(np.float32)
    l = cv2.GaussianBlur(l, (0, 0), 0.8)
    a = np.full((H, W, 3), SNOW, np.float32)
    a -= l[..., None] * strength * np.array([1.5, 1, 0.8])
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def spaced_text(d, xy, t, f, e, fill):  # text with spaced letters
    x, y = xy
    for c in t:
        d.text((x, y), c, font=f, fill=fill)
        x += d.textlength(c, font=f) + e
    return x


def text_width(t, f, e):
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    return sum(d.textlength(c, font=f) + e for c in t) - e


def cutout(n, h):
    im = open_photo(n)
    m = Image.open(f"work/masks/{n}.png").convert("L").resize(im.size)
    b = m.getbbox()
    im.putalpha(m)
    im = im.crop(b)
    k = h / im.height
    return im.resize((round(im.width * k), h), Image.LANCZOS)


def lay(F, s, x, y):
    o = Image.new("L", F.size, 0)
    a = s.split()[3]
    e = a.resize((s.width, max(1, s.height // 7)))
    o.paste(e, (x + 10, y + s.height - e.height // 2))
    o = o.filter(ImageFilter.GaussianBlur(14))
    F.paste(Image.new("RGB", F.size, (120, 140, 155)), (0, 0), o.point(lambda v: int(v * 0.55)))
    F.paste(s, (x, y), s)


def title():
    F = relief()
    d = ImageDraw.Draw(F)
    f = font(250, HV)
    t = "SPITZBERG"
    e = 18
    x = 150
    spaced_text(d, (x, 300), t, f, e, INK)
    d.line((x + 6, 590, x + text_width(t, f, e), 590), fill=ICE, width=5)
    spaced_text(d, (x + 6, 620), "78° NORD  ·  ISFJORD  ·  JUILLET 2016", font(46, MD), 7, INK)
    s = cutout("J03n_DSCF7351", 330)
    lay(F, s, W - s.width - 150, H - s.height - 120)
    return F


def landscape():
    F = cover(open_photo("J06_DSCF7509"), W, H, 0.5, 0.45)
    a = np.asarray(F).astype(np.float32) / 255
    a = (a - 0.5) * 1.12 + 0.5
    a[..., 2] *= 1.04
    a[..., 0] *= 0.97
    F = Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(F, "RGBA")
    d.rectangle((0, H - 170, W, H), fill=(243, 246, 248, 235))
    d.polygon([(0, H - 170), (W, H - 170), (W, H - 215), (0, H - 170)], fill=(243, 246, 248, 235))
    spaced_text(d, (110, H - 140), "JOUR 6", font(78, HV), 6, INK)
    d.line((370, H - 96, 430, H - 96), fill=ICE, width=5)
    spaced_text(d, (460, H - 122), "GLACIER DE WAHLENBERG", font(48, UL), 9, INK)
    return F


def shards():
    F = relief(8)
    ns = [("J06_DSCF7481", 0.5, 0.45), ("J08_DSCF7672", 0.45, 0.6), ("J06_DSCF7525", 0.4, 0.5)]
    P = [
        [(70, 70), (690, 70), (560, 1010), (70, 1010)],
        [(730, 70), (1320, 70), (1190, 1010), (600, 1010)],
        [(1360, 70), (1850, 70), (1850, 1010), (1230, 1010)],
    ]
    for (n, cx, cy), p in zip(ns, P):
        xs = [q[0] for q in p]
        x0, x1 = min(xs), max(xs)
        im = cover(open_photo(n), x1 - x0, 940, cx, cy)
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).polygon(p, fill=255)
        c = Image.new("RGB", (W, H))
        c.paste(im, (x0, 70))
        F.paste(c, (0, 0), m)
    return F


def animal_portrait():
    F = relief(5)
    im = cover(open_photo("J06_DSCF7474"), 1180, H, 0.5, 0.5)
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon([(740, 0), (W, 0), (W, H), (900, H)], fill=255)
    c = Image.new("RGB", (W, H))
    c.paste(im, (740, 0))
    F.paste(c, (0, 0), m)
    d = ImageDraw.Draw(F)
    spaced_text(d, (110, 330), "RENNE", font(170, HV), 10, INK)
    spaced_text(d, (116, 520), "DU SVALBARD", font(64, UL), 12, INK)
    d.line((116, 620, 420, 620), fill=ICE, width=5)
    spaced_text(d, (116, 650), "PLUS PETIT, PLUS ROND, PATTES COURTES", font(34, MD), 5, INK)
    return F


if __name__ == "__main__":
    V = [title(), landscape(), shards(), animal_portrait()]
    for i, v in enumerate(V):
        v.save(f"work/style_{i}.jpg", quality=92)
    S = Image.new("RGB", (W * 2 + 30, H * 2 + 30), (20, 20, 20))
    for i, v in enumerate(V):
        S.paste(v, ((i % 2) * (W + 30), (i // 2) * (H + 30)))
    S.resize((2560, int(2560 * S.height / S.width)), Image.LANCZOS).save("Spitsbergen - style trial.jpg", quality=90)
    print("ok")
