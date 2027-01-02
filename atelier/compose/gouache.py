"""A small cartoon studio: shapes cut in gouache and ink, a line that trembles, a camera that moves through the layers.

For a short hand-drawn gag in the middle of a film of photos. Nothing is an image file: a drawing is a list of
outlines, painted one over the other on a canvas, frame after frame.

    import numpy as np
    from atelier.compose import gouache as g

    INK, SAND, CORAL, SHADE, LIGHT = map(g.colour, ("1a1626", "f0c88c", "f6a06a", "d0624c", "ffcf9f"))

    def drawing(t, width):                         # t in seconds -> a BGR frame
        c = g.Canvas(width, twelfth=int(t * 12))   # the line is redrawn 12 times per second, the moves are smooth
        c.camera(960, 540, 1 + 0.02 * t)
        c.image[:] = SAND
        body = g.curve([(700, 500), (960, 380), (1220, 500), (960, 640)])
        c.figure([c.tremble(body, 1.5)], CORAL, shade=SHADE, light=LIGHT, ink=INK)
        c.stroke(g.curve([(860, 560), (960, 600), (1060, 560)], closed=False), 9, INK)
        return c.finish()

Everything is placed in a world of 1920 x 1080, whatever the width of the frame: a trial at 960 pixels and the final
render in 4K show the same drawing. Colours are arrays (red, green, blue) from 0 to 1.

The canvas
    Canvas(width, twelfth=0, seed=4)   16:9; `twelfth`: the number of the drawing, which changes the tremble
    .camera(x, y, zoom, dx, dy)        where the camera looks; `dx`, `dy`: a shake, in world units
    .layer(depth)                      what follows is at this depth: 1 follows the camera, 0 does not move (the sky)
    .image                             the picture, floats (rows, columns, 3), red first
    .finish(paper=0.016)               the BGR frame, with the grain of the paper
Masks (None when nothing is on screen; every function accepts None)
    .mask(outlines)                    one or several closed outlines, as one soft-edged mask
    .within(m, n), .without(m, n)      what of m is inside n, or outside it
    .crescent(m, dx, dy, blur)         the edge of m on the side (dx, dy): the shadow or the light of a round shape
    .grown(m, r, dx, dy)               m made larger by r: the ink around a figure, thicker on the side (dx, dy)
Paint
    .paint(m, colour, …)               lay a colour through a mask, with the unevenness of gouache (`texture`); a
                                       gradient to `colour2` between the heights `top` and `bottom`; `worn`: gaps in
                                       the ink; `anchor`: the point of the world the texture sticks to
    .shape(outlines, colour, …)        mask and paint in one go -> the mask
    .glow(x, y, r, colour, alpha)      a soft halo
    .stroke(line, width, colour, …)    a brush stroke: `profile` "spindle" (thin ends), "point" (ends in a point), "even"
    .strokes([(line, width), …], …)    many spindle strokes of one colour, laid at once
    .figure(outlines, colour, …)       a character's shape: ink around, flat colour, a shadow on one side, light on the other
    .tremble(outline, amount, key)     the outline redrawn by hand: changes with `twelfth`; `key`: one number per shape
Outlines
    curve(points, closed=True)         a smooth curve through points (`compose/spline.py`)
    oval(x, y, rx, ry, angle)          an ellipse
    limb(a, b, left, right)            an arm, a leg: the outline around the segment a-b, half widths given on each side
    knee(hip, foot, l1, l2)            where the knee is, for a leg of two bones
    whip(points, wave, phase)          a tail: a Bezier curve of four points, with a wave running along it
    keys(t, (time, value), …)          a value, or a point, that goes smoothly from key to key
"""

import functools
import math

import cv2
import numpy as np

from atelier.compose import spline

WORLD = (1920, 1080)
GRAIN = 2048  # side of the textures, in pixels, for a frame 3840 wide


def colour(text):
    """Return the colour written "rrggbb" as (red, green, blue), 0 to 1."""
    text = text.lstrip("#")
    return np.array([int(text[i : i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


# ---------- outlines


def curve(points, closed=True, n=10):
    """Return a smooth curve through `points`, `n` samples between two of them."""
    return spline.catmull_rom(points, n, "closed" if closed else "reflect")


def oval(x, y, rx, ry=None, angle=0.0, n=40):
    """Return an ellipse of half axes rx and ry (a circle without ry), turned by `angle` radians."""
    ry = rx if ry is None else ry
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u, v = rx * np.cos(a), ry * np.sin(a)
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([x + u * c - v * s, y + u * s + v * c], 1)


def normals(line, closed):
    """Return the unit normal at each point of a line."""
    d = np.roll(line, -1, 0) - np.roll(line, 1, 0) if closed else np.gradient(line, axis=0)
    d = d / (np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9)
    return np.stack([-d[:, 1], d[:, 0]], 1)


def limb(a, b, left, right, n=6):
    """Return the outline around the segment from a to b: `left` and `right`, half widths at even steps along it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = np.hypot(*d)
    d = d / length
    side = np.array([-d[1], d[0]])
    axis = a + d * length * np.linspace(0, 1, len(left))[:, None]
    one = axis + side * np.asarray(left, float)[:, None]
    other = axis - side * np.asarray(right, float)[:, None]
    return np.vstack([curve(one, False, n), curve(other, False, n)[::-1]])


def knee(hip, foot, l1, l2):
    """Return the place of the knee of a leg whose bones measure l1 and l2; a foot out of reach straightens the leg."""
    d = np.asarray(foot, float) - hip
    reach = min(np.hypot(*d), (l1 + l2) * 0.9995)
    bend = math.acos(max(-1.0, min(1.0, (l1 * l1 + reach * reach - l2 * l2) / (2 * l1 * reach))))
    a = math.atan2(d[1], d[0]) - bend
    return np.asarray(hip) + l1 * np.array([math.cos(a), math.sin(a)])


def whip(points, n=44, wave=0.0, phase=0.0):
    """Return a tail along the Bezier curve of four `points`, its wave growing towards the tip."""
    a, b, c, d = [np.asarray(q, float) for q in points]
    u = np.linspace(0, 1, 160)[:, None]
    line = spline.resample(a * (1 - u) ** 3 + 3 * b * u * (1 - u) ** 2 + 3 * c * u * u * (1 - u) + d * u**3, n)
    if wave:
        v = np.linspace(0, 1, n)
        line = line + normals(line, False) * (wave * v**0.8 * np.sin(phase - 5.4 * v) * np.minimum(1, v * 4))[:, None]
    return line


def keys(t, *steps):
    """Return the value at `t` of a move given by (time, value) or (time, value, ease), eased between two steps."""
    value = lambda v: np.asarray(v, float) if np.ndim(v) else v
    if t <= steps[0][0]:
        return value(steps[0][1])
    for a, b in zip(steps, steps[1:]):
        if t < b[0]:
            u = (t - a[0]) / (b[0] - a[0])
            k = b[2](u) if len(b) > 2 else u * u * (3 - 2 * u)
            return value(a[1]) * (1 - k) + value(b[1]) * k
    return value(steps[-1][1])


# ---------- textures


def _noise(n, rng, fx=1.0, fy=1.0, slope=1.6, low=2.0, angle=0.0):
    """Return a tile of noise (n x n, mean 0, deviation 1), stretched by fx and fy along `angle`."""
    spectrum = np.fft.fft2(rng.standard_normal((n, n)).astype(np.float32))
    k = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(k, k)
    c, s = math.cos(angle), math.sin(angle)
    u, v = (kx * c + ky * s) * fx, (-kx * s + ky * c) * fy
    g = np.real(np.fft.ifft2(spectrum * (1 / (low + np.hypot(u, v)) ** slope))).astype(np.float32)
    g -= g.mean()
    return g / g.std()


@functools.lru_cache(4)
def textures(width, seed=4):
    """Return the textures of a frame `width` pixels wide: {"gouache", "paper", "ink", "sand"}, tiles that repeat."""
    rng = np.random.default_rng(seed)
    n = GRAIN
    made = {
        "gouache": 0.42 * _noise(n, rng, 0.25, 1.0, 1.25, 14, 0.10) + 0.75 * _noise(n, rng, 1, 1, 1.75, 5),
        "paper": 0.9 * _noise(n, rng, 1, 1, 0.5, 60) + 0.25 * _noise(n, rng, 0.5, 1.0, 0.9, 80, 0.4),
        "ink": 0.6 * _noise(n, rng, 1, 1, 1.0, 60) + 0.6 * _noise(n, rng, 1, 1, 2.0, 5),
        "sand": _noise(n, rng, 0.55, 1, 0.6, 90),
    }
    m = max(256, int(round(n * width / 3840)))
    return {k: np.clip(a if m == n else cv2.resize(a, (m, m), interpolation=cv2.INTER_AREA), -2.6, 2.6) for k, a in made.items()}


def _tile(texture, x, y, w, h):
    """Return the piece (x, y, w, h) of a texture that repeats without end."""
    m = len(texture)
    x, y = x % m, y % m
    if x + w <= m and y + h <= m:
        return texture[y : y + h, x : x + w]
    return texture[np.arange(y, y + h) % m][:, np.arange(x, x + w) % m]


# ---------- the canvas


class Mask:
    """A soft-edged mask: its corner (x, y) on the frame, in pixels, and its opacity `a` (rows, columns)."""

    __slots__ = ("x", "y", "a")

    def __init__(self, x, y, a):
        self.x, self.y, self.a = x, y, a


class Canvas:
    """The sheet on which a drawing is painted: see the module docstring."""

    def __init__(self, width, twelfth=0, seed=4):
        self.W, self.H = width, width * 9 // 16
        self.unit = width / WORLD[0]
        self.twelfth = twelfth
        self.texture = textures(width, seed)
        self.image = np.zeros((self.H, self.W, 3), np.float32)
        self.camera(WORLD[0] / 2, WORLD[1] / 2)

    def camera(self, x, y, zoom=1.0, dx=0.0, dy=0.0):
        self.cx, self.cy, self.zoom, self.dx, self.dy, self.depth = x, y, zoom, dx, dy, 1.0

    def layer(self, depth=1.0):
        self.depth = depth

    def scale(self):
        """Return the pixels per world unit in the current layer."""
        return (1 + (self.zoom - 1) * self.depth) * self.unit

    def project(self, points):
        """Return the pixels of world points, in the current layer."""
        points = np.asarray(points, float)
        k, d = self.scale(), self.depth
        x, y = WORLD[0] / 2, WORLD[1] / 2
        cx, cy = x + (self.cx - x) * d, y + (self.cy - y) * d
        q = np.empty((len(points), 2))
        q[:, 0] = (points[:, 0] - cx) * k + self.W / 2 + self.dx * self.unit * d
        q[:, 1] = (points[:, 1] - cy) * k + self.H / 2 + self.dy * self.unit * d
        return q

    def tremble(self, outline, amount=1.0, key=0, closed=True, step=90.0):
        """Return the outline redrawn by hand: it strays by about `amount` units, differently at each `twelfth`."""
        if amount <= 0:
            return outline
        rng = np.random.default_rng((key * 7919 + self.twelfth * 104729 + 13) % (2**31))
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(outline, axis=0).T))]
        length = max(d[-1], 1.0)
        waves = max(1, round(length / step))
        f = np.zeros(len(outline))
        for m, a in ((1, 0.7), (2, 0.45), (5, 0.25)):
            f += a * np.sin(2 * np.pi * waves * m * d / length + rng.uniform(0, 6.283))
        return outline + normals(outline, closed) * (f * amount)[:, None]

    # ---------- masks

    def mask(self, outlines, margin=0):
        """Return the union of closed outlines as a mask, with `margin` pixels of room around it; None when off screen."""
        if isinstance(outlines, np.ndarray):
            outlines = [outlines]
        shapes = [self.project(q) for q in outlines if len(q) > 2]
        if not shapes:
            return None
        lo = np.min([q.min(0) for q in shapes], 0) - margin - 2
        hi = np.max([q.max(0) for q in shapes], 0) + margin + 3
        x0, y0 = max(0, int(lo[0])), max(0, int(lo[1]))
        x1, y1 = min(self.W, int(hi[0]) + 1), min(self.H, int(hi[1]) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        w, h = x1 - x0, y1 - y0
        k = 4 if w * h < 900000 else 2  # drawn larger, then reduced: that softens the edge
        big = np.zeros((h * k, w * k), np.uint8)
        for q in shapes:
            i = np.clip(np.round(((q - (x0, y0)) * k - 0.5) * 16).astype(np.int32), -(2**24), 2**24)
            cv2.fillPoly(big, [i], 255, cv2.LINE_8 if (k == 4 or len(shapes) > 6) else cv2.LINE_AA, 4)
        return Mask(x0, y0, cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)

    @staticmethod
    def _seen_from(m, n):
        """Return the opacity of n over the area of m."""
        h, w = m.a.shape
        H, W = n.a.shape
        o = np.zeros((h, w), np.float32)
        x0, y0 = max(m.x, n.x), max(m.y, n.y)
        x1, y1 = min(m.x + w, n.x + W), min(m.y + h, n.y + H)
        if x1 > x0 and y1 > y0:
            o[y0 - m.y : y1 - m.y, x0 - m.x : x1 - m.x] = n.a[y0 - n.y : y1 - n.y, x0 - n.x : x1 - n.x]
        return o

    def within(self, m, n):
        return None if m is None or n is None else Mask(m.x, m.y, m.a * self._seen_from(m, n))

    def without(self, m, n):
        return m if m is None or n is None else Mask(m.x, m.y, m.a * (1 - self._seen_from(m, n)))

    def crescent(self, m, dx, dy, blur=0.0):
        """Return the edge of m on the side (dx, dy), as wide as that shift, softened by `blur`."""
        if m is None:
            return None
        k = self.scale()
        size = (m.a.shape[1], m.a.shape[0])
        moved = cv2.warpAffine(m.a, np.float32([[1, 0, -dx * k], [0, 1, -dy * k]]), size, flags=cv2.INTER_LINEAR)
        if blur:
            moved = cv2.GaussianBlur(moved, (0, 0), max(0.3, blur * k))
        return Mask(m.x, m.y, m.a * (1 - moved))

    def grown(self, m, r, dx=0.0, dy=0.0):
        """Return m larger by r all around, and a little more on the side (dx, dy). Give `mask` a margin to grow into."""
        if m is None:
            return None
        k = self.scale()
        R = max(1.0, r * k)
        side = int(math.ceil(R)) * 2 + 1
        y, x = np.mgrid[:side, :side] - side // 2
        a = cv2.dilate(m.a, (np.hypot(x, y) <= R + 0.2).astype(np.uint8))
        if dx or dy:
            a = np.maximum(a, cv2.warpAffine(a, np.float32([[1, 0, dx * k], [0, 1, dy * k]]), (a.shape[1], a.shape[0])))
        return Mask(m.x, m.y, a)

    # ---------- paint

    def paint(self, m, colour, alpha=1.0, texture=0.05, colour2=None, top=0.0, bottom=1.0, worn=0.0, anchor=(0, 0)):
        """Lay `colour` through the mask m: see the module docstring."""
        if m is None or alpha <= 0:
            return
        h, w = m.a.shape
        z = self.image[m.y : m.y + h, m.x : m.x + w]
        c = colour[None, None]
        if colour2 is not None:
            y = self.project([[0.0, top], [0.0, bottom]])[:, 1]
            k = np.clip((np.arange(m.y, m.y + h) - y[0]) / (y[1] - y[0]), 0, 1).astype(np.float32)[:, None, None]
            c = np.broadcast_to(colour * (1 - k) + colour2 * k, (h, w, 3))
        fixed = self.project([[float(anchor[0]), float(anchor[1])]])[0]
        x, y = int(m.x - fixed[0]), int(m.y - fixed[1])
        if texture:
            c = c * (1 + 0.62 * texture * _tile(self.texture["gouache"], x, y, w, h))[..., None]
        a = m.a if alpha == 1 else m.a * alpha
        if worn:
            a = a * (1 - worn * np.clip((_tile(self.texture["ink"], x + 301, y + 77, w, h) - 1.45) * 2.2, 0, 1))
        z += (c - z) * a[..., None]

    def shape(self, outlines, colour, **options):
        """Paint closed outlines with `colour` (options of `paint`) and return their mask."""
        m = self.mask(outlines)
        self.paint(m, colour, **options)
        return m

    def glow(self, x, y, r, colour, alpha=1.0):
        """Add a soft halo of radius r around (x, y)."""
        p = self.project([[x, y]])[0]
        R = r * self.scale()
        x0, y0 = max(0, int(p[0] - R)), max(0, int(p[1] - R))
        x1, y1 = min(self.W, int(p[0] + R)), min(self.H, int(p[1] + R))
        if x1 <= x0 or y1 <= y0:
            return
        Y, X = np.ogrid[y0:y1, x0:x1]
        d = np.sqrt((X - p[0]) ** 2 + (Y - p[1]) ** 2).astype(np.float32) / R
        z = self.image[y0:y1, x0:x1]
        z += (1 - z) * colour * (np.clip(1 - d, 0, 1) ** 2 * alpha)[..., None]

    @staticmethod
    def ribbon(line, widths):
        """Return the outlines of a stroke along `line`: `widths`, one for all or one per point."""
        half = np.broadcast_to(np.asarray(widths, float), (len(line),)) / 2
        n = normals(line, False) * half[:, None]
        a, b = line + n, line - n
        pieces = [np.array([a[i], a[i + 1], b[i + 1], b[i]]) for i in range(len(line) - 1)]
        return pieces + [oval(p[0], p[1], r, n=10) for p, r in zip(line, half) if r > 1.2]

    def stroke(self, line, width, colour, alpha=1.0, profile="spindle", texture=0.04, clip=None):
        """Paint a brush stroke along `line`; `clip`: a mask it stays inside."""
        u = np.linspace(0, 1, len(line))
        if profile == "spindle":
            widths = width * _spindle(u)
        elif profile == "point":
            widths = width * (1 - u) ** 0.7
        elif profile == "even":
            widths = width * np.ones(len(line))
        else:
            raise ValueError(f"profile must be 'spindle', 'point' or 'even', not {profile!r}")
        m = self.mask(self.ribbon(line, widths))
        self.paint(m if clip is None else self.within(m, clip), colour, alpha=alpha, texture=texture)

    def strokes(self, lines, colour, alpha=1.0, clip=None, texture=0.04):
        """Paint many spindle strokes [(line, width), …] of one colour at once: where they cross, nothing darkens."""
        pieces = [q for line, width in lines for q in self.ribbon(line, width * _spindle(np.linspace(0, 1, len(line))))]
        m = self.mask(pieces)
        self.paint(m if clip is None else self.within(m, clip), colour, alpha=alpha, texture=texture)

    def figure(self, outlines, colour, shade=None, light=None, ink=None, thickness=5.0, shade_side=(-15, -10), light_side=(9, 6), texture=0.05, anchor=(0, 0)):
        """Paint the shape of a character and return its mask, ink included.

        `ink`: the colour of the line around it, `thickness` wide; `shade` and `light`: crescents whose width and side
        are given by `shade_side` and `light_side`. `anchor`: a point of the character, so that its texture follows it."""
        drawn = ink is not None and thickness > 0
        m = self.mask(outlines, margin=int(thickness * self.scale() * 1.6) + 3)
        if m is None:
            return None
        around = self.grown(m, thickness, 1.2, 1.6) if drawn else m
        if drawn:
            self.paint(around, ink, texture=0.03, worn=0.25, anchor=anchor)
        self.paint(m, colour, texture=texture, anchor=anchor)
        if shade is not None:
            self.paint(self.crescent(m, *shade_side, 1.2), shade, alpha=0.92, texture=texture, anchor=anchor)
        if light is not None:
            self.paint(self.crescent(m, *light_side, 0.8), light, alpha=0.75, texture=texture, anchor=anchor)
        return around

    def finish(self, paper=0.016):
        """Return the drawing as a BGR frame (uint8), with the grain of the paper."""
        o = self.image
        if paper:
            o = o * (1 + paper * _tile(self.texture["paper"], 0, 0, self.W, self.H))[..., None]
        return np.clip(o[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)


def _spindle(u):
    return np.sin(np.pi * np.clip(u, 0.02, 0.98)) ** 0.6
