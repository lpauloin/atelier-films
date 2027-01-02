"""coach_body.py: the shape and the paint of a small coach, in plain numpy (no Blender needed: tests/test_blender_vehicles.py).

Imported by coach.py. A coach of 7.73 x 2.04 x 2.62 m: x points forward (0 = front bumper), y to the left, z up, in metres.

    shell()                 the skin, array (LEVELS, AROUND, 3): at each height, the outline of the body seen from above, a
                            rectangle with round corners. A column of the array stays at the same place of the outline from one
                            height to the next, so that (column, level) is also a place on the paint
    livery(w, h, colours)   the paint unrolled around the skin: (colour, mask), two float arrays (h, w, 4) and (h, w, 3) whose
                            rows go from the roof down. colour: linear r, g, b and alpha (0 = the openings of the wheels);
                            mask: relief, roughness, glass

To dress the coach otherwise, give coach.py two pictures of the same layout ("textures"): see `atlas_position`.
"""

import numpy as np

LENGTH = 7.73
WHEEL_RADIUS = 0.395
AXLES = (-1.20, -5.285)  # x of the front and rear axles
LEVELS, AROUND = 150, 720
WINDOW_TOP = 2.16  # where the sides end and the roof begins to curve

COLOURS = {"upper": (0.80, 0.80, 0.75), "lower": (0.045, 0.145, 0.36), "skirt": (0.125, 0.125, 0.118), "dust": (0.215, 0.150, 0.095)}
BLACK = (0.010, 0.010, 0.011)
CHROME = (0.62, 0.63, 0.64)
GLASS = (0.016, 0.020, 0.022)


def _smooth(a, sigma):
    k = np.exp(-0.5 * (np.arange(-12, 13) / sigma) ** 2)
    return np.convolve(np.pad(a, 12, mode="edge"), k / k.sum(), "valid")


def _through(z, points):
    points = np.array(points, float)
    return np.interp(z, points[:, 0], points[:, 1])


def levels():
    """For each level: height, how far the front and the rear lean in, half width, radius of the front and rear corners."""
    z = np.r_[np.linspace(0.33, WINDOW_TOP, 110), WINDOW_TOP + 0.44 * np.sin(np.linspace(0, np.pi / 2, 41)[1:])]
    front = _through(z, [(0.33, 0.10), (0.40, 0.02), (0.55, 0), (0.74, 0.01), (0.80, 0.06), (1.0, 0.07), (1.30, 0.10), (1.42, 0.15), (2.16, 0.62)])
    rear = _through(z, [(0.33, 0.10), (0.45, 0.0), (0.75, 0.0), (0.80, 0.03), (1.4, 0.05), (2.16, 0.20)])
    half = _through(z, [(0.33, 0.95), (0.42, 0.995), (0.95, 1.02), (1.42, 1.01), (2.16, 0.915)])
    front, rear, half = _smooth(front, 2.5), _smooth(rear, 2.5), _smooth(half, 3)
    t = np.clip((z - WINDOW_TOP) / 0.44, 0, 1)
    inset = 1 - (1 - t**2.5) ** (1 / 2.5)
    roof = z > WINDOW_TOP
    half = np.where(roof, 0.915 * (1 - inset) + 1e-3, half)
    front = np.where(roof, front + inset * 1.05 + 0.06 * t, front)
    rear = np.where(roof, rear + inset * 0.62, rear)
    return z, front, rear, half, np.interp(z, [0.33, 1.3, 2.16, 2.6], [0.34, 0.42, 0.52, 0.7]), np.interp(z, [0.33, 2.16, 2.6], [0.16, 0.24, 0.5])


def outline(front, rear, half, front_radius, rear_radius, n=AROUND):
    """One closed outline, from the middle of the rear, by the left side, the front, the right side; n points shared out in fixed parts."""
    front_radius = min(front_radius, half * 0.98)
    rear_radius = min(rear_radius, half * 0.98)
    x0, x1 = -LENGTH + rear, -front
    side = n // 2
    n_rear, n_rear_corner, n_flank, n_front_corner = side * 4 // 60, side * 6 // 60, side * 36 // 60, side * 8 // 60
    n_front = side - n_rear - n_rear_corner - n_flank - n_front_corner
    a = np.linspace(0, np.pi / 2, n_rear_corner, endpoint=False)
    b = np.linspace(0, np.pi / 2, n_front_corner, endpoint=False)
    left = np.concatenate(
        [
            np.stack([np.full(n_rear, x0), np.linspace(0, half - rear_radius, n_rear, endpoint=False)], 1),
            np.stack([x0 + rear_radius - rear_radius * np.cos(a), half - rear_radius + rear_radius * np.sin(a)], 1),
            np.stack([np.linspace(x0 + rear_radius, x1 - front_radius, n_flank, endpoint=False), np.full(n_flank, half)], 1),
            np.stack([x1 - front_radius + front_radius * np.sin(b), half - front_radius + front_radius * np.cos(b)], 1),
            np.stack([np.full(n_front, x1), np.linspace(half - front_radius, 0, n_front, endpoint=False)], 1),
        ]
    )
    forward = np.clip((left[:, 0] - (x1 - front_radius)) / front_radius, 0, 1)
    left[:, 0] -= 0.10 * forward * (left[:, 1] / half) ** 2  # the front face bulges a little
    right = left[::-1].copy()
    right[:, 1] *= -1
    return np.concatenate([left, np.r_[[[x1, 0.0]], right[:-1]]])


def shell():
    """The skin of the coach: array (LEVELS, AROUND, 3)."""
    z, *shape = levels()
    v = np.zeros((len(z), AROUND, 3), np.float32)
    for i, q in enumerate(zip(*shape)):
        v[i, :, :2] = outline(*q)
        v[i, :, 2] = z[i]
    return v


def atlas_position(w, h):
    """The place on the body of each pixel of the unrolled paint -> x, y, z, u; u goes round: 0 rear, 0.25 left, 0.5 front, 0.75 right."""
    v = shell()
    v = np.concatenate([v, v[:, :1]], 1)
    a = np.linspace(0, AROUND, w)
    b = np.linspace(0, LEVELS - 1, h)[::-1]
    j = np.minimum(a.astype(int), AROUND - 1)
    i = np.minimum(b.astype(int), LEVELS - 2)
    fa = (a - j)[None, :, None]
    fb = (b - i)[:, None, None]
    low = v[i][:, j] * (1 - fa) + v[i][:, j + 1] * fa
    high = v[i + 1][:, j] * (1 - fa) + v[i + 1][:, j + 1] * fa
    p = low * (1 - fb) + high * fb
    return p[..., 0], p[..., 1], p[..., 2], np.broadcast_to(a[None] / AROUND, (h, w))


def rounded_rectangle(a, b, a0, a1, b0, b1, r):
    """Signed distance to a rectangle with round corners (negative inside)."""
    da = np.abs(a - (a0 + a1) / 2) - (a1 - a0) / 2 + r
    db = np.abs(b - (b0 + b1) / 2) - (b1 - b0) / 2 + r
    return np.hypot(np.maximum(da, 0), np.maximum(db, 0)) + np.minimum(np.maximum(da, db), 0) - r


def _patches(rng, w, h, cells_around, cells_up):
    """Soft random patches, mean 0 and deviation 1."""
    n, m = max(2, cells_up), max(2, cells_around)
    g = rng.normal(size=(n + 1, m + 1))
    y, x = np.linspace(0, n - 1e-6, h), np.linspace(0, m - 1e-6, w)
    i, j = y.astype(int), x.astype(int)
    fy, fx = (y - i)[:, None], (x - j)[None]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = (g[i][:, j] * (1 - fx) + g[i][:, j + 1] * fx) * (1 - fy) + (g[i + 1][:, j] * (1 - fx) + g[i + 1][:, j + 1] * fx) * fy
    return (a - a.mean()) / a.std()


class _Paint:
    """The unrolled paint being laid, coat after coat: every coat is a mask 0-1 over the whole picture."""

    def __init__(self, w, h):
        self.colour = np.zeros((h, w, 3), np.float32)
        self.roughness = np.full((h, w), 0.28, np.float32)
        self.glass = np.zeros((h, w), np.float32)
        self.relief = np.full((h, w), 0.5, np.float32)

    def coat(self, mask, colour, roughness=None, glass=None, relief=None):
        k = np.asarray(mask, np.float32)
        rows = np.flatnonzero(k.any(1))
        if not len(rows):
            return
        r = slice(rows[0], rows[-1] + 1)  # most coats cover a narrow band: the rest of the picture is left alone
        k = k[r]
        colour = np.float32(colour)
        colour = colour[r] if colour.ndim == 3 else colour
        self.colour[r] = self.colour[r] * (1 - k[..., None]) + colour * k[..., None]
        for channel, v in ((self.roughness, roughness), (self.glass, glass), (self.relief, relief)):
            if v is not None:
                channel[r] = channel[r] * (1 - k) + v * k


def livery(w=2048, h=1024, colours=None):
    """Two-tone paint, windows with curtains, doors, lamps, bumper, seams of the metal sheets, dust from the road."""
    c = {**COLOURS, **{k: tuple(v) for k, v in (colours or {}).items()}}
    x, y, z, u = atlas_position(w, h)
    s = -x  # distance from the front bumper
    around = np.abs(u - 0.5) * 2  # 0 = middle of the front, 1 = middle of the rear
    front = around < 1 - 44 / 60 - 0.045
    rear = around > 1 - 7 / 60
    left = ~front & ~rear & (u < 0.5)
    right = ~front & ~rear & (u >= 0.5)
    sides = left | right
    edge = max(0.006, 2.6 / h)  # the edge of a coat is never thinner than a pixel

    def inside(d, soft=edge):
        return np.clip(0.5 - d / soft, 0, 1)

    def line(a, half_width=0.005):
        return inside(np.abs(a) - half_width, max(0.004, edge))

    p = _Paint(w, h)
    p.coat(np.ones((h, w)), c["upper"])
    p.coat(inside(z - 1.435 + 0.05 * np.clip(1.6 - s, 0, 1) * ~rear), c["lower"])
    p.coat(inside(z - np.where(front, 0.805, 0.965)), c["skirt"], 0.34)

    def seam(mask):
        p.coat(mask * 0.8, (0.02, 0.02, 0.02), 0.6, None, 0.3)

    for side, places in ((left, (0.72, 1.93, 3.62, 5.9)), (right, (0.72, 1.90, 4.6, 5.9))):
        for a in places:
            seam(line(s - a) * side * inside(z - (2.15 if a < 2 else 1.42), 0.01) * inside(0.45 - z, 0.01))
    seam(line(z - 0.965, 0.004) * sides)

    def window(side, a0, a1, b0, b1, radius=0.06, frame=0.035, curtain=True):
        d = rounded_rectangle(s, z, a0, a1, b0, b1, radius)
        p.coat(inside(d) * side, BLACK, 0.35, 0.2, 0.42)
        pane = inside(d + frame) * side
        seen = np.zeros((h, w, 3), np.float32) + np.float32(GLASS)
        if curtain:  # a curtain at the top and the backs of the seats, guessed behind the smoked glass
            folds = 0.5 + 0.5 * np.sin(s * 95 + np.sin(s * 13) * 2)
            k = inside(b1 - 0.13 - 0.018 * np.sin(s * 48) - z, 0.02)[..., None]
            seen = seen * (1 - k) + np.float32((0.105, 0.088, 0.060)) * (0.45 + 0.75 * folds[..., None]) * k
            k = inside(rounded_rectangle((s - a0 + 0.1) % 0.78, z, 0.10, 0.52, b0 - 0.3, b0 + 0.30, 0.12), 0.05)[..., None] * 0.8
            seen = seen * (1 - k) + np.float32((0.065, 0.012, 0.012)) * k
        p.coat(pane, seen, 0.035, 1, 0.38)

    for side, panes in ((left, [(1.98, 3.58), (3.62, 5.08), (5.12, 6.42), (6.46, 7.22)]), (right, [(2.92, 4.38), (4.42, 5.78), (5.82, 7.22)])):
        p.coat(inside(rounded_rectangle(s, z, panes[0][0] - 0.04, 7.28, 1.435, 2.13, 0.05)) * side, BLACK, 0.35, 0.2, 0.44)
        for a0, a1 in panes:
            window(side, a0, a1, 1.465, 2.10)
            if a1 - a0 > 1:  # two sliding panes
                post = line(s - (a0 + a1) / 2, 0.014) * inside(rounded_rectangle(s, z, a0, a1, 1.48, 2.08, 0.05))
                p.coat(post * side, (0.03, 0.03, 0.03), 0.4, 0, 0.5)
    window(left, 0.80, 1.84, 1.40, 2.08, 0.14, 0.03, False)
    window(right, 0.88, 1.82, 1.42, 2.06, 0.12, 0.03, False)
    # the door of the passengers, on the right
    p.coat(inside(rounded_rectangle(s, z, 1.98, 2.88, 0.42, 2.14, 0.04)) * right, BLACK, 0.35, 0.2, 0.40)
    for a0 in (2.05, 2.45):
        window(right, a0, a0 + 0.36, 0.72, 2.00, 0.04, 0.02, False)
    for a in (2.03, 2.43, 2.83):
        p.coat(line(s - a, 0.010) * right * inside(rounded_rectangle(s, z, 1.98, 2.88, 0.44, 2.0, 0.02)), (0.45, 0.45, 0.45), 0.25)
    # skirt: air vent, door handle, red and white reflectors
    d = rounded_rectangle(s, z, 2.35, 3.0, 0.60, 0.80, 0.03)
    p.coat(inside(d) * left, (0.05, 0.05, 0.05), 0.5, 0, 0.35)
    p.coat(inside(d + 0.015) * left * (np.sin(z * 210) > 0), (0.16, 0.16, 0.15), 0.4, 0, 0.55)
    p.coat(inside(rounded_rectangle(s, z, 1.62, 1.82, 1.03, 1.09, 0.03)) * left, BLACK, 0.3, 0, 0.7)
    for a0 in (2.15, 3.95, 6.3):
        p.coat(inside(rounded_rectangle(s, z, a0, a0 + 0.13, 0.845, 0.870, 0.004)) * sides, (0.55, 0.02, 0.02), 0.2)
        p.coat(inside(rounded_rectangle(s, z, a0 + 0.13, a0 + 0.26, 0.845, 0.870, 0.004)) * sides, (0.75, 0.75, 0.75), 0.2)
    # front: windscreen and wipers, band, grille, headlights, bumper
    frame = inside(rounded_rectangle(y, z, -0.965, 0.965, 1.445, 2.215, 0.20)) * front
    p.coat(frame, BLACK, 0.25, 0.4, 0.42)
    pane = inside(rounded_rectangle(y, z, -0.925, 0.925, 1.485, 2.175, 0.17)) * front
    p.coat(pane, (0.012, 0.016, 0.019), 0.03, 1, 0.38)
    p.coat(pane * inside(2.03 - z, 0.10), (0.030, 0.085, 0.16), 0.03, 1)
    for a in (-1, 1):
        p.coat(line(z - 1.53 - 0.10 * (y * 0.9 + 0.25 * a), 0.010) * inside(np.abs(y - a * 0.28) - 0.36) * frame, (0.006, 0.006, 0.006), 0.6, 0, 0.7)
    band = inside(rounded_rectangle(y, z, -1.1, 1.1, 1.085, 1.285, 0.01)) * front
    p.coat(band, (0.50, 0.49, 0.46), 0.42, 0, 0.58)
    seam(line(y) * band)
    d = rounded_rectangle(y * (1 + 0.9 * np.clip(0.95 - z, 0, 1)), z, -0.47, 0.47, 0.842, 1.050, 0.07)
    p.coat(inside(d) * front, CHROME, 0.12, 0.3, 0.75)
    p.coat(inside(d + 0.022) * front, (0.012, 0.012, 0.012), 0.5, 0, 0.2)
    p.coat(inside(d + 0.026) * front * (np.sin((z - 0.94) * 150) > 0.15), (0.30, 0.30, 0.30), 0.25, 0, 0.6)
    for a in (-1, 1):
        q = y * a
        p.coat(inside(rounded_rectangle(q, z, 0.52, 0.985, 0.83, 1.0, 0.035)) * front, (0.30, 0.33, 0.35), 0.08, 0.6, 0.45)
        p.coat(inside(np.hypot(q - 0.84, z - 0.915) - 0.062) * front, (0.80, 0.82, 0.84), 0.05, 0.5)
        p.coat(inside(np.hypot(q - 0.84, z - 0.915) - 0.03) * front, (0.25, 0.25, 0.25), 0.05)
        p.coat(inside(np.hypot(q - 0.74, z - 0.60) - 0.062) * front, (0.30, 0.33, 0.35), 0.05, 0.7)
    seam(line(z - 0.805) * front)
    # rear: window, door, tail lights, bumper
    p.coat(inside(rounded_rectangle(y, z, -0.78, 0.78, 1.49, 2.08, 0.12)) * rear, BLACK, 0.3, 0.3, 0.42)
    p.coat(inside(rounded_rectangle(y, z, -0.74, 0.74, 1.53, 2.04, 0.10)) * rear, (0.013, 0.017, 0.02), 0.03, 1, 0.38)
    seam(line(rounded_rectangle(y, z, -0.84, 0.84, 0.62, 2.14, 0.10)) * rear)
    behind = (around > 0.80) * (~sides | (s > 7.4))
    for a in (-1, 1):
        p.coat(inside(rounded_rectangle(y * a, z, 0.80, 0.96, 0.95, 1.34, 0.03)) * behind, (0.42, 0.012, 0.010), 0.1, 0.5, 0.6)
        p.coat(inside(rounded_rectangle(y * a, z, 0.80, 0.96, 1.05, 1.14, 0.01)) * behind, (0.62, 0.25, 0.03), 0.1, 0.5, 0.6)
    p.coat(inside(rounded_rectangle(y, z, -0.9, 0.9, 0.42, 0.66, 0.05)) * rear, (0.16, 0.16, 0.155), 0.35, 0, 0.62)
    # the openings of the wheels, with their lip
    alpha = np.ones((h, w), np.float32)
    for axle in AXLES:
        d = np.hypot(x - axle, z - 0.42) - 0.50
        p.coat(inside(np.abs(d - 0.012) - 0.020) * sides, (0.07, 0.07, 0.066), 0.5, 0, 0.7)
        alpha = np.where(sides, alpha * (1 - inside(d)), alpha)
    # the road leaves its dust low down and behind, and streaks on the sides
    rng = np.random.default_rng(3)
    dust = np.clip((0.95 - z) / 0.6, 0, 1) ** 1.5 * (0.55 + 0.25 * _patches(rng, w, h, 60, 30)) + 0.10 * np.clip(_patches(rng, w, h, 24, 14), 0, 2)
    dust += 0.30 * np.clip((s - 6.6) / 1.1, 0, 1) * np.clip((1.6 - z) / 1.2, 0, 1) + 0.05
    dust = np.clip(dust, 0, 0.62) * (1 - 0.55 * p.glass)
    k = np.clip(dust + np.clip(_patches(rng, w, h, 600, 8), 0, 3) * 0.05 * sides, 0, 0.7)
    p.coat(k, c["dust"])
    roughness = np.clip(p.roughness + 0.45 * dust * (1 - 0.5 * p.glass), 0.02, 0.95)
    colour = np.dstack([np.clip(p.colour * (1 + 0.03 * _patches(rng, w, h, 20, 10))[..., None], 0, 1), alpha])
    return colour.astype(np.float32), np.clip(np.dstack([p.relief, roughness, p.glass]), 0, 1).astype(np.float32)
