"""hollows.py: what a 30 m elevation model does not see, dug into the fine relief: a channel between mangroves, a steep crater.

Imported by landscape.py for its "channel" and "pit" keys. Plain numpy, tested outside Blender.

    "channel": {"pts": [[x, y], …], "half_width": m, "level": km [0], "bank_level": km [level + 0.0011], "sea": [a, b]}
        a winding arm of water: its bed 2.2 m below "level", banks held low (the elevation model gives the tops of the trees
        there). "sea": the line y = a + b x beyond which (to the south) the beach goes down into the ocean
    "pit": {"centre": [x, y], "radius": km, "depth": km}
        a crater with steep layered walls and an uneven rim

`noise(n, m, rng, cell)` is the smooth noise of landscape.py.
"""

import numpy as np

CHANNEL_BED = -0.0022  # km, from the level of the water
BANK_WIDTH = 0.014


def dig_channel(q, heights, xs, ys, step, noise):
    """-> the heights with the channel, and the distance of each square to its axis (km, wobbled so that the banks are not parallel lines)."""
    n = len(heights)
    points = np.array(q["pts"], float)
    gx, gy = np.meshgrid(xs, ys)
    distance = np.full(heights.shape, 9.0, np.float32)
    for a, b in zip(points, points[1:]):
        v = b - a
        u = np.clip(((gx - a[0]) * v[0] + (gy - a[1]) * v[1]) / (v @ v), 0, 1)
        distance = np.minimum(distance, np.hypot(gx - a[0] - u * v[0], gy - a[1] - u * v[1]))
    distance += noise(n, n, np.random.default_rng(3), int(0.018 / step)) * 0.006
    half = q["half_width"] / 1000
    level = q.get("level", 0.0)
    w = np.clip((distance - half) / BANK_WIDTH, 0, 1)
    bank = q.get("bank_level", level + 0.0011) + 0.0004 * noise(n, n, np.random.default_rng(5), 9)
    dug = np.minimum(heights, (level + CHANNEL_BED) * (1 - w) + np.minimum(heights, bank) * w)  # never raised: a lake may be deeper
    heights = np.where(distance < 0.5, dug, heights).astype(np.float32)
    if q.get("sea"):
        a, b = q["sea"]
        inland = (gy - (a + b * gx)) / np.hypot(1, b) + 0.006 * noise(n, n, np.random.default_rng(6), 40)
        dry = (inland > 0.012) & (distance > half + BANK_WIDTH) & (inland < 0.5)
        heights = np.where(dry, np.maximum(heights, level + 0.0010), heights)
        heights = np.minimum(heights, level + np.clip(inland * 0.03 + 0.0004, -0.006, 9)).astype(np.float32)
    return heights, distance


def dig_pit(q, heights, xs, ys, step, noise):
    """-> the heights with the crater: an uneven outline, walls in layers, ledges where the slope is steep."""
    n = len(heights)
    gx, gy = np.meshgrid(xs - q["centre"][0], ys - q["centre"][1])
    d = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)
    rng = np.random.default_rng(9)
    wobble = sum(np.sin(angle * k + rng.uniform(0, 6.28)) / k**0.8 for k in range(2, 14)) * 0.10
    rim = q["radius"] * (1 + wobble * 0.55)
    u = np.clip((rim * 1.28 - d) / (rim * 0.42), 0, 1)
    grain = noise(n, n, rng, 7) * 0.6 + noise(n, n, rng, 3) * 0.4
    wall = np.clip(u * (1.0 - u) * 4, 0, 1)
    layers = 0.5 + 0.5 * np.sin((heights + grain * 0.004) * 1000 / 3.4)
    heights = heights - q["depth"] * (u * u * (3 - 2 * u)) + wall * (layers * 0.0035 + grain * 0.003)
    heights = heights.astype(np.float32)
    slope = np.hypot(*np.gradient(heights, step))
    k = np.clip((slope - 0.55) / 0.5, 0, 1)
    ledges = 0.5 + 0.5 * np.sin((heights + grain * 0.006) * 1000 / 5.5)
    return (heights + k * ledges * 0.0028).astype(np.float32)
