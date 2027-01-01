"""cloud_models.py: make real cloud volumes (OpenVDB), once and for all; scenes then place and light them.

Usage (inside Blender, for its openvdb module):
    blender -b -P cloud_models.py -- cumulus FOLDER [number]    FOLDER/cumulus_1.vdb … cumulus_5.vdb (width 1, base at z = 0)
    blender -b -P cloud_models.py -- veil FOLDER                FOLDER/veil.vdb (km; vent at 0, 0, 0; x = downwind)

Cumulus: convection bubbles stacked on a flat base, cauliflower surface (cellular noise at four scales), with a cluster
of budding clouds around the main one; five models, each with its own seed. Veil: the plume of a volcano as satellite
photos show it: a column that lies down under the trade wind, widens steadily, with billows that grow with the distance
and a veil that gets thinner and thinner. terrain/landscape.py reads both ("cumulus", "veil"); cloud_field.py merges the
cumulus of a whole scene into two volumes.
"""

import sys, os, math, numpy as np, openvdb as vdb

A = sys.argv[sys.argv.index("--") + 1 :]
O = os.path.abspath(A[1]) if len(A) > 1 else sys.exit("usage: blender -b -P cloud_models.py -- cumulus|veil FOLDER [number]")
os.makedirs(O, exist_ok=True)


def lattice(g, n=64):
    return g.random((n, n, n)).astype(np.float32)


def noise(G, x, y, z):
    """value noise, periodic, smoothly interpolated, at the given coordinates"""
    n = G.shape[0]
    xi, yi, zi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32), np.floor(z).astype(np.int32)
    fx, fy, fz = (x - xi).astype(np.float32), (y - yi).astype(np.float32), (z - zi).astype(np.float32)
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    fz = fz * fz * (3 - 2 * fz)
    a = [xi % n, (xi + 1) % n]
    b = [yi % n, (yi + 1) % n]
    c = [zi % n, (zi + 1) % n]
    r = 0
    for i, wx in ((0, 1 - fx), (1, fx)):
        for j, wy in ((0, 1 - fy), (1, fy)):
            r = r + wx * wy * (G[a[i], b[j], c[0]] * (1 - fz) + G[a[i], b[j], c[1]] * fz)
    return r


billow = lambda G, x, y, z: 1 - np.abs(2 * noise(G, x, y, z) - 1)  # round crests: cauliflower
S = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))


def write(D, step, origin, f):
    g = vdb.FloatGrid()
    g.copyFromArray(D.astype(np.float32), tolerance=0.002)
    g.name = "density"
    g.transform = vdb.createLinearTransform(voxelSize=step)
    g.transform.postTranslate(origin)
    g.gridClass = vdb.GridClass.FOG_VOLUME
    vdb.write(f, grids=[g])
    print(os.path.basename(f), D.shape, "filled", round(float((D > 0.002).mean()), 3), round(os.path.getsize(f) / 1e6, 1), "MB", flush=True)


if A[0] == "cumulus":
    for k in [int(A[2])] if len(A) > 2 else range(1, 6):
        g = np.random.default_rng(100 + k)
        G = lattice(g)
        h = (0.42, 0.62, 0.5, 0.8, 0.34)[k - 1]
        p = 1 / 178
        nx, ny, nz = 196, 170, int((h + 0.12) / p)
        x, y, z = np.meshgrid((np.arange(nx) - nx / 2) * p, (np.arange(ny) - ny / 2) * p, np.arange(nz) * p - 0.03, indexing="ij", sparse=False)
        x, y, z = (q.astype(np.float32) for q in (x, y, z))
        P = []  # bubbles: (cx, cy, cz, radius)
        for i in range(16):
            a = g.uniform(0, 6.28)
            r_ = 0.33 * math.sqrt(g.random())
            P.append((r_ * math.cos(a) * 1.15, r_ * math.sin(a) * 0.8, g.uniform(0.05, 0.13), g.uniform(0.09, 0.16)))
        for t in range(int(3 + 3 * h)):  # turrets that rise
            a = g.uniform(0, 6.28)
            r_ = 0.2 * math.sqrt(g.random())
            cx, cy = r_ * math.cos(a), r_ * math.sin(a)
            ht = h * g.uniform(0.55, 1.0)
            n = int(4 + 6 * ht)
            for i in range(n):
                u = i / (n - 1)
                P.append((cx + 0.05 * u + g.normal(0, 0.03), cy + g.normal(0, 0.03), 0.08 + (ht - 0.16) * u, (0.15 - 0.07 * u) * g.uniform(0.8, 1.15)))
        P = [(cx * 0.70 + g.normal(0, 0.004), cy * 0.62, cz * 0.78, r_ * 0.72) for cx, cy, cz, r_ in P]
        P = [(cx - 0.06, cy, cz, r_) for cx, cy, cz, r_ in P]  # the big cloud, a little off to windward
        ax = g.uniform(-0.5, 0.5)
        nb = int(
            g.integers(5, 11)
        )  # its cluster: budding clouds thrown without order around it and mostly downwind, of very unequal sizes, often welded together
        for i in range(nb):
            u = g.beta(1.3, 1.6)
            cx = -0.34 + 0.80 * u + g.normal(0, 0.03)
            cy = ax * 0.35 * (u - 0.3) + g.normal(0, 0.16)
            cx, cy = float(np.clip(cx, -0.45, 0.45)), float(np.clip(cy, -0.36, 0.36))
            tq = float(np.clip(g.lognormal(-0.75, 0.55), 0.15, 1.1))
            for j in range(int(3 + 5 * tq)):
                P.append(
                    (
                        cx + g.normal(0, 0.045 * tq + 0.01),
                        cy + g.normal(0, 0.032 * tq + 0.008),
                        0.035 + abs(g.normal(0, 0.075 * tq)),
                        (0.026 + 0.045 * tq) * g.uniform(0.7, 1.2),
                    )
                )
        d = np.full(x.shape, 9.0, np.float32)
        for cx, cy, cz, r_ in P:
            e = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + ((z - cz) * 1.05) ** 2) - r_
            m = np.clip(0.5 + 0.5 * (d - e) / 0.035, 0, 1)
            d = d * (1 - m) + e * m - 0.035 * m * (1 - m)
        n = (
            0.095 * (billow(G, x * 6 + 1, y * 6, z * 7) - 0.45)
            + 0.052 * (billow(G, x * 11, y * 11, z * 11) - 0.45)
            + 0.032 * (billow(G, x * 19 + 5, y * 19, z * 19) - 0.45)
            + 0.019 * (billow(G, x * 41, y * 41 + 3, z * 41) - 0.45)
            + 0.010 * (billow(G, x * 86, y * 86, z * 86 + 7) - 0.45)
        )
        d = d - n * S(z, 0.0, 0.09) * 1.15
        wisps = noise(G, x * 13 + 2, y * 13, z * 17) * 0.6 + noise(G, x * 31, y * 31 + 5, z * 37) * 0.4
        D = S(-d - 0.030 * S(wisps, 0.42, 0.75), -0.012, 0.055) * S(z, 0.0, 0.05 + 0.05 * noise(G, x * 7, y * 7, z * 0))
        D *= (0.55 + 0.45 * S(z, 0.02, 0.35)) * (0.55 + 0.75 * wisps)
        write(D, p, (-nx / 2 * p, -ny / 2 * p, -0.03), O + "/cumulus_%d.vdb" % k)
else:
    g = np.random.default_rng(7)
    G = lattice(g)
    p = 0.045
    x0, x1, ym, zm = -0.6, 22.0, 4.6, 4.3
    nx, ny, nz = int((x1 - x0) / p), int(2 * ym / p), int(zm / p)
    D = np.zeros((nx, ny, nz), np.float32)
    Y, Z = np.meshgrid((np.arange(ny) * p - ym).astype(np.float32), (np.arange(nz) * p).astype(np.float32), indexing="ij")
    for i0 in range(0, nx, 64):
        X = (x0 + np.arange(i0, min(nx, i0 + 64)) * p).astype(np.float32)[:, None, None]
        xx = np.maximum(X, 0.0)
        sg = 0.075 + 0.125 * xx**0.86
        zc = 1.75 * (1 - np.exp(-(xx + 0.02) / 1.5)) + 0.035 * xx
        yc = 0.30 * np.sin(xx * 0.42) * S(xx, 0.5, 6) + 0.10 * np.sin(xx * 1.7 + 1) * S(xx, 0.5, 4)
        v, w = (Y[None] - yc) / sg, (Z[None] - zc) / (sg * 0.72)
        q = 9.2 * np.log1p(xx / 0.55)  # coordinate along the plume: the billows grow with the distance
        u = np.broadcast_to(q, v.shape)
        n1 = billow(G, u * 0.9, v * 1.25 + 3, w * 1.25)
        n2 = billow(G, u * 2.1 + 9, v * 2.8, w * 2.8)
        n3 = billow(G, u * 4.6, v * 6.1, w * 6.1 + 4)
        n4 = billow(G, u * 9.5, v * 12.5 + 2, w * 12.5)
        r2 = np.sqrt(v * v + w * w)
        edge = r2 - 1.05 * (n1 - 0.5) - 0.55 * (n2 - 0.5) - 0.30 * (n3 - 0.5) - 0.16 * (n4 - 0.5)
        body = S(-edge, -1.30, -0.55) * (0.45 + 0.9 * n2 * n1 + 0.25 * n3)
        D[i0 : i0 + 64] = body * np.minimum(1.0, (0.19 / sg) ** 1.25) * S(X, -0.12, 0.05) * (1 - S(X, 16.5, 21.8)) * S(Z[None], 0.0, 0.08)
    write(D, p, (x0, -ym, 0.0), O + "/veil.vdb")
