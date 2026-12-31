"""paper_toys.py: four paper toys. Usage: blender -b -P paper_toys.py -- scenario.json out_dir i0 i1 W H [samples] [--redo]
The scenario key S["mode"] picks the toy:
accordeon  S["images"], w, h: a strip folded in zigzag unfolds, the camera travels along it
flaps     S["panels"] = [{x, y, w, img, when, coul, motif}]: paper flaps lift (the tip follows with a delay); S["dive"]: the camera ends inside the photo S["finale"]
roue       S["images"] turn behind a cut-out window, one notch at each time of S["notches"]; S["face"] = pieces of the front card; final dive into the window
folio      S["images"] = one video frame per sheet, S["debit"] sheets per second: a real flip book, several curved sheets in the air at once"""

import sys, os, math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_studio import *


def quad(V, img, glow=0.35):
    m, l = image_mat(img, glow)
    return mesh("photo", V, [(0, 1, 2, 3)], [0], [m], uv=[(0, 0), (1, 0), (1, 1), (0, 1)]), l


class Target:
    """photo that the camera can reach"""

    def __init__(s, o, l):
        s.o, s.glow = o, l

    frame = Photo.frame


class Accordion:
    def __init__(s):
        background(0.0)
        lights()
        s.w, s.h = S["w"], S["h"]
        s.P = []
        b = S.get("border", 0.05)
        w, h = s.w, s.h
        for i, f in enumerate(S["images"]):
            bo = box(0, w, 0, h, -0.012, 0, paper_stock(("#F6EEDD", "#EFE3CB")[i % 2], 0.6))
            V = np.array([v.co[:] for v in bo.data.vertices])
            lw = w - 2 * b
            lh = h - 2 * b
            r = S["ratios"][i]
            lw, lh = (lw, lw / r) if lw / r < lh else (lh * r, lh)
            x0, y0 = (w - lw) / 2, (h - lh) / 2 + 0.01
            Q = np.array([(x0, y0, 0.001), (x0 + lw, y0, 0.001), (x0 + lw, y0 + lh, 0.001), (x0, y0 + lh, 0.001)], float)
            o, l = quad(Q, f, S.get("glow", 0.45))
            s.P.append((V, bo, Q, o))

    def pose(s, t):
        n = len(s.P)
        p = np.array([0.0, 0.0])
        for i, (V, bo, Q, o) in enumerate(s.P):
            u = (t - S.get("start", 0.3) - i * S.get("delay", 0.22)) / S.get("unfold", 1.5)
            e = 1 - math.exp(-3.6 * max(0.0, u) * 1.4) * math.cos(4.2 * max(0.0, u)) if u > 0 else 0.0
            a = math.radians(86 - (86 - S.get("opening", 24)) * e) * (1 if i % 2 == 0 else -1)
            ax = np.array([math.cos(a), math.sin(a)])
            nn = np.array([math.sin(a), -math.cos(a)])  # normal toward the camera (-y)
            for W, ob in ((V, bo), (Q, o)):
                write_vertices(ob, np.stack([p[0] + W[:, 0] * ax[0] + W[:, 2] * nn[0], p[1] + W[:, 0] * ax[1] + W[:, 2] * nn[1], W[:, 1]], 1))
            p = p + s.w * ax


class Flaps:
    """page laid flat; frame of the flap: hinge at the top, v downward"""

    def __init__(s):
        background(-0.06)
        lights()
        L, H_ = S["page"]
        box(-L / 2, L / 2, -H_ / 2, H_ / 2, -0.05, 0, paper_stock(S.get("paper", "#F1E5CB"), 1.0))
        s.V = []
        s.photo = None
        if S.get("decor"):
            [write_vertices(g[3], g[2] * np.array([1 if g[0] == "R" else -1, 1, 1])) for g in Layer(dict(t="S", p=S["decor"])).G]
        for c in S["cells"]:
            w, x, y = c["w"], c["x"], c["y"]
            h = w * 9 / 16
            b = 0.03
            box(x - w / 2 - b, x + w / 2 + b, y - h / 2 - b, y + h / 2 + b, 0.0, 0.010, paper_stock("#FBF9F2", 0.5))
            o, l = quad(
                np.array([(x - w / 2, y - h / 2, 0.0115), (x + w / 2, y - h / 2, 0.0115), (x + w / 2, y + h / 2, 0.0115), (x - w / 2, y + h / 2, 0.0115)]),
                c["img"],
                0.4,
            )
            if c.get("finale"):
                s.photo = Target(o, l)
            n = 16
            W, H2 = w + 2.6 * b, h + 2.6 * b
            G = [(W * (i - 0.5), H2 * j / n, z) for z in (0.0, 0.014) for j in range(n + 1) for i in (0, 1)]
            k = 2 * (n + 1)
            F = []
            MI = []
            for j in range(n):
                a = 2 * j
                F += [(a, a + 1, a + 3, a + 2), (k + a, k + a + 2, k + a + 3, k + a + 1), (a, a + 2, k + a + 2, k + a), (a + 1, k + a + 1, k + a + 3, a + 3)]
                MI += [2, 0, 1, 1]
            F.append((2 * n, 2 * n + 1, k + 2 * n + 1, k + 2 * n))
            MI.append(1)
            ob = mesh("rabat", G, F, MI, [paper_stock(c["colour"]), paper_stock("#EFE6D2"), paper_stock(c.get("back", "#F6EEDD"))])
            se = -1.0 if c.get("bottom") else 1.0
            s.V.append(
                (
                    c,
                    [(np.array(G, float), ob)]
                    + [(g[2] * np.array([1, -se, 1]) + np.array([0, H2 / 2, 0.014]), g[3]) for g in Layer(dict(t="F", p=c["motif"])).G],
                    y + se * (h / 2 + 1.3 * b),
                    se,
                )
            )

    def pose(s, t):
        for c, G, yh, se in s.V:
            u = max(0.0, t - c["when"])
            d = 0.62
            e = min(1.0, u / d)
            an = math.radians(172) * (1 - (1 - e) ** 2.2)
            lag = 1.25 * math.sin(math.pi * e) ** 1.1 * (1 - 0.3 * e)
            an += -0.05 * math.exp(-5 * (u - d)) * math.sin(16 * (u - d)) if u > d else 0
            for ig, (V, o) in enumerate(G):
                v = V[:, 1]
                q = np.linspace(0, v.max() + 1e-6, 40)
                a = an - lag * (q / q[-1]) ** 1.3
                a = np.maximum(a, 0)
                ds = q[1] - q[0]
                Y = np.concatenate([[0], np.cumsum(np.cos((a[1:] + a[:-1]) / 2) * ds)])
                Z = np.concatenate([[0], np.cumsum(np.sin((a[1:] + a[:-1]) / 2) * ds)])
                A = np.interp(v, q, a)
                z = V[:, 2] + (0.040 * lag if ig else 0.0)  # the pattern follows the curve without sinking into the flap
                write_vertices(o, np.stack([c["x"] + V[:, 0], yh - se * (np.interp(v, q, Y) - z * np.sin(A)), 0.013 + np.interp(v, q, Z) + z * np.cos(A)], 1))


class Wheel:
    def __init__(s):
        background(S["ground"])
        lights()
        s.N = len(S["images"])
        s.T = math.radians(S.get("lean", 74))
        s.Q = []
        s.photo = None
        w = S["w"]
        h = w * 9 / 16
        R = S["radius"]
        s.R = R
        V, F, MI, MA, U = pieces(S["disc"])
        s.d = (V, mesh("disc", V, F, MI, MA))
        s.f = [(g[2], g[3]) for g in Layer(dict(t="F", p=S["face"])).G]
        for i, f in enumerate(S["images"]):
            a = -2 * math.pi * i / s.N
            c, q = math.cos(a), math.sin(a)
            K = np.array([(-w / 2, R - h / 2), (w / 2, R - h / 2), (w / 2, R + h / 2), (-w / 2, R + h / 2)])
            K = np.stack([c * K[:, 0] - q * K[:, 1], q * K[:, 0] + c * K[:, 1], np.full(4, 0.004)], 1)
            o, l = quad(K, f, 0.4)
            s.Q.append((K, o, l))
        s.photo = Target(*s.Q[S["finale"]][1:])

    def pose(s, t):
        p = sum(1 - math.exp(-9 * (t - c)) * (math.cos(15 * (t - c)) + 0.5 * math.sin(15 * (t - c))) if t > c else 0.0 for c in S["notches"])
        a = 2 * math.pi * p / s.N
        c, q = math.cos(a), math.sin(a)
        up = np.array([0, math.cos(s.T), math.sin(s.T)])
        n = np.array([0, -math.sin(s.T), math.cos(s.T)])
        z0 = np.array([0, 0, S.get("bottom", 0.0)])
        pl = lambda V: z0 + V[:, :1] * np.array([1, 0, 0]) + V[:, 1:2] * up + V[:, 2:3] * n
        ro = lambda V: np.stack([c * V[:, 0] - q * V[:, 1], q * V[:, 0] + c * V[:, 1], V[:, 2]], 1)
        write_vertices(s.d[1], pl(ro(s.d[0])))
        [write_vertices(o, pl(ro(K))) for K, o, l in s.Q]
        [write_vertices(o, pl(V)) for V, o in s.f]


class Folio:
    def __init__(s):
        n = len(S["images"])
        s.e = 0.0040
        s.end = -s.e * n - 0.004
        background(s.end - 0.034)
        lights()
        s.w, s.h = S["w"], S["h"]
        w, h = s.w, s.h
        s.P = []
        s.n = n
        c = paper_stock(S.get("colour", "#B23A2C"), 1.4)
        box(-0.02, w + 0.05, -h / 2 - 0.05, h / 2 + 0.05, s.end - 0.03, s.end, c, 0.008)
        s.ma = 22
        r = S["ratio"]
        b = 0.045
        lh = h - 2 * b
        lw = min(w - 0.16, lh * r)
        lh = lw / r
        x0 = w - 0.05 - lw
        rn = np.random.default_rng(1)
        for i, f in enumerate(S["images"]):
            m = s.ma
            G = [(w * j / m, k * h / 2, z) for z in (0.0, -s.e * 0.8) for j in range(m + 1) for k in (-1, 1)]
            q = 2 * (m + 1)
            F = []
            MI = []
            for j in range(m):
                a = 2 * j
                F += [(a, a + 2, a + 3, a + 1), (q + a, q + a + 1, q + a + 3, q + a + 2)]
                MI += [0, 1]
                F += [(a, q + a, q + a + 2, a + 2), (a + 1, a + 3, q + a + 3, q + a + 1)]
                MI += [1, 1]
            F.append((2 * m, q + 2 * m, q + 2 * m + 1, 2 * m + 1))
            MI.append(1)
            G = np.array(G, float) * np.array([1 - 0.003 * rn.random(), 1, 1])
            im, _ = image_mat(f, 0.30)
            nt = im.node_tree
            te = next(x for x in nt.nodes if x.type == "TEX_IMAGE")
            te.extension = "CLIP"
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type = "RGBA"
            [setattr(mx.inputs[6], "default_value", (0.90, 0.84, 0.72, 1))]
            nt.links.new(te.outputs[1], mx.inputs[0])
            nt.links.new(te.outputs[0], mx.inputs[7])
            for x in nt.nodes:
                if x.type in ("BSDF_PRINCIPLED", "EMISSION"):
                    nt.links.new(mx.outputs[2], x.inputs[0])
            o = mesh("page", G, F, MI, [im, paper_stock("#F4EBDA", 0.5)], uv=np.stack([(G[:, 0] - x0) / lw, (G[:, 1] + lh / 2) / lh], 1))
            s.P.append((G, o))

    def pose(s, t):
        n = s.n
        D = S.get("flight", 0.46)
        t0 = S.get("start", 0.5)
        for i, (G, o) in enumerate(s.P):
            z = -s.e * i
            u = min(1.0, max(0.0, (t - t0 - i / S["rate"]) / D)) if i < n - 1 else 0.0
            zl = s.end + s.e * i
            e = 1 - (1 - u) ** 2 * (1 + 0.6 * u)
            psi = math.pi * e * 0.985
            bend = 1.9 * math.sin(math.pi * u) ** 1.1 * (1 - 1.15 * e)
            q = np.linspace(0, s.w, 30)
            a = np.clip(psi + bend * (q / s.w) ** 1.4, 0, math.pi * 1.02)
            ds = q[1] - q[0]
            X = np.concatenate([[0], np.cumsum(np.cos((a[1:] + a[:-1]) / 2) * ds)])
            Z = np.concatenate([[0], np.cumsum(np.sin((a[1:] + a[:-1]) / 2) * ds)])
            A = np.interp(G[:, 0], q, a)
            zz = G[:, 2]
            write_vertices(
                o, np.stack([np.interp(G[:, 0], q, X) - zz * np.sin(A), G[:, 1], (z * (1 - e) + zl * e) + np.interp(G[:, 0], q, Z) + zz * np.cos(A)], 1)
            )


if __name__ == "__main__":
    render({"accordion": Accordion, "flaps": Flaps, "wheel": Wheel, "folio": Folio}[S["mode"]]())
