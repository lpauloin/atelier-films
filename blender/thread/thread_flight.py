"""thread_flight.py: the flight of the thread. The red thread races through a sky of cut-out clouds, loops and catches the photos as it passes; the camera flies behind it, stops dead in front of each one, sets off again; it ends full frame on the last one.
Usage: blender -b -P thread_flight.py -- scenario.json out_dir i0 i1 W H [samples] [--redo]   (arguments read by paper_studio)
Scenario: photos = [{img, w, h, hold (seconds in front of the photo)}], the last one in 16:9; vol (seconds between two photos), sky (sky), clouds (clouds) = [png], night (small lights), seed (random seed)"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thread_workshop import *

F_ = 40.0
TA = 18 / F_  # F_: focal length; TA: tangent of the half field of view


def quat(R):
    return Matrix(np.stack(R, 1).tolist()).to_quaternion()


class Scene:
    def __init__(s):
        g = np.random.default_rng(S.get("seed", 3))
        world(S.get("sky", "#8EC0F0"), S.get("ambience", 1.0))
        area((-6, -9, 9), (6, 0, 0), S.get("key_light", 900), 5, (1, 0.95, 0.88))
        s.n = len(S["photos"])
        s.ph = []
        x = 0.0
        t = S.get("departure", 0.7)
        s.T = []
        for i, d in enumerate(S["photos"]):
            last = i == s.n - 1
            w, h = d["w"], d["h"]
            z = (0.75, -0.65, 0.35, -0.9)[i % 4] * 1.0
            y = (0, 0.9, -0.5, 0.6)[i % 4]
            a = math.radians((9, -12, 14, -8)[i % 4] * (0 if last else 1))
            r = math.radians((-3, 2.5, 2, -2.5)[i % 4] * (0 if last else 1))
            e = bpy.data.objects.new("p", None)
            sc.collection.objects.link(e)
            m, lu = image_mat(d["img"], 0.62)
            b = 0.0 if last else 0.035
            if b:
                mesh(
                    "cardboard",
                    [(k * (w / 2 + b), 0.006, q * (h / 2 + b)) for k, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    + [(k * (w / 2 + b), 0.020, q * (h / 2 + b)) for k, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                    [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)],
                    [0] * 6,
                    [paper_stock("#F7F6F2")],
                ).parent = e
            mesh(
                "photo",
                [(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)],
                [(0, 1, 2, 3)],
                [0],
                [m],
                uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
            ).parent = e
            D = w * 0.9965 / 2 / TA if last else max(h / 0.84 / (2 * TA * 9 / 16), w / 0.84 / (2 * TA))
            X = np.array([math.cos(a), math.sin(a), 0])
            N = np.array([math.sin(a), -math.cos(a), 0])
            Z = np.array([0, 0, 1.0])
            X2, Z2 = X * math.cos(r) + Z * math.sin(r), Z * math.cos(r) - X * math.sin(r)
            s.ph.append(
                dict(e=e, p=np.array([x, y, z]), a=a, r=r, w=w, h=h, N=N, X=X2, Z=Z2, lu=lu, c=np.array([x, y, z]) + N * D, q=quat((X, Z, N)), D=D, t=t)
            )
            s.T.append((t, t + d["hold"]))
            t += d["hold"] + S["flight"]
            x += 3.9 + 0.3 * (i % 2)
        P = [np.array([-6.0, -1.5, 2.2]), np.array([-3.4, -1.0, -0.6])]
        s.at = []  # the thread: left corner, right corner of each photo, then a loop in the air
        for i, q in enumerate(s.ph):
            hg, hd = (
                q["p"] - q["X"] * q["w"] * 0.30 + q["Z"] * (q["h"] / 2 + 0.03) + q["N"] * 0.03,
                q["p"] + q["X"] * q["w"] * 0.30 + q["Z"] * (q["h"] / 2 + 0.03) + q["N"] * 0.03,
            )
            s.at.append(len(P))
            P += [hg - q["X"] * 0.5 + q["Z"] * 0.28, hg, (hg + hd) / 2 + q["Z"] * 0.02, hd]
            if i < s.n - 1:
                c = (hd + s.ph[i + 1]["p"]) / 2 + np.array([0, 0.35, 0.2])
                R = 0.55
                P += [c + np.array([R * math.sin(v) * 0.9, 0.22 * math.cos(v / 2), -R * math.cos(v)]) for v in np.linspace(-0.4, 2 * math.pi + 0.4, 9)]
            else:
                P += [hd + np.array([0.8, 0.1, 0.6]), hd + np.array([4, 0.4, 1.8])]
        C = []  # Catmull-Rom curve through all these points
        for i in range(1, len(P) - 2):
            a, b, c, d = P[i - 1 : i + 3]
            u = np.linspace(0, 1, 60, endpoint=False)[:, None]
            C.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - 3 * c + d - a) * u**3))
        C = np.concatenate(C)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        s.lat = [L[(k) * 60] / L[-1] for k in s.at]
        s.C = resample(C, 7000)
        s.f = Thread(s.C, 0.021, up=(0, 1, 0), sides=12)
        s.tf = [s.T[0][0] - 0.7] + [q["t"] - 0.18 for q in s.ph] + [s.T[-1][1]]
        s.kf = [0.0] + s.lat + [1.0]
        length = x
        for i in range(S.get("nb", 34)):
            d = S["clouds"][i % len(S["clouds"])]
            av = i % 6 == 0
            w = g.uniform(1.4, 2.6) if av else g.uniform(2.6, 6.0)
            y = g.uniform(-2.1, -1.5) if av else g.uniform(1.8, 9)
            zc = g.choice([-1, 1]) * g.uniform(1.5, 2.1) if av else g.uniform(-3.2, 3.6)
            o = paper_cutout(d, w, w * 0.475, 0, 2, 0.012, glow=0.10)
            xx = g.uniform(-4, length + 2)
            if av and min(abs(xx - q["p"][0]) for q in s.ph) < 2.0:
                xx = s.ph[int(g.integers(0, s.n - 1))]["p"][0] + 2.05
            o.location = (xx, y, zc)
            o.scale.x = g.choice([-1, 1])
        if S.get("night"):
            for i in range(60):
                bpy.ops.mesh.primitive_uv_sphere_add(
                    segments=12,
                    ring_count=8,
                    radius=float(g.uniform(0.03, 0.09)),
                    location=(float(g.uniform(-4, length + 3)), float(g.uniform(1.5, 9)), float(g.uniform(-4, 4))),
                )
                bpy.context.object.data.materials.append(principled("l", ["#FFE2A8", "#9CD0FF", "#FFFFFF"][i % 3], em=6.0))

    def pose(s, t):
        k = np.interp(t, s.tf, s.kf)
        i = max(0, min(len(s.tf) - 2, int(np.searchsorted(s.tf, t)) - 1))
        u = min(1.0, max(0.0, (t - s.tf[i]) / (s.tf[i + 1] - s.tf[i])))
        k = s.kf[i] + (s.kf[i + 1] - s.kf[i]) * (u**2.2 * 0.75 + u * 0.25)
        s.f.pose(s.C, 0.0, max(0.002, min(1.0, k)))
        for i, q in enumerate(s.ph):
            v = t - (q["t"] - 0.42)
            last = i == s.n - 1
            e = 0.0 if v <= 0 else 1 - math.exp(-6.5 * v) * (math.cos(8.5 * v) + 0.75 * math.sin(8.5 * v))
            e = e if v < 1.6 else 1.0
            b = (0 if last else 0.5) * math.sin(1.5 * t + i)
            q["e"].location = q["p"] + np.array([0, 0.5 * (1 - e), 0.55 * (1 - e)])
            q["e"].rotation_euler = (math.radians(-38 * (1 - e)), -q["r"] + math.radians(b), q["a"] + math.radians(75 * (1 - e)) * (1 if i % 2 else -1))
            q["e"].scale = (max(0.02, min(1.0, 0.25 + 0.75 * e)),) * 3
            if last:
                q["lu"].default_value = 0.62 + 0.38 * smooth((t - q["t"] + 0.1) / 0.5)

    def cam(s, t):
        """stops in front of the photos (barely moving forward), flights between them: brisk start, backward arc, banking in the turn, clean arrival"""

        def station(i, t):
            q = s.ph[i]
            t0, t1 = s.T[i]
            last = i == s.n - 1
            u = min(1.2, max(-0.2, (t - t0) / (t1 - t0)))
            return q["c"] - (0 if last else 1) * q["N"] * q["D"] * 0.055 * u, q["q"].copy(), q["D"]

        if t < s.T[0][0]:
            q = s.ph[0]
            a = (np.array([-4.2, -4.6, 1.6]), look_at((-4.2, -4.6, 1.6), (0, 0.5, 0.2)), 4.0)
            b = station(0, t)
            u = t / s.T[0][0]
        else:
            i = max(j for j in range(s.n) if s.T[j][0] <= t)
            if t <= s.T[i][1] or i == s.n - 1:
                a = b = station(i, t)
                u = 0.0
            else:
                a, b = station(i, t), station(i + 1, t)
                u = (t - s.T[i][1]) / S["flight"]
        u = min(1.0, max(0.0, u))
        e = u**2 * (3 - 2 * u)
        e = 0.35 * e + 0.65 * (1 - (1 - e) ** 1.8)
        m = math.sin(math.pi * e)
        p = a[0] * (1 - e) + b[0] * e + np.array([0, -0.75 * m, 0.10 * m])
        q0, q1 = a[1], b[1]
        if q0.dot(q1) < 0:
            q1.negate()
        q = q0.slerp(q1, e)
        s_ = Matrix.Rotation(math.radians(-7 * m), 3, "Z").to_quaternion()
        CO.location = p
        CO.rotation_quaternion = q @ s_
        cam.lens = F_
        cam.dof.use_dof = True
        cam.dof.focus_distance = a[2] * (1 - e) + b[2] * e
        cam.dof.aperture_fstop = 2.2


X = Scene()
X.mobiles = [q["e"] for q in X.ph]
render_blurred(X, X.cam)
