"""scenes.py: the 3D scenes of this film (photos, sets, paths, cameras) for atelier/themes/popup_paper.py. Durations come from the music beats: (music, beats)."""

import json, os, math, subprocess
from atelier import project
import cutout_drawings as d
from atelier.themes import popup_paper as V
from atelier.themes.popup_paper import D, Print
from atelier.maps import light_map

R = json.load(open(D + "/work/rhythm.json"))
d.FOLDER[0] = D + "/visuals/paper"
# durations in seconds, independent of the music; flaps and wheel: one move every BEAT_TIME seconds

DURATIONS = dict(
    cover=16 * 60 / R["VN2a"]["bpm"] + 0.12,
    mekong=7.4,
    flaps=7.6,
    folio=13 * 60 / R["VN2a"]["bpm"] + 0.12,
    cascade=7.4,
    station=15 * 60 / R["VN3b"]["bpm"] + 0.12,
    lake=14 * 60 / R["VN7b"]["bpm"] + 0.12,
    wheel=7.6,
    islands=7.4,
    closed=10 * 60 / R["VN8b"]["bpm"] + 0.12,
)
ORDER = list(DURATIONS)
BEAT_TIME = dict(flaps=2 * 60 / R["VN9a"]["bpm"], wheel=4 * 60 / R["VN12b"]["bpm"])


def duration(n):
    return DURATIONS[n]


_no_extension = lambda f: f.rsplit(".", 1)[0] if f.lower().endswith((".jpg", ".jpeg", ".heic", ".png")) else f
S = {l.split("\t")[0]: _no_extension(l.split("\t")[1]) for l in open(D + "/../Vietnam/work/selection.tsv").read().splitlines()}


def name(x):
    return S.get(f"Vietnam-{x}", str(x))  # album number -> file name


# the photo the camera reaches at the end of each scene: the next view of the film is the same one
END = dict(
    cover=Print(name("042")),
    mekong=Print(name("192")),
    flaps=Print(name("376")),
    cascade=Print(name("439"), c=(0.5, 0.42)),
    station=Print(name("490"), c=(0.5, 0.52)),
    lake=Print(name("623")),
    wheel=Print(name("757")),
    islands=Print(name("835")),
)
TABLE = dict(
    cover="#3B2A26",
    map1="#23474A",
    mekong="#23474A",
    map2="#2E4438",
    cascade="#2E4438",
    station="#56362C",
    lake="#4A3047",
    map3="#1E4A60",
    islands="#1E4A60",
    closed="#3B2A26",
    flaps="#7A2F28",
    wheel="#2F4A3C",
    folio="#23302F",
    leporello="#8C5A34",
)
HCM = ("Thành phố Hồ Chí Minh", "Saigon", 10.776, 106.70)
BMT = (12.667, 108.038)
MAPS = dict(
    map1=dict(
        c=(10.35, 106.12, 1.42),
        route=[
            ("coach", [HCM[2:], (10.52, 106.42), (10.40, 106.18), (10.336, 106.033)]),
            ("boat", [(10.336, 106.033), (10.27, 105.93), (10.12, 105.90), (10.034, 105.787)]),
            ("coach", [(10.034, 105.787), (10.14, 105.70), (10.292, 105.757)]),
            ("coach", [(10.292, 105.757), (10.42, 105.95), (10.47, 106.2), (10.62, 106.5), HCM[2:]]),
        ],
        places=[
            (*HCM, -1.02, 0.10, 0.17, 0.15),
            ("Cái Bè", "le Mékong", 10.336, 106.033, 0.44, -0.26, 0.15, 0),
            ("Cần Thơ", "le delta", 10.034, 105.787, -0.52, -0.16, 0.15, 1),
            ("Sa Đéc", "la maison de L'Amant", 10.292, 105.757, -0.62, 0.12, 0.15, 2),
        ],
        travelled=[],
        compass=(1.66, -0.52, 0.20),
        decor=[
            ("palm", 10.62, 104.95, 0.26),
            ("house", 10.55, 105.42, 0.22),
            ("palm", 9.90, 106.28, 0.22),
            ("pagoda", 10.86, 107.12, 0.30),
            ("sampan", 10.27, 107.17, 0.20),
        ],
    ),
    map2=dict(
        c=(11.72, 107.75, 0.70),
        route=[
            ("coach", [HCM[2:], (10.95, 107.1), (11.25, 107.5), (11.64, 107.745)]),
            ("coach", [(11.64, 107.745), (11.58, 108.0), (11.75, 108.35), (11.94, 108.44)]),
            ("train", [(11.94, 108.44), (11.90, 108.54), (11.96, 108.60)]),
            ("coach", [(11.96, 108.60), (12.10, 108.42), (12.25, 108.30), (12.41, 108.18)]),
            ("coach", [(12.41, 108.18), (12.55, 108.12), BMT]),
        ],
        places=[
            (*HCM, -0.34, -0.30, 0.15, 0.15),
            ("Thác Đam B'ri", "les chutes", 11.64, 107.745, -0.52, -0.06, 0.14, 0),
            ("Đà Lạt", "la ville des fleurs", 11.94, 108.44, 0.66, -0.10, 0.15, 1),
            ("Hồ Lắk", "le lac", 12.41, 108.18, -0.62, 0.0, 0.14, 3),
            ("Buôn Ma Thuột", "le pays du café", *BMT, 0.84, 0.0, 0.15, 4),
        ],
        travelled=[],
        compass=(1.75, -0.18, 0.22),
        decor=[
            ("palm", 11.3, 105.2, 0.30),
            ("pagoda", 12.15, 105.0, 0.42),
            ("palm", 12.6, 106.7, 0.30),
            ("bamboos", 11.0, 106.0, 0.28),
            ("fir", 12.3, 108.75, 0.22),
            ("fir", 11.75, 108.62, 0.20),
            ("elephant", 12.75, 107.45, 0.22),
            ("sampan", 10.75, 109.9, 0.22),
        ],
    ),
    map3=dict(
        c=(10.72, 107.75, 0.385),
        route=[("plane", [BMT, (11.9, 107.6), (11.2, 107.0), HCM[2:]]), ("plane", [HCM[2:], (10.0, 107.2), (9.2, 107.1), (8.69, 106.605)])],
        places=[
            ("Buôn Ma Thuột", "les hauts plateaux", *BMT, 0.62, -0.10, 0.16, 0.15),
            (*HCM, -0.70, 0.06, 0.16, 0),
            ("Côn Đảo", "l'archipel", 8.69, 106.605, -0.66, 0.02, 0.18, 1),
        ],
        travelled=[[HCM[2:], (10.95, 107.1), (11.64, 107.745), (11.75, 108.35), (11.94, 108.44), (12.41, 108.18), BMT]],
        compass=(1.72, 0.10, 0.24),
        decor=[("palm", 12.3, 104.6, 0.30), ("island", 8.95, 109.4, 0.30), ("sampan", 9.6, 103.2, 0.24), ("sampan", 10.1, 110.6, 0.22)],
    ),
)


def map_page(n, du):
    C = MAPS[n]
    la, lo, k = C["c"]
    A = [[(float(a), float(b)) for a, b in q] for q in light_map._rings(la - 2.2 / k, la + 2.2 / k, lo - 3.4 / k, lo + 3.4 / k)]
    lg = [sum(math.dist(a, b) for a, b in zip(P[:-1], P[1:])) ** 0.6 for g, P in C["route"]]
    t, T = 1.0, []
    tot = du - 2.0
    for l in lg:
        e = tot * l / sum(lg)
        T.append((t, t + e * 0.94))
        t += e
    E = [x[:7] + (x[7] if isinstance(x[7], float) else T[x[7]][1] - 0.12,) for x in C["places"]]
    page, trails = d.map_page(A, la, lo, k, C["route"], 0.062, C["travelled"], E, decor=C.get("decor", ()), compass=C.get("compass"))
    return page, [dict(kind=c["kind"], P=c["P"], t0=a, t1=b) for c, (a, b) in zip(trails, T)]


MAP_VIEW = [[0, -2.35, 3.75], [0, 0.03, 0.0], 37]


def _p(P):
    return d.export({"background": [], "layers": [dict(t="F", p=P)]})["layers"][0]["p"]


def prepare(names):
    o = {}
    for n in names:
        du = duration(n)
        s = dict(table=TABLE[n])
        py = "paper/popup_book.py"
        if n.startswith("map"):
            page, tr = map_page(n, du)
            s.update(
                mode="map",
                after=d.export(page),
                legs=tr,
                vehicles=dict(coach=_p(d.coach(0.30)), boat=_p(d.make_object("sampan", 0.24)), train=_p(d.make_object("loco", 0.24))),
                plane=0.36,
                cam=[[0, *MAP_VIEW], [du, *MAP_VIEW]],
                aperture=6.0,
            )
        elif n in ("mekong", "cascade", "station", "lake", "islands", "cover", "closed"):
            p = d.PAGES[{"cover": "saigon", "closed": "saigon"}.get(n, n)]()
            pl = dict(
                mekong=("Sông Mê Kông", "le Mékong", "16 mai", -1.22, -0.74),
                cascade=("Thác Đam B'ri", "les chutes", "20 mai", -1.22, -0.70),
                station=("Ga Đà Lạt", "la gare", "21 mai", -1.32, -0.80),
                lake=("Hồ Lắk", "le lac", "22 mai", -1.25, -0.80),
                islands=("Côn Đảo", "l'archipel", "25 au 28 mai", -0.95, -0.66),
            ).get(n)
            if pl:
                p["layers"].append(dict(t="F", x=pl[3], y=pl[4], yaw=6, ang=70, when=0.45, p=d.plate(*pl[:3], 0.205, 1.25)[0]))
            s["after"] = d.export(p)
            if n in END:
                s["photo"] = dict(img=V.tex_print(END[n]), x=1.42, y=-0.60, w=1.16, yaw=-8, ang=77, when=0.30)
                s["dive"] = [du - 2.35, du - 0.16]
            if n in ("cover", "closed"):
                s.update(mode="opens", cover_image="img:" + D + "/visuals/cover.png", cover_colour="#7E1A1C", cover_title=_p(d.cover_label()[0]))
                if n == "cover":
                    s.update(
                        page=[2.35, 4.9],
                        cam=[
                            [0, [1.18, -2.85, 3.75], [1.18, -0.10, 0.1], 42],
                            [2.2, [1.18, -3.0, 3.75], [1.15, -0.08, 0.1], 42],
                            [4.9, [0.15, -5.1, 3.0], [0.05, 0.05, 0.35], 42],
                            [du, [0.5, -4.6, 2.5], [0.3, 0.0, 0.35], 42],
                        ],
                    )
                else:
                    s.update(
                        inverse=du,
                        page=[2.9, du - 1.9],
                        cam=[
                            [0, [0.1, -4.9, 2.8], [0.05, 0.05, 0.35], 42],
                            [2.0, [0.0, -5.2, 3.1], [0.05, 0.05, 0.3], 42],
                            [5.2, [1.1, -3.4, 3.8], [1.15, -0.06, 0.15], 42],
                            [du, [1.18, -2.95, 3.85], [1.18, -0.10, 0.1], 42],
                        ],
                    )
            else:
                prev = None
                t0 = 0.15 if prev else 0.0
                if prev:
                    s["before"] = d.export(map_page(prev, duration(prev))[0])  # the map as it was left
                s.update(
                    page=[t0, t0 + 1.75],
                    cam=[
                        [0, *MAP_VIEW] if prev else [0, [-0.5, -4.7, 3.5], [0, 0.0, 0.25], 40],
                        [2.0, [-0.35, -5.05, 2.75], [-0.02, 0.05, 0.38], 42],
                        [du - 1.9, [0.12, -4.9, 2.35], [0.02, 0.0, 0.38], 42],
                        [du, [0.5, -4.4, 2.1], [0.45, -0.1, 0.4], 42],
                    ],
                )
        elif n == "leporello":
            py = "paper/paper_toys.py"
            I = [V.tex_reframed(name(x), r) for x, r in PORTRAITS]
            W, k = 1.18, len(I)
            step = W * math.cos(math.radians(24))
            s.update(
                mode="accordion",
                w=W,
                h=1.12,
                images=[i[0] for i in I],
                ratios=[i[1] for i in I],
                opening=24,
                delay=0.33,
                unfold=1.2,
                start=-0.4,
                glow=0.6,
                aperture=3.5,
                cam=[
                    [0, [step * 0.55, -3.3, 1.0], [step * 0.75, 0, 0.56], 42],
                    [du * 0.5, [step * (k * 0.5 - 0.15), -3.35, 0.95], [step * k * 0.5, 0, 0.56], 42],
                    [du, [step * (k - 0.85), -3.3, 1.0], [step * (k - 1.0), 0, 0.56], 42],
                ],
            )
        elif n == "flaps":
            py = "paper/paper_toys.py"
            b = BEAT_TIME["flaps"]
            C = []
            motifs = [
                d.lotus(0.30),
                d.make_object("sampan", 0.27),
                d.move(d.lantern(0.10, "saffron"), 0, 0.33),
                d.make_object("house", 0.32),
                d.make_object("palm", 0.36),
                d.make_object("bamboos", 0.34),
            ]
            for i, (x, c) in enumerate(
                zip(
                    [name(q) for q in ("DSCF6406", "351", "331", "DSCF6546", "DSCF6535")] + [END["flaps"].n],
                    ("jade", "vermilion", "sea", "saffron", "plum", "forest"),
                )
            ):
                C.append(
                    dict(
                        x=(i % 3 - 1) * 1.42,
                        y=0.47 - (i // 3) * 0.98,
                        w=1.24,
                        img=V.tex_print(END["flaps"]) if i == 5 else V.tex_print(Print(x), 1280),
                        when=b * (1 + i),
                        colour=d.C[c],
                        back=d.C["straw" if c != "saffron" else "coral"],
                        bottom=i > 2,
                        motif=_p(d.move(motifs[i], 0, -0.18)),
                        finale=i == 5,
                    )
                )
            s.update(
                mode="flaps",
                page=[4.5, 2.35],
                cells=C,
                cam=[
                    [0, [-0.35, -2.3, 3.9], [-0.1, -0.03, 0], 42],
                    [du - 2.0, [0.35, -2.0, 3.9], [0.1, -0.03, 0], 42],
                    [du, [0.9, -1.6, 3.0], [0.9, -0.3, 0], 42],
                ],
                dive=[du - 2.0, du - 0.16],
                aperture=6.0,
            )
        elif n == "wheel":
            py = "paper/paper_toys.py"
            b = BEAT_TIME["wheel"]
            w, Ra, Rd = 1.04, 1.22, 1.56
            ims = [V.tex_print(Print(name(q)), 1280) for q in ("700", "725", "690")] + [V.tex_print(END["wheel"])]
            disc = [
                d.pc(
                    d.unary_union(
                        [d.disc(0, 0, Rd, 40)] + [d.disc(Rd * math.cos(a), Rd * math.sin(a), 0.080, 8) for a in [2 * math.pi * i / 48 for i in range(48)]]
                    ),
                    "saffron",
                    -0.016,
                ),
                d.pc(d.disc(0, 0, Rd - 0.05, 40), "cream", -0.003, e=0.005),
            ]
            h = w * 9 / 16
            window = d.box(-w / 2, Ra - h / 2, w / 2, Ra + h / 2)
            card = d.box(-1.36, -0.72, 1.36, 1.64).buffer(0.06)
            fc = [
                d.pc(card.difference(window.buffer(0.004)), "forest", 0.05, e=0.03),
                d.pc(window.buffer(0.045).difference(window.buffer(0.004)), "gold", 0.08, e=0.010),
                d.pc(card.buffer(-0.05).difference(card.buffer(-0.065)).difference(window.buffer(0.1)), "saffron", 0.08, e=0.006),
                d.pc(d.disc(0, 0, 0.055), "gold", 0.08, e=0.03),
            ]
            for tx, h_, ix, y, c in (("Buôn Ma Thuột", 0.25, 4, 0.52, "cream"), ("le pays du café  ·  23 et 24 mai", 0.14, 2, 0.30, "saffron")):
                A = d.letters(tx, d.PT, h_, ix)
                fc.append(d.pc(d.af.translate(A, -(A.bounds[0] + A.bounds[2]) / 2, y), c, 0.08, e=0.014))
            for x in (-0.62, 0.62):
                fc += d.raised(d.move(_coffee(0.66), x * 1.25, -0.66, mirror=x > 0), 0.08)
            s.update(
                mode="wheel",
                w=w,
                radius=Ra,
                images=ims,
                finale=3,
                ground=-0.78,
                disc=_p(disc),
                face=_p(fc),
                lean=80,
                bottom=0.0,
                notches=[b * (i + 1) - 0.06 for i in range(3)],
                cam=[
                    [0, [-0.45, -3.0, 1.15], [0, 0.1, 0.84], 42],
                    [3.8, [-0.05, -2.65, 1.12], [0, 0.12, 0.86], 42],
                    [du, [0.15, -2.2, 1.15], [0, 0.15, 1.06], 42],
                ],
                dive=[du - 2.0, du - 0.16],
                aperture=6.0,
            )
        elif n == "folio":  # the dance: the video plays non-stop inside a standing print, a single page is turned
            I, r = video_frames(*VIDEO, du)
            p = d.ball()
            p["layers"].append(dict(t="F", x=-1.0, y=-0.66, yaw=6, ang=70, when=0.35, p=d.plate("Thành phố Hồ Chí Minh", "Saigon", "19 mai", 0.18, 1.4)[0]))
            h = 1.30
            s.update(
                mode="turn",
                after=d.export(p),
                photo=dict(film=I, x=0.72, y=-0.42, w=h * r, h=h, yaw=-6, ang=80, when=0.10),
                page=[0.0, 1.75],
                dive=[du - 2.9, du - 0.3],
                cam=[
                    [0, [-0.4, -4.8, 3.4], [0, 0.0, 0.3], 40],
                    [2.0, [-0.2, -5.0, 2.5], [0.0, 0.05, 0.55], 42],
                    [du - 2.9, [-0.05, -4.9, 2.4], [0.02, 0.05, 0.55], 42],
                    [du, [0.5, -4.3, 2.1], [0.45, -0.1, 0.6], 42],
                ],
            )
        o[n] = (py, s, du)
    return o


def _coffee(h):
    """coffee branch: leaves and red cherries"""
    P = [d.pc(d.ribbon([(0, 0), (0.05 * h, 0.5 * h), (0, h)], 0.03 * h, 0.014 * h), "bark", 0)]
    for i in range(4):
        y = h * (0.22 + 0.22 * i)
        for m in (-1, 1):
            P += [
                d.pc(
                    d.poly([(m * 0.02 * h, y), (m * 0.22 * h, y + 0.13 * h), (m * 0.46 * h, y + 0.10 * h), (m * 0.25 * h, y - 0.02 * h)], 6),
                    ("leaf", "jade")[(i + (m > 0)) % 2],
                    0.010 + 0.004 * i,
                )
            ] + [d.pc(d.disc(m * (0.05 + 0.05 * j) * h, y - 0.025 * h + 0.03 * h * (j % 2), 0.034 * h), "vermilion", 0.026 + 0.003 * j) for j in range(2)]
    return P


VIDEO = ("DSCF6604.MOV", 2.0)  # shot at 50 frames per second: every other frame at 30 per second = perfectly even motion, barely sped up (x 1.2)


def video_frames(f, start, du):
    import cv2

    q = D + "/work/bl/tex/dance"
    os.makedirs(q, exist_ok=True)
    n = int(du * 30) + 2
    if len([x for x in os.listdir(q) if x.endswith(".jpg")]) < n:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                str(start),
                "-i",
                f"{D}/originals/{f}",
                "-vf",
                "select='not(mod(n,2))',setpts=N/30/TB,scale=-2:1440:flags=lanczos",
                "-r",
                "30",
                "-frames:v",
                str(n),
                "-q:v",
                "2",
                q + "/%04d.jpg",
            ],
            check=True,
        )
    I = [f"{q}/{i + 1:04d}.jpg" for i in range(n)]
    a = cv2.imread(I[0])
    return I, a.shape[1] / a.shape[0]


PORTRAITS = [
    ("009", (0, 0, 1, 1)),
    ("DSCF6246", (0.150, 0, 1, 1)),
    ("DSCF6255", (0.40, 0, 1, 1)),
    ("DSCF6420", (0.08, 0.12, 0.82, 1)),
    ("DSCF6183", (0.62, 0.14, 1, 0.95)),
    ("626", (0.12, 0.06, 1, 0.96)),
    ("DSCF6241", (0.18, 0, 0.86, 1)),
    ("700", (0, 0.08, 0.62, 1)),
    ("DSCF6237", (0.12, 0, 1, 1)),
    ("712", (0.22, 0.36, 0.66, 1)),
    ("DSCF6172", (0.67, 0.20, 0.94, 0.86)),
]
