"""make_scenarios.py: writes the smoke scenarios of the Blender scenes, the .json files of this folder.

    python tests/blender_scenarios/make_scenarios.py [name…]

One scenario per scene, as small as the scene accepts: the aim is "the script starts, builds its scene and writes a
frame", not a beautiful picture. The files are kept in the repository; this script is only run again when a scene gains
a required key. tests/test_blender_scenes.py says which script reads which scenario.

Where the values come from: the terrain flights, the temples, the bridge and the titles are cut down from the scenarios
of examples/nepal/scenes/; the brick, paper and thread scenarios follow what the themes write (atelier/themes/bricks.py,
popup_paper.py, thread.py); the cut-paper pieces come from blender/paper/cutout_drawings.py.

Pictures are named with paths relative to the folder Blender is started from (img/p1.jpg…): smoke_pictures.py draws
them. Two things are filled in by the test when it copies a scenario, to keep the files small and free of absolute paths:
    "colours:img/p1.png:96x54"   the grid of #rrggbb colours of that picture, 96 columns by 54 rows
    "{DATA}"                     the data/ folder of the repository
"""

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, ROOT + "/blender/paper", ROOT + "/blender/bricks", HERE]
os.environ.setdefault("ATELIER_PROJECT", tempfile.mkdtemp(prefix="atelier-scenarios-"))  # the themes want a film folder

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import smoke_pictures  # noqa: E402

NEPAL = ROOT + "/examples/nepal/scenes/"
N = 4  # frames of the scenes whose scenario holds one value per frame
SCENARIOS = {}


def scenario(f):
    SCENARIOS[f.__name__] = f
    return f


def nepal(name):
    return json.load(open(NEPAL + name + ".json"))


# ---------- bricks (arguments read by bricks/brick_toolbox.py; times in seconds, "fps" added below)
BLUE, SKY, WHITE, RED, YELLOW = "#1467D8", "#5DB4F2", "#F5F8FB", "#C8141E", "#F7B80F"
WHEELS = dict(front_wheel=(0.199, 0.744), rear_wheel=(0.790, 0.742))  # centres of the wheels of the real car in its photo


def sign():
    """a 23 x 23 grid of studs for the sign on the house"""
    g = np.zeros((23, 23), bool)
    g[2:21, 4:7] = g[2:21, 16:19] = g[2:5, 4:19] = g[10:13, 4:19] = g[18:21, 4:19] = True
    return ["".join("1" if v else "0" for v in r) for r in g]


def title_pieces(colours=(WHITE, WHITE)):
    """two short words in brick letters: [x, y, width, colour, storey, order of arrival]"""
    import atelier.themes.bricks as b

    P = []
    for word, y, c in zip(("Tea", "Line"), (18, 0), colours):
        g = b.word(word)
        P += b.pieces(g, -g.shape[1] // 2, y, c, 2)
    xs = [p[0] for p in P]
    for p in P:
        p[5] = float(min(1, 0.84 * (p[0] - min(xs)) / (max(xs) - min(xs)) + 0.10 * p[4]))
    return P


def outlines(P):
    """the outline of the brick letters, for the thread that writes them first: closed lines, from left to right"""
    P = [p for p in P if p[4] == 0]
    x0 = min(p[0] - p[2] / 2 for p in P) - 2
    y1 = max(p[1] for p in P) + 2
    k = 16
    m = np.zeros((int((y1 - min(p[1] for p in P) + 2) * k), int((max(p[0] + p[2] / 2 for p in P) + 2 - x0) * k)), np.uint8)
    for x, y, w, *_ in P:
        m[int((y1 - y - 0.5) * k) : int((y1 - y + 0.5) * k), int((x - w / 2 - x0) * k) : int((x + w / 2 - x0) * k)] = 255
    R = []
    for c in cv2.findContours(cv2.dilate(m, np.ones((7, 7), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0].astype(float)
        if len(c) < 30:
            continue
        q = np.c_[[np.convolve(np.r_[c[-9:, i], c[:, i], c[:9, i]], np.ones(9) / 9, "same")[9:-9] for i in (0, 1)]].T[::12]
        q = np.r_[q, q[:1]]
        R.append([[round(x0 + a / k, 2), round(y1 - z / k, 2)] for a, z in q])
    return sorted(R, key=lambda r: (0 if np.mean([p[1] for p in r]) > 6 else 1, min(p[0] for p in r)))


def figure(i, **more):
    """what bricks.silhouette() returns for the cut-out img/c<i>.png"""
    a = smoke_pictures.cutout(i)
    h, w = a.shape[:2]
    m = (cv2.GaussianBlur(a[..., 3], (0, 0), 1.2) > 140).astype(np.uint8)
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.2, True)[:, 0]
    return dict(img=f"img/c{i}_full.png", contour=[[round(float(x / w - 0.5) * w / h, 4), round(float(1 - y / h), 4)] for x, y in c], ap=w / h, **more)


def object_outline(shape):
    """side outline of a brick object of bricks/brick_objects_more.py, for the thread that traces it"""
    import brick_objects_more

    C = brick_objects_more.FORMS[shape]()
    x0 = min(c[0] for c in C) - 1
    k = 10
    m = np.zeros((int((max(c[2] for c in C) + 3) * 0.4 * k) + 8, (max(c[0] for c in C) - x0 + 3) * k), np.uint8)
    H = m.shape[0]
    for x, _, q in C:
        m[max(0, H - 4 - int((q + 1) * 0.4 * k)) : H - 4 - int(q * 0.4 * k), (x - x0) * k : (x - x0 + 1) * k] = 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    q = np.c_[[np.convolve(np.r_[c[-9:, i], c[:, i], c[:9, i]], np.ones(9) / 9, "same")[9:-9] for i in (0, 1)]].T[::8]
    q = np.r_[q, q[:1]]
    return [[[round(x0 + a / k, 2), round(max(0.2, (H - 4 - z) / k), 2)] for a, z in q]]


def city_sign(district="house"):
    """the city with a large brick sign on a wall: the "signboard" branch of bricks/city.py"""
    import atelier.themes.bricks as b

    G = b._dot_grid("Tea Time", 24, 800)
    y, x = np.where(G)
    G = G[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = G.shape
    step = min(104 / w, 27 / h)
    P = b.pieces(G, -w / 2, h, None)
    xs = [p[0] for p in P]
    for p in P:
        p[5] = float((p[0] - min(xs)) / (max(xs) - min(xs)))
    base = 14.5
    height = 4 * round((base + h * step + 4) / 4)
    look = dict(background=[WHITE, "#E4F0FB"], border=BLUE, letter=BLUE, glow=0.12, glow_pl=0.25)
    return dict(
        district=district,
        duration=4.8,
        signboard=dict(pieces=P, step=step, width=120, height=height, base=base + (height - base - 3 - h * step) / 2, plate="img/p1.png", pl=[90, 11], **look),
        written=[0.0, 2.0],
        emblem=sign(),
        blur=0.03,
        t=dict(drives=2.6, building=[-0.9, 1.7], panel=[9, 10], sharp=[9, 10], balls=[9, 10], dive=99),
        camera=[(0, (-96, -112, 13), (-50, 0, 24), 34), (2.0, (-24, -160, 24), (-8, 2, 32), 35), (4.8, (4, -158, 29), (0, 2, 33), 36)],
        stop=-22,
    )


@scenario
def city():
    cam = [(0, (-150, -92, 13), (-120, -10, 10), 38), (2.2, (-96, -112, 26), (-48, 10, 16), 36), (4.6, (-34, -150, 60), (-4, 26, 26), 38)]
    t = dict(drives=2.8, building=[0.5, 5.2], panel=[2.6, 5.9], sharp=[5.5, 7.0], balls=[4.4, 6.6], dive=7.8)
    return dict(photo="img/p1.png", nx=96, ny=54, colours="colours:img/p1.png:96x54", district="river", camera=cam, emblem=sign(), duration=9.0, t=t)


@scenario
def city_with_figurines():
    S = city_sign()
    S.update(
        duration=7.2,
        gag="hat",
        outfits=["dress", "suit"],
        written=[3.3, 5.3],
        thread=[2.7, 4.2],
        route=[(0, -128, 30), (3.0, -38, 30), (4.9, 6, 0), (99, 6, 0)],
        aperture=0.45,
    )
    S["t"] = dict(S["t"], drives=3.0, building=[-1.6, 3.4])
    S["cam2"] = [
        (0, (8, -52, 17), (-20, -24, 13.2), 50, 1),
        (2.6, (2, -50, 18.5), (-19.5, -24, 14), 50, 1),
        (4.8, (-9, -104, 15), (-1, 0, 25.5), 26.5, 0),
        (7.2, (0, -106, 17), (0, 2, 26.5), 26.5, 0),
    ]
    return S


@scenario
def mosaic():
    return dict(photo="img/p2.png", nx=32, ny=18, colours="colours:img/p2.png:32x18", duration=5.4, settle=2.9, sharp=2.8)


@scenario
def balloon_arch():
    L = [[0.3 + 0.05 * i, 0.8 - 0.07 * i, 0.03, (WHITE, "#9CCBF7", "#2B86EE")[i % 3], i / 8] for i in range(8)]
    return dict(photo="img/p1.png", nx=96, ny=54, background="colours:img/p2.png:96x54", balloons=L, duration=6.6, settle=4.4, sharp=4.5)


@scenario
def title():
    return dict(width=90, height=50, pieces=title_pieces(), duration=8.4, pose_end=6.0)


@scenario
def title_with_car():
    P = title_pieces()
    return dict(duration=12.6, pieces=P, contours=outlines(P), thread=[2.2, 6.0], built=[3.9, 7.6], raised=[7.9, 9.4])


@scenario
def display_cases():
    G = [dict(background=BLUE, wall=BLUE, fig=[figure(1), figure(2)]), dict(background=SKY, wall=SKY, fig=[figure(3, plinth=YELLOW)])]
    return dict(duration=6.0, groups=G, stops=[(0, 0.7), (1.2, 0.8), (4.0, 2.0), (6.0, 2.1)])


@scenario
def display_cabinet():
    L = [
        dict(fig=figure(i + 1), x=-39 + 11 * i, z=9.4, l=10, h=17.0, t=0.1 + 0.5 * i, background=[BLUE, "#2B7BE4"], icon=("star", "boat")[i]) for i in range(2)
    ]
    L.append(dict(fig=figure(3), x=-1.5, z=9.4, l=20, h=36.2, t=1.5, background=["#F7C948", YELLOW], icon="heart", ci=RED, scale=2.1, plinth=WHITE))

    def view(x, z, d, f=50, dx=0):
        return (x + dx, -d, z + 7.5), (x, 0, z + 6.0), f

    K = [
        (0, *view(-33, 9, 34)),
        (1.0, *view(-29.5, 12.2, 50, 50, -3)),
        (3.0, *view(-1.5, 17, 60, 50, -4)),
        (5.0, *view(0, 19, 142, 47)),
        (6.0, *view(0, 19, 138, 47)),
    ]
    return dict(duration=6.0, cells=L, cam=K, end=3.0, car=[3.0, 5.0, -78, -16])


@scenario
def fans():
    L = [f"img/p{i}.jpg" for i in range(1, 9)]
    cam = [
        (0, (-36, -40, 9), (-30, 0, 10), 40),
        (2.2, (-28, -66, 20), (-30, 0, 19.2), 45),
        (6.0, (28, -66, 20), (30, 0, 19.2), 45),
        (9.8, (0, -100, 22), (0, 0, 17), 34),
        (12.0, (2, -95, 21), (0, 0, 17.5), 34),
    ]
    return dict(
        duration=12.0,
        blades=[L[:4], L[4:]],
        round="img/p1.jpg",
        opens=[[1.7, 2.7], [5.2, 6.2]],
        built=[[0.2, 1.8, 3.2], [3.7, 5.3, 6.7], [8.2, 9.2, 10.4]],
        cam=cam,
    )


@scenario
def figurine_photo():
    return dict(duration=8.6, photo="img/p4.png", colours="colours:img/p4.png:96x54")


@scenario
def speech_objects():
    du = 6.0
    c0 = ((0, -48 * 50 / 36, 20.5), (0, 0, 20.5), 50)
    K = [(0, *c0), (0.6, *c0), (2.2, (15, -96, 25), (10.5, 0, 17.2), 44), (du, (5, -94, 23), (10.5, 0, 17.2), 44)]
    things = (("gift", (12, -10, 0), 0.2, 0.52, 1.0, 1.0), ("suitcase", (24.5, -10, 0), -0.1, 0.56, 2.0, 1.0))
    O = [dict(form=f, p=p, rz=rz, scale=e, t=t, du=d, effect=None, t2=t + d + 0.75, contour=object_outline(f)) for f, p, rz, e, t, d in things]
    moods = [(0, "smile", "smile", 0), (3.4, "oh", "smile", 25)]
    return dict(duration=du, video="video/%04d.jpg", nv=3, objects=O, mood=moods, place=((33.5, -14), (39.5, -14)), cam=K)


@scenario
def tiger_surprise():
    P = title_pieces(("#FA8A1C", WHITE))
    cam = [
        (0, (22, -84, 13), (0, -18, 13), 44),
        (2.2, (12, -74, 19), (-1, -14, 17), 46),
        (5.6, (4, -59, 24), (-4, -12, 17.5), 50),
        (7.6, (3, -122, 25), (0, 0, 26), 36),
        (14.5, (1.6, -59.5, 20.5), (-3.4, -12, 14.1), 50),
    ]
    S = dict(
        duration=14.5,
        pieces=P,
        contours=outlines(P),
        arrival=2.2,
        x0=-90,
        x1=19,
        heading=153,
        tornado=[1.7, 3.1, 4.5],
        comes_out=4.15,
        turn_around=2.8,
        laughs=2.3,
        face=52,
    )
    return dict(S, thread=[5.8, 8.2], built=[7.0, 9.8], scale=1.2, height=43.0, xl=0, cam=cam)


@scenario
def brick_lanterns():
    L = [(0.13, 0.13, 0.064, "#1550E0"), (0.09, 0.24, 0.07, "#22A6EE"), (0.82, 0.25, 0.05, "#FFF3DC")]
    return dict(photo="img/p3.png", lanterns=L, bulbs=[(0.2, 0.13), (0.33, 0.18), (0.5, 0.24)], duration=8.0, light_up=4.6, sharp=5.3)


@scenario
def brick_lantern_garland():
    P = [dict(img=f"img/p{i + 1}.jpg", colour=("#F4E9D2", "#2C86E8", "#2FB4CF")[i % 3]) for i in range(3)]
    cam = [(0, -21.0, 58, -8, 46, -14), (3.0, 3.15, 62, 1, 46, 5), (6, 33.6, 62, -2, 46, 6)]
    close = [(0, (24, -24, 19), (-1, 0, 16), 34), (6, (21, -26, 18), (-1, 0, 18), 36)]
    return dict(duration=6.0, photos=P, light_up=[0.4 + 1.42 * i for i in range(3)], thread_speed=16.0, thread0=6.0, cam=cam, switch=[4.0, 5.0], close_up=close)


@scenario
def brick_car_street():
    return dict(duration=5.4, rise=4.6, drives=5.3, end=WHEELS)


@scenario
def brick_car_profile():
    return dict(duration=0.01)


# ---------- paper and thread (arguments read by paper/paper_studio.py; times in seconds, 30 frames per second)
def exported(P):
    """cut-paper pieces as the scenes read them"""
    import cutout_drawings as d

    return d.export({"background": [], "layers": [dict(t="F", p=P)]})["layers"][0]["p"]


def spread():
    """a small double page of the pop-up book: ground, three V-folds, one spring flap"""
    import cutout_drawings as d

    hills = [d.pc(d.crest(-2.15, 2.15, [(-2.15, 0.40), (-1.0, 0.42), (0.3, 0.45), (2.15, 0.53)], 2, 0.03), "jade", 0.02)]
    bush = d.move(d.bush(0.8, 0.30, "fir", 0, 0), -1.0, 0)
    waves = [d.pc(d.wave(-2.15, 2.15, 0.12, 17, 0.035, 1), "sea", 0)]
    ground = [d.pc(d.box(-2.3, -0.95, 2.3, 0.95), "water", 0, e=0.004)]
    lotus = d.animate(d.lotus(0.3), dx=0.05, dy=0.006, rot=1.8, per=3.4, ph=0.0, piv=[0, 0])
    layers = [
        dict(t="S", p=ground),
        dict(t="V", y=0.78, phi=82, k=-1, p=hills),
        dict(t="V", y=0.40, phi=83, k=-1, p=bush),
        dict(t="V", y=0.05, phi=83, k=1, p=waves),
        dict(t="F", x=-1.2, y=-0.16, yaw=3, ang=84, when=0.18, p=lotus),
    ]
    return d.export({"background": ["water", "water"], "layers": layers})


@scenario
def popup_book():
    du = 7.4
    cam = [
        [0, [-0.5, -4.7, 3.5], [0, 0.0, 0.25], 40],
        [2.0, [-0.35, -5.05, 2.75], [-0.02, 0.05, 0.38], 42],
        [du - 1.9, [0.12, -4.9, 2.35], [0.02, 0.0, 0.38], 42],
        [du, [0.5, -4.4, 2.1], [0.45, -0.1, 0.4], 42],
    ]
    photo = dict(img="img/p3.jpg", x=1.42, y=-0.60, w=1.16, yaw=-8, ang=77, when=0.30)
    return dict(table="#23474A", after=spread(), photo=photo, dive=[du - 2.35, du - 0.16], page=[0.0, 1.75], cam=cam)


@scenario
def paper_toys_accordion():
    W, k, du = 1.18, 3, 6.0
    step = W * np.cos(np.radians(24))
    cam = [[0, [step * 0.55, -3.3, 1.0], [step * 0.75, 0, 0.56], 42], [du, [step * (k - 0.85), -3.3, 1.0], [step * (k - 1.0), 0, 0.56], 42]]
    S = dict(mode="accordion", table="#8C5A34", w=W, h=1.12, images=[f"img/p{i}.jpg" for i in (1, 2, 3)], ratios=[16 / 9] * 3)
    return dict(S, opening=24, delay=0.33, unfold=1.2, start=-0.4, glow=0.6, aperture=3.5, cam=cam)


@scenario
def paper_toys_flaps():
    import cutout_drawings as d

    du = 7.6
    motif = exported([d.pc(d.disc(0, -0.18, 0.12, 8), "saffron", 0)])
    C = []
    for i, c in enumerate(("jade", "vermilion", "sea")):
        C.append(
            dict(
                x=(i % 3 - 1) * 1.42,
                y=0.47,
                w=1.24,
                img=f"img/p{i + 1}.jpg",
                when=0.8 * (1 + i),
                colour=d.C[c],
                back=d.C["straw"],
                bottom=False,
                motif=motif,
                finale=i == 2,
            )
        )
    cam = [[0, [-0.35, -2.3, 3.9], [-0.1, -0.03, 0], 42], [du - 2.0, [0.35, -2.0, 3.9], [0.1, -0.03, 0], 42], [du, [0.9, -1.6, 3.0], [0.9, -0.3, 0], 42]]
    return dict(mode="flaps", table="#7A2F28", page=[4.5, 2.35], cells=C, cam=cam, dive=[du - 2.0, du - 0.16], aperture=6.0)


@scenario
def paper_toys_wheel():
    import cutout_drawings as d

    du, w, Ra, Rd = 7.6, 1.04, 1.22, 1.56
    disc = [d.pc(d.disc(0, 0, Rd, 40), "saffron", -0.016), d.pc(d.disc(0, 0, Rd - 0.05, 40), "cream", -0.003, e=0.005)]
    h = w * 9 / 16
    window = d.box(-w / 2, Ra - h / 2, w / 2, Ra + h / 2)
    card = d.box(-1.36, -0.72, 1.36, 1.64).buffer(0.06)
    front = [d.pc(card.difference(window.buffer(0.004)), "forest", 0.05, e=0.03), d.pc(d.disc(0, 0, 0.055), "gold", 0.08, e=0.03)]
    cam = [[0, [-0.45, -3.0, 1.15], [0, 0.1, 0.84], 42], [3.8, [-0.05, -2.65, 1.12], [0, 0.12, 0.86], 42], [du, [0.15, -2.2, 1.15], [0, 0.15, 1.06], 42]]
    S = dict(
        mode="wheel",
        table="#2F4A3C",
        w=w,
        radius=Ra,
        images=[f"img/p{i}.jpg" for i in (1, 2, 3, 4)],
        finale=3,
        ground=-0.78,
        disc=exported(disc),
        face=exported(front),
    )
    return dict(S, lean=80, bottom=0.0, notches=[1.5, 3.0, 4.5], cam=cam, dive=[du - 2.0, du - 0.16], aperture=6.0)


@scenario
def paper_toys_flipbook():
    cam = [[0, [-0.4, -4.8, 3.4], [0, 0.0, 0.3], 40], [4.0, [-0.2, -5.0, 2.5], [0.0, 0.05, 0.55], 42]]
    return dict(mode="folio", table="#23302F", w=1.6, h=0.9, ratio=16 / 9, images=[f"img/p{i}.jpg" for i in range(1, 9)], rate=6, cam=cam)


@scenario
def thread_sculpture():
    n = 60
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    threads = [
        [round(float(v), 4) for v in (0.7 * np.cos(u), -0.3, 0.4 * np.sin(u), 0.3 * np.cos(u + 1.2), 0.3, 0.6 * np.sin(u + 1.2))]
        + [i % 6, round(0.05 + 2.0 * i / n, 3)]
        for i, u in enumerate(a)
    ]
    red = [[round(float(0.75 * np.cos(u)), 4), -0.3, round(float(0.45 * np.sin(u)), 4)] for u in np.linspace(0, 2 * np.pi, 120)]
    cam = [
        [0, -56, 4, 1.7, [-0.5, 0, -0.2], 35],
        [1.5, -34, 12, 2.7, [-0.1, 0, -0.1], 38],
        [3.0, 12, 14, 5.4, [0, 0, -0.34], 45],
        [5.2, 26, 12, 4.7, [0, 0, 0], 45],
        [8, 26, 10, 4.7, [0, 0, 0], 45],
    ]
    return dict(threads=threads, red=red, red_t=[0.1, 3.0], photo="img/p4.jpg", weave=[4.5, 5.75], dive=[4.95, 7.0], cam=cam)


@scenario
def thread_writing():
    u = np.linspace(0, 1, 80)
    strokes = [
        [[round(float(-2 + 4 * v), 4), round(float(0.6 * np.sin(6 * v)), 4), 0.03] for v in u],
        [[round(float(-1 + 2 * v), 4), round(float(-0.8 + 0.2 * np.cos(5 * v)), 4), 0.03] for v in u],
    ]
    cam = [[0, [-1.5, -2.2, 4.6], [-1.5, 0.05, 0], 50], [3.6, [-0.5, -2.4, 6.2], [-0.5, 0, 0], 50], [7.2, [0, -1.9, 8.4], [0, 0.0, 0], 50]]
    return dict(silk="img/p1.jpg", strokes=strokes, start=0.2, end=6.4, cam=cam, aperture=5.0)


@scenario
def thread_flight():
    P = [dict(img="img/p1.jpg", w=1.6, h=0.9, hold=1.0), dict(img="img/p2.jpg", w=1.6, h=0.9, hold=1.5)]
    return dict(photos=P, flight=1.2, clouds=["img/c1.png", "img/c2.png"], nb=6)


@scenario
def silk_fans():
    L = [f"img/p{i}.jpg" for i in range(1, 9)]
    A = [[0, 0, 0, 0], [4.2, 0, 0, 0], [5.1, -2.9, 0, -9], [15.6, -1.0, 0, -4.5]]
    B = [[0, 2.9, 0, 9], [4.2, 2.9, 0, 9], [5.1, 0, 0, 0], [15.6, 1.0, 0, 4.5]]
    E = [dict(blades=L[:4], y=0.0, step=15.9, t0=0.3, t1=1.2, tilt=A), dict(blades=L[4:], y=0.14, step=15.9, t0=4.8, t1=5.7, tilt=B, direction=-1)]
    cam = [
        [0, [0, -4.6, 0.70], [0, 0, 0.66], 50],
        [1.4, [0, -3.42, 0.96], [0, 0, 0.93], 50],
        [9.8, [0, -6.7, 0.60], [0, 0, 0.46], 50],
        [15.6, [0, -6.05, 0.62], [0, 0, 0.50], 50],
    ]
    disc = dict(img="img/p1.jpg", r=0.47, y=-0.22, journey=[[0, 0, -2.4, 0], [10.2, 0, -2.4, -20], [11.4, 0, 0.30, 0], [15.6, 0, 0.32, 1.5]])
    return dict(R=1.45, half=8.05, tex=[0.26, -0.08, 1.47], background_colour="#8FC0EE", link=[9.0, 10.8], sag=0.42, fans=E, round=disc, cam=cam, aperture=5.6)


@scenario
def paper_tunnel_box():
    rings = [[1.0, 1.2, 0.7, 4.2, 2.6, "#3F8FE6", 9], [2.6, 1.0, 0.6, 4.2, 2.6, "#1C4FB0", 11]]
    layers = [dict(img="img/c1.png", w=0.8, h=1.2, y=1.8, x=-1.1, z=-0.5, turn=2.0)]
    thread = [[round(float(x), 4) for x in (0.3 * np.sin(v), v, 0.1 * np.cos(2 * v))] for v in np.linspace(-3.0, 5.5, 40)]
    cam = [[0, [0, -5.0, 0.1], [0, 0, 0], 40], [3.0, [0, -2.0, 0.05], [0, 4, 0], 45]]
    return dict(
        photo="img/p2.jpg", photo_w=3.2, photo_y=6.0, rings=rings, planes=layers, lamps=[[1.8, 30, [1, 0.9, 0.7]]], thread=thread, cam=cam, dive=[3.0, 5.0]
    )


@scenario
def revolving_lantern():
    turn = [[0, 560], [3.0, 1.5], [4.35, -2], [4.8, -43.5], [8.0, -360]]
    cam = [
        [0, [1.5, -3.3, -0.75], [0.1, -1.2, 0.35], 32],
        [1.6, [0.5, -5.4, 0.7], [0, -1.2, 0.25], 42],
        [3.2, [0, -4.3, 0.08], [0, -1.38, 0.0], 50],
        [8.0, [-0.9, -7.6, 1.2], [0, -1.2, 0.36], 45],
    ]
    return dict(faces=[f"img/p{i}.jpg" for i in range(1, 9)], pw=1.14, ph=1.0, table=-1.30, turn=turn, cam=cam, aperture=2.4)


@scenario
def pleated_lanterns():
    L = [
        dict(img="img/p5.jpg", colour="#F4EEE2", x=-1.30, y=0, r=0.56, z=[[0, -1.0], [30, 14.6]], opens=0.2),
        dict(img=None, colour="#4E9FEA", x=1.32, y=0.35, r=0.56, z=[[0, -1.45], [30, 14.15]], opens=0.4),
    ]
    return dict(
        lanterns=L,
        water=-2.6,
        crowd=10,
        threads=1,
        cam=[[0, [-0.75, -4.4, -0.9], [-0.75, 0, -0.75], 45], [3.0, [-0.25, -6.5, 0.05], [0, 0, 0], 50]],
        aperture=3.2,
    )


# ---------- light (lib/bl_setup.py: frame_list_args): one value per frame, N frames
@scenario
def balloon_tunnel():
    A = [dict(y=j * 7.0, img=f"img/p{j + 1}.jpg", mask="img/mask.png", l=2.4, h=1.35, x=0, lum=[0.9] * N, vis=[1.0] * N) for j in range(2)]
    return dict(arches=A, cam=[[0.2, -4.5 + 0.05 * i, 1.4, 0.06, 1.0, 1.25, 26.0, 4.0, 4.2, 0.0] for i in range(N)], radius=2.15, height=3.75, lamps=40)


@scenario
def lantern_field():
    P = [
        dict(
            x=1.15,
            y=0.0,
            z=0.02,
            l=3.4,
            h=2.55,
            angle=-0.16,
            imgs=["img/p1.jpg", "img/p2.jpg"],
            mask="img/mask.png",
            pose=[[0.5]] * N,
            lum=[1.0] * N,
            vis=[1.0] * N,
        )
    ]
    return dict(photos=P, cam=[[-0.9, -4.1 + 0.05 * i, 1.5, 1.1, 0.1, 1.46, 30.0, 3.2, 3.7, 0.0] for i in range(N)], start=-3.2, holes=[[-1.6, 1.6]])


@scenario
def glass_bubbles():
    ap = 16 / 9
    layers = [dict(img="img/p6.jpg", mask=None, z=3.0, ap=ap), dict(img="img/p7.jpg", mask="img/mask.png", z="img/z_bubble.npy", ap=ap)]
    B = [dict(c=[0, 0, 0.2], yaw=0.0, f=0.8, ground="water", decor=dict(confetti=12), layers=layers)]
    cam = [[0.3 + 0.02 * i, -4.2, 0.4, 0, 0, 0.2, 34.0, 0, 0, 2.4, 4.0, 0] for i in range(N)]
    one = [[1.0] * N]
    return dict(pullback=0.86, dust=5, stars=30, bubbles=B, cam=cam, glass=one, lum=one, sharp=one, floating=one, tau=[0.0] * N, water=-1.75)


@scenario
def photo_relief():
    ap = 16 / 9
    layers = [
        dict(img="img/p8.jpg", mask=None, z="img/z_far.npy", ap=ap, bleed=0.2),
        dict(img="img/p1.jpg", mask="img/mask.png", z="img/z_near.npy", ap=ap),
    ]
    full = [[1.0, 1.0, 1.0]] * N
    lamp = dict(size=0.45, rgb=[1, 0.97, 0.92], path=[[-0.35, 3.5, 0.55, 27.0, 0.05, 5.0, -0.12]] * N)
    return dict(
        relief=dict(layers=layers, f=1.0), cam=[[0.05 * i, 0.3, 0, 0.01, 0, 1.0, 0, 0, 8.0, 5.0] for i in range(N)], ambience=[full, full], lights=[lamp]
    )


# ---------- terrain, temples, bridge (lib/bl_setup.py: frame_range_args): the frame is the time unit
def flight(**more):
    """a flight over the sample massif, on a coarse terrain"""
    G = nepal("A_gorge")
    S = {k: G[k] for k in ("data", "sun", "sun_colour", "sky", "mist", "camera", "thread", "width", "thread_strength", "thread_colour", "clearance")}
    return dict(S, mesh=8, **more)


@scenario
def real_terrain():
    return flight()


@scenario
def real_terrain_mist():
    G = nepal("A_gorge")
    return flight(low_mist=G["low_mist"], physical_sky=G["physical_sky"])


@scenario
def real_terrain_towers():
    F = nepal("F_towers")
    return flight(camera=F["camera"], thread=F["thread"], towers=F["towers"], boldness=F["boldness"], towers_colour=F["towers_colour"])


@scenario
def real_terrain_bus():
    E = nepal("E_bus1")
    S = {k: E[k] for k in ("sun", "sun_colour", "sky", "mist", "data", "roadway", "water", "altitude_bands", "clearance", "monotone", "shutter")}
    return dict(S, mesh=8, near=3.0, camera=[E["camera"][0], E["camera"][4]], bus=dict(size=E["bus"]["size"], pos=E["bus"]["pos"][:5]))


def landscape_base(**more):
    """the sample massif seen by terrain/landscape.py, on a coarse terrain"""
    G = nepal("A_gorge")
    return dict(data=G["data"], camera=G["camera"], mesh=8, sun=[118, 30, 4.6], sky=dict(altitude=3500, haze=0.7, strength=0.2), clearance=0.004, **more)


@scenario
def landscape():
    """the ground from close: fine relief and pebbles, a real material, fresh scoria, a text on the ground, lava that
    advances, a plume and its glow, birds, letters on posts, a layer of clouds, aerial perspective, dusk"""
    c = [-1.5, -7.8]
    return landscape_base(
        detail=dict(centre=c, radius=0.4, step=8, roughness=1.2, pebbles=60),
        materials=[dict(name="aerial_rocks_02", tile=0.5, strength=0.5, relief=1.0, tint=0.3)],
        scoria=dict(centre=c, radius=1.0, edge=0.3),
        ground_writing=[dict(image="img/writing.png", centre=[-1.2, -8.2], width=1.5, heading=20)],
        lava=dict(
            centre=c, radius=0.2, flows=[[c, [-2.2, -8.6], [-2.6, -9.4]]], width=0.08, strength=40, advance=[[0, 0.2], [80, 1.0]], edge=0.5, thickness=0.01
        ),
        plume=dict(centre=[*c, 3.4], height=2.0, radius=0.3, density=0.5, wind=[0.3, 0.1], glow=3.0),
        birds=[dict(image=0, **{"from": [-2.0, -8.5]}, spread_km=0.1, count=12, heading=200)],
        bombs=dict(centre=[*c, 3.5], bursts=[30], count=12),
        signs=[dict(text="AB", centre=[-2.0, -8.6], height=0.1, face=200)],
        clouds=dict(base=4.6, height=0.6, coverage=0.4),
        air=dict(range=45, colour=[0.5, 0.6, 0.8]),
        fill_light=[300, 25, 0.2],
        night=0.3,
        shutter=0.3,
    )


@scenario
def landscape_water():
    """a flooded valley: shore, wind, chop and a simulated swell; plunging view, north up, frames with a transparent sky,
    the sun and the exposure that move during the shot"""
    return landscape_base(
        water=dict(
            level=3.2,
            wind=70,
            chop=1.0,
            shore=[0.1, 0.3, 0.3],
            cox=6.0,
            ocean=dict(centre=[-2.6, -9.0], repeat=2, resolution=8, wave=1.0, wind=7.0, from_frame=10),
        ),
        transparent_sky=True,
        north_up=True,
        exposure=[[0, 0.0], [80, -0.5]],
        sun_keys=[[0, 118, 30], [80, 122, 24]],
        haze=dict(height=3.6, density=0.03),
    )


ROAD = [[6.49, -28.42], [6.69, -28.5], [6.87, -28.6], [7.06, -28.7], [7.23, -28.82]]  # an invented road at the bottom of a valley, 1.06 km high


def on_the_road(**more):
    """a camera 16 m behind a vehicle of blender/vehicles/, two metres above the road"""
    camera = [[0, 6.8834, -28.6035, 1.068, 6.896, -28.614, 1.0645, 34], [80, 6.8834, -28.6035, 1.070, 6.896, -28.614, 1.0645, 30]]
    detail = dict(centre=[6.88, -28.6], radius=0.2, step=4, roughness=0.5, pebbles=200, sizes=[0.1, 0.8])
    light = dict(mesh=8, near=0.0008, clearance=0.0015, detail=detail)
    return dict(data="annapurna", camera=camera, **light, **more)


@scenario
def landscape_road():
    """a coach on an asphalt road, grass, dry trees, a hedge, a fence, a power line, a thicket, and a small crater beside the road"""
    return on_the_road(
        road=dict(pts=ROAD, surface="asphalt", half_width=3.1, colour=[0.2, 0.15, 0.11]),
        vehicles=[dict(kind="bus", s=[0.44, 0.45])],
        roadside=dict(
            around=[[6.896, -28.614]],
            grass=300,
            trees=8,
            foliage=[0.5, 0],
            tree_height=[3, 6],
            hedge=0.1,
            hedge_step=30,
            fence=5.6,
            poles=45,
            thickets=[dict(centre=[6.92, -28.60], radius=0.02, count=10, grass=40)],
        ),
        pit=dict(centre=[6.80, -28.72], radius=0.03, depth=0.02),
        sun=[200, 45, 4.0],
        air=dict(range=45, colour=[0.5, 0.6, 0.8]),
    )


@scenario
def landscape_night_track():
    """a pick-up braking on a track at night: headlights, tail lights, dust, stars, the camera of somebody who follows, and its flash"""
    eye = [-6.4, -0.2, 1.65]
    return on_the_road(
        road=dict(pts=ROAD, surface="dirt", half_width=2.6),
        vehicles=[
            dict(
                kind="pickup",
                s=[0.44, 0.45],
                right=0.15,
                bumps=1.8,
                lights=dict(headlights=2.6, brakes=[[0, 0.3], [30, 0.5]]),
                viewpoint=dict(pos=eye, towards=[-3.4, -0.1, 1.3], focal=24, share=[[20, 0], [60, 1]], flash=[[38, 0], [40, 60], [42, 0]]),
            )
        ],
        dust=dict(colour=[0.8, 0.66, 0.5], density=0.9, length=42, setback=5.6),
        hdri=dict(name="qwantani_dusk_2_puresky", turn=40, strength=0.055, stars=1.2),
        sun=[120, 48, 0.0065],
        night=0.35,
        exposure=1.6,
    )


@scenario
def landscape_boats():
    """a ferry and a small boat with their wakes in a channel dug across the same valley, and a few mangroves on its banks"""
    level = 1.062
    return dict(
        data="annapurna",
        camera=[[0, 6.93, -28.66, 1.074, 6.87, -28.6, 1.065, 30], [80, 6.92, -28.65, 1.074, 6.87, -28.6, 1.065, 30]],
        mesh=8,
        near=0.0008,
        clearance=0.0015,
        detail=dict(centre=[6.88, -28.6], radius=0.2, step=4, roughness=0.3),
        channel=dict(pts=ROAD, half_width=19, level=level),
        water=dict(level=level, wind=70, chop=0.6, shore_width=0.2),
        vehicles=[
            dict(kind="ferry", pos=[[6.87, -28.6, 118]], level=level),
            dict(kind="boat", pos=[[6.9, -28.616, 118]], level=level, passengers=3, name="AB"),
        ],
        roadside=dict(around=[[6.87, -28.6]], mangroves=40, water_level=level),
        sun=[200, 45, 4.0],
    )


@scenario
def lava_pit():
    """a small invented pit: its profile, a hill beyond the rim, one rock material, a sky, a lake narrower than the default"""
    profile = [
        [1200, -30],
        [600, -12],
        [200, -2],
        [135, 2],
        [120, 1],
        [112, -10],
        [104, -40],
        [90, -55],
        [60, -70],
        [45, -78],
        [40, -95],
        [38, -110],
        [30, -118],
    ]
    return dict(
        profile=profile,
        rim_radius=120,
        far_hills=[dict(azimuth=80, width=0.3, height=60, radius=560, spread=230)],
        materials=[["aerial_rocks_02", 6.0, 0.5, 0.4]],
        lake=dict(half_size=42),
        sky=dict(name="qwantani_dusk_2_puresky.hdr", turn=200, strength=0.5),
        camera=[[0, 0, -150, 14, 0, 18, -40, 25, 0], [20, 3, -70, 6, 0, 8, -90, 25, -4], [39, 0, -2, -100, 0, 0, -108, 26, -20]],
        quality=0.05,
    )


@scenario
def scale_model():
    O = nepal("O_model")
    return dict(O, camera=O["camera"][:4], smooth=6)


@scenario
def standing_title():
    T = nepal("T1")
    return dict(
        camera=T["camera"],
        title=dict(mesh="img/title_mesh.npz", pos=T["title"]["pos"], height=T["title"]["height"], az=184, sky="{DATA}/skies/belfast_sunset_puresky.hdr"),
    )


@scenario
def temple():
    C = nepal("C_climb")
    C.update(photos=[f"img/p{i}.jpg" for i in (1, 2, 3, 4)], mountain="img/mountain.png", prayer_wheels=2)
    return C


@scenario
def temple_realistic():
    R = nepal("R_climb")
    for k in ("wheels", "sheets"):
        R.pop(k)
    R.update(
        photos=[f"img/p{i}.jpg" for i in (1, 2, 3, 4)],
        wheel_photos={"2": "img/p5.jpg"},
        mountain="img/mountain.png",
        prayer_wheels=2,
        rock_mesh=160,
        smoothing=1,
    )
    R["camera"] = [R["camera"][0], R["camera"][-1]]
    return R


@scenario
def suspension_bridge():
    P = nepal("P_bridge")
    n = 4
    S = dict(x=P["x"], z=P["z"][:n], prints=[t[:2] for t in P["prints"][:n]], images=["p1", "p2"], width=P["width"], height=P["height"])
    return dict(S, camera=P["camera"][:n], entry=0, exit=n, sun=P["sun"])


@scenario
def prints_on_sand():
    """two prints on a small square of sand: one lying there, one that falls and raises dust; a crack of lava that advances and lights them"""
    return dict(
        hdri=dict(name="qwantani_dusk_2_puresky", turn=40, strength=0.6),
        sun=[250, 12, 3.0],
        size=1.2,
        mesh=120,
        sand=[dict(name="burned_ground_01", tile=0.9)],
        prints=[
            dict(image="img/p1.jpg", pos=[-0.12, 0.05], angle=12, size=0.15),
            dict(image="img/p2.jpg", pos=[0.14, -0.04], angle=-20, size=0.15, lands=8, **{"from": [0.2, -0.2, 0.5]}),
        ],
        lava=dict(path=[[-0.5, -0.2], [0.0, 0.0], [0.5, 0.15]], width=0.02, advance=[[0, 0.2], [20, 1.0]], lamp=2.0),
        camera=[[0, 0.0, -0.6, 0.35, 0.0, 0.0, 0.0, 35, 0], [20, 0.05, -0.5, 0.3, 0.0, 0.0, 0.0, 35, 0]],
        aperture=5.6,
    )


# ---------- scenes with their own file
@scenario
def board_game():
    n = 4
    pawns = [[[100 + 60 * k + 5 * f, 120, 0.0, 0.0, 0.3 * k, 1.0] for k in range(3)] for f in range(n)]
    return dict(
        board="img/board", W=480, H=270, n=n, pawns=pawns, die=[None, [240, 135, 0.2, 1, 0, 0, 0], [250, 140, 0.1, 0.92, 0.38, 0, 0], None], rank=[0, 3, 7, 12]
    )


@scenario
def figures():
    """a slab with a hole and one bone that swings"""

    def ring(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    bone = dict(n="arm", a=[0.5, 0.5], b=[0.5, 0.3], parent=None, sig=0.05, amp=10.0, per=3, ph=0.0, tx=0.0, ty=0.0, pt=3, bend=0.0)
    return dict(w=400, h=300, images=2, ground=0.85, polys=[[ring(0.2, 0.3, 0.8, 0.8), ring(0.4, 0.5, 0.6, 0.6)]], bones=[bone], output="out/figures/")


BRICK_SCENES = {
    "city",
    "city_with_figurines",
    "mosaic",
    "balloon_arch",
    "title",
    "title_with_car",
    "display_cases",
    "display_cabinet",
    "fans",
    "figurine_photo",
}
BRICK_SCENES |= {"speech_objects", "tiger_surprise", "brick_lanterns", "brick_lantern_garland", "brick_car_street", "brick_car_profile"}


def rounded(v):
    """floats cut to 5 decimals: shorter files"""
    if isinstance(v, float):
        return round(v, 5)
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [rounded(x) for x in v]
    return v


if __name__ == "__main__":
    for name in sys.argv[1:] or SCENARIOS:
        S = SCENARIOS[name]()
        if name in BRICK_SCENES:
            S["fps"] = 30  # what the themes add; the toolbox would take 25
        with open(f"{HERE}/{name}.json", "w") as f:
            json.dump(rounded(S), f, separators=(",", ":"))
            f.write("\n")
        print(f"{name}.json", os.path.getsize(f"{HERE}/{name}.json"))
