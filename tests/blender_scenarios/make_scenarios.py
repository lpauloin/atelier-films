"""make_scenarios.py: writes the smoke scenarios of the Blender scenes, the .json files of this folder.

    python tests/blender_scenarios/make_scenarios.py [name…]

One scenario per scene, as small as the scene accepts: the aim is "the script starts, builds its scene and writes a
frame", not a beautiful picture. The files are kept in the repository; this script is only run again when a scene gains
a required key. tests/test_blender_scenes.py says which script reads which scenario.

Where the values come from: the terrain flights, the temples, the bridge and the titles are cut down from the scenarios
of examples/nepal/scenes/; the brick, paper and thread scenarios follow what the styles write (atelier/themes/bricks.py,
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
os.environ.setdefault("ATELIER_PROJECT", tempfile.mkdtemp(prefix="atelier-scenarios-"))  # the styles want a film folder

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
BLEU, CIEL, BLANC, ROUGE, JAUNE = "#1467D8", "#5DB4F2", "#F5F8FB", "#C8141E", "#F7B80F"
WHEELS = dict(roue_av=(0.199, 0.744), roue_ar=(0.790, 0.742))  # centres of the wheels of the real car in its photo


def sign():
    """a 23 x 23 grid of studs for the sign on the house"""
    g = np.zeros((23, 23), bool)
    g[2:21, 4:7] = g[2:21, 16:19] = g[2:5, 4:19] = g[10:13, 4:19] = g[18:21, 4:19] = True
    return ["".join("1" if v else "0" for v in r) for r in g]


def title_pieces(colours=(BLANC, BLANC)):
    """two short words in brick letters: [x, y, width, colour, storey, order of arrival]"""
    import atelier.themes.bricks as b

    P = []
    for word, y, c in zip(("Tea", "Line"), (18, 0), colours):
        g = b.mot(word)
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

    C = brick_objects_more.FORMES[shape]()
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


def city_sign(district="maison"):
    """the city with a large brick sign on a wall: the "enseigne" branch of bricks/city.py"""
    import atelier.themes.bricks as b

    G = b._tramer("Tea Time", 24, 800)
    y, x = np.where(G)
    G = G[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = G.shape
    pas = min(104 / w, 27 / h)
    P = b.pieces(G, -w / 2, h, None)
    xs = [p[0] for p in P]
    for p in P:
        p[5] = float((p[0] - min(xs)) / (max(xs) - min(xs)))
    base = 14.5
    haut = 4 * round((base + h * pas + 4) / 4)
    look = dict(fond=[BLANC, "#E4F0FB"], bord=BLEU, lettre=BLEU, lueur=0.12, lueur_pl=0.25)
    return dict(
        quartier=district,
        duree=4.8,
        enseigne=dict(pieces=P, pas=pas, larg=120, haut=haut, base=base + (haut - base - 3 - h * pas) / 2, plaque="img/p1.png", pl=[90, 11], **look),
        ecrit=[0.0, 2.0],
        signe=sign(),
        flou=0.03,
        t=dict(roule=2.6, batir=[-0.9, 1.7], panneau=[9, 10], net=[9, 10], boules=[9, 10], plonge=99),
        camera=[(0, (-96, -112, 13), (-50, 0, 24), 34), (2.0, (-24, -160, 24), (-8, 2, 32), 35), (4.8, (4, -158, 29), (0, 2, 33), 36)],
        arret=-22,
    )


@scenario
def city():
    cam = [(0, (-150, -92, 13), (-120, -10, 10), 38), (2.2, (-96, -112, 26), (-48, 10, 16), 36), (4.6, (-34, -150, 60), (-4, 26, 26), 38)]
    t = dict(roule=2.8, batir=[0.5, 5.2], panneau=[2.6, 5.9], net=[5.5, 7.0], boules=[4.4, 6.6], plonge=7.8)
    return dict(photo="img/p1.png", nx=96, ny=54, couleurs="colours:img/p1.png:96x54", quartier="fleuve", camera=cam, signe=sign(), duree=9.0, t=t)


@scenario
def city_with_figurines():
    S = city_sign()
    S.update(
        duree=7.2,
        gag="chapeau",
        tenues=["robe", "costume"],
        ecrit=[3.3, 5.3],
        fil=[2.7, 4.2],
        route=[(0, -128, 30), (3.0, -38, 30), (4.9, 6, 0), (99, 6, 0)],
        diaph=0.45,
    )
    S["t"] = dict(S["t"], roule=3.0, batir=[-1.6, 3.4])
    S["cam2"] = [
        (0, (8, -52, 17), (-20, -24, 13.2), 50, 1),
        (2.6, (2, -50, 18.5), (-19.5, -24, 14), 50, 1),
        (4.8, (-9, -104, 15), (-1, 0, 25.5), 26.5, 0),
        (7.2, (0, -106, 17), (0, 2, 26.5), 26.5, 0),
    ]
    return S


@scenario
def mosaic():
    return dict(photo="img/p2.png", nx=32, ny=18, couleurs="colours:img/p2.png:32x18", duree=5.4, pose=2.9, net=2.8)


@scenario
def balloon_arch():
    L = [[0.3 + 0.05 * i, 0.8 - 0.07 * i, 0.03, (BLANC, "#9CCBF7", "#2B86EE")[i % 3], i / 8] for i in range(8)]
    return dict(photo="img/p1.png", nx=96, ny=54, fond="colours:img/p2.png:96x54", ballons=L, duree=6.6, pose=4.4, net=4.5)


@scenario
def title():
    return dict(larg=90, haut=50, pieces=title_pieces(), duree=8.4, fin_pose=6.0)


@scenario
def title_with_car():
    P = title_pieces()
    return dict(duree=12.6, pieces=P, contours=outlines(P), fil=[2.2, 6.0], bati=[3.9, 7.6], dresse=[7.9, 9.4])


@scenario
def display_cases():
    G = [dict(fond=BLEU, mur=BLEU, fig=[figure(1), figure(2)]), dict(fond=CIEL, mur=CIEL, fig=[figure(3, socle=JAUNE)])]
    return dict(duree=6.0, groupes=G, arrets=[(0, 0.7), (1.2, 0.8), (4.0, 2.0), (6.0, 2.1)])


@scenario
def display_cabinet():
    L = [dict(fig=figure(i + 1), x=-39 + 11 * i, z=9.4, l=10, h=17.0, t=0.1 + 0.5 * i, fond=[BLEU, "#2B7BE4"], icone=("etoile", "bateau")[i]) for i in range(2)]
    L.append(dict(fig=figure(3), x=-1.5, z=9.4, l=20, h=36.2, t=1.5, fond=["#F7C948", JAUNE], icone="coeur", ci=ROUGE, ech=2.1, socle=BLANC))

    def view(x, z, d, f=50, dx=0):
        return (x + dx, -d, z + 7.5), (x, 0, z + 6.0), f

    K = [
        (0, *view(-33, 9, 34)),
        (1.0, *view(-29.5, 12.2, 50, 50, -3)),
        (3.0, *view(-1.5, 17, 60, 50, -4)),
        (5.0, *view(0, 19, 142, 47)),
        (6.0, *view(0, 19, 138, 47)),
    ]
    return dict(duree=6.0, cases=L, cam=K, fin=3.0, voiture=[3.0, 5.0, -78, -16])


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
        duree=12.0, lames=[L[:4], L[4:]], rond="img/p1.jpg", ouvre=[[1.7, 2.7], [5.2, 6.2]], bati=[[0.2, 1.8, 3.2], [3.7, 5.3, 6.7], [8.2, 9.2, 10.4]], cam=cam
    )


@scenario
def figurine_photo():
    return dict(duree=8.6, photo="img/p4.png", couleurs="colours:img/p4.png:96x54")


@scenario
def speech_objects():
    du = 6.0
    c0 = ((0, -48 * 50 / 36, 20.5), (0, 0, 20.5), 50)
    K = [(0, *c0), (0.6, *c0), (2.2, (15, -96, 25), (10.5, 0, 17.2), 44), (du, (5, -94, 23), (10.5, 0, 17.2), 44)]
    things = (("cadeau", (12, -10, 0), 0.2, 0.52, 1.0, 1.0), ("valise", (24.5, -10, 0), -0.1, 0.56, 2.0, 1.0))
    O = [dict(forme=f, p=p, rz=rz, ech=e, t=t, du=d, effet=None, t2=t + d + 0.75, contour=object_outline(f)) for f, p, rz, e, t, d in things]
    moods = [(0, "sourire", "sourire", 0), (3.4, "oh", "sourire", 25)]
    return dict(duree=du, video="video/%04d.jpg", nv=3, objets=O, humeur=moods, place=((33.5, -14), (39.5, -14)), cam=K)


@scenario
def tiger_surprise():
    P = title_pieces(("#FA8A1C", BLANC))
    cam = [
        (0, (22, -84, 13), (0, -18, 13), 44),
        (2.2, (12, -74, 19), (-1, -14, 17), 46),
        (5.6, (4, -59, 24), (-4, -12, 17.5), 50),
        (7.6, (3, -122, 25), (0, 0, 26), 36),
        (14.5, (1.6, -59.5, 20.5), (-3.4, -12, 14.1), 50),
    ]
    S = dict(duree=14.5, pieces=P, contours=outlines(P), arrive=2.2, x0=-90, x1=19, cap=153, tornade=[1.7, 3.1, 4.5], sort=4.15, retourne=2.8, rit=2.3, face=52)
    return dict(S, fil=[5.8, 8.2], bati=[7.0, 9.8], ech=1.2, haut=43.0, xl=0, cam=cam)


@scenario
def brick_lanterns():
    L = [(0.13, 0.13, 0.064, "#1550E0"), (0.09, 0.24, 0.07, "#22A6EE"), (0.82, 0.25, 0.05, "#FFF3DC")]
    return dict(photo="img/p3.png", lampions=L, ampoules=[(0.2, 0.13), (0.33, 0.18), (0.5, 0.24)], duree=8.0, allume=4.6, net=5.3)


@scenario
def brick_lantern_garland():
    P = [dict(img=f"img/p{i + 1}.jpg", coul=("#F4E9D2", "#2C86E8", "#2FB4CF")[i % 3]) for i in range(3)]
    cam = [(0, -21.0, 58, -8, 46, -14), (3.0, 3.15, 62, 1, 46, 5), (6, 33.6, 62, -2, 46, 6)]
    close = [(0, (24, -24, 19), (-1, 0, 16), 34), (6, (21, -26, 18), (-1, 0, 18), 36)]
    return dict(duree=6.0, photos=P, allume=[0.4 + 1.42 * i for i in range(3)], vfil=16.0, fil0=6.0, cam=cam, bascule=[4.0, 5.0], gros=close)


@scenario
def brick_car_street():
    return dict(duree=5.4, monte=4.6, roule=5.3, fin=WHEELS)


@scenario
def brick_car_profile():
    return dict(duree=0.01)


# ---------- paper and thread (arguments read by paper/paper_studio.py; times in seconds, 30 frames per second)
def exported(P):
    """cut-paper pieces as the scenes read them"""
    import cutout_drawings as d

    return d.exporter({"fond": [], "couches": [dict(t="F", p=P)]})["couches"][0]["p"]


def spread():
    """a small double page of the pop-up book: ground, three V-folds, one spring flap"""
    import cutout_drawings as d

    hills = [d.pc(d.crete(-2.15, 2.15, [(-2.15, 0.40), (-1.0, 0.42), (0.3, 0.45), (2.15, 0.53)], 2, 0.03), "jade", 0.02)]
    bush = d.bouge(d.buisson(0.8, 0.30, "sapin", 0, 0), -1.0, 0)
    waves = [d.pc(d.vague(-2.15, 2.15, 0.12, 17, 0.035, 1), "mer", 0)]
    ground = [d.pc(d.box(-2.3, -0.95, 2.3, 0.95), "eau", 0, e=0.004)]
    lotus = d.anime(d.lotus(0.3), dx=0.05, dy=0.006, rot=1.8, per=3.4, ph=0.0, piv=[0, 0])
    layers = [
        dict(t="S", p=ground),
        dict(t="V", y=0.78, phi=82, k=-1, p=hills),
        dict(t="V", y=0.40, phi=83, k=-1, p=bush),
        dict(t="V", y=0.05, phi=83, k=1, p=waves),
        dict(t="F", x=-1.2, y=-0.16, lacet=3, ang=84, quand=0.18, p=lotus),
    ]
    return d.exporter({"fond": ["eau", "eau"], "couches": layers})


@scenario
def popup_book():
    du = 7.4
    cam = [
        [0, [-0.5, -4.7, 3.5], [0, 0.0, 0.25], 40],
        [2.0, [-0.35, -5.05, 2.75], [-0.02, 0.05, 0.38], 42],
        [du - 1.9, [0.12, -4.9, 2.35], [0.02, 0.0, 0.38], 42],
        [du, [0.5, -4.4, 2.1], [0.45, -0.1, 0.4], 42],
    ]
    photo = dict(img="img/p3.jpg", x=1.42, y=-0.60, w=1.16, lacet=-8, ang=77, quand=0.30)
    return dict(table="#23474A", apres=spread(), photo=photo, plonge=[du - 2.35, du - 0.16], page=[0.0, 1.75], cam=cam)


@scenario
def paper_toys_accordion():
    W, k, du = 1.18, 3, 6.0
    pas = W * np.cos(np.radians(24))
    cam = [[0, [pas * 0.55, -3.3, 1.0], [pas * 0.75, 0, 0.56], 42], [du, [pas * (k - 0.85), -3.3, 1.0], [pas * (k - 1.0), 0, 0.56], 42]]
    S = dict(mode="accordeon", table="#8C5A34", w=W, h=1.12, images=[f"img/p{i}.jpg" for i in (1, 2, 3)], ratios=[16 / 9] * 3)
    return dict(S, ouvert=24, retard=0.33, deplie=1.2, debut=-0.4, lueur=0.6, diaph=3.5, cam=cam)


@scenario
def paper_toys_flaps():
    import cutout_drawings as d

    du = 7.6
    motif = exported([d.pc(d.rond(0, -0.18, 0.12, 8), "safran", 0)])
    C = []
    for i, c in enumerate(("jade", "vermillon", "mer")):
        C.append(
            dict(
                x=(i % 3 - 1) * 1.42,
                y=0.47,
                w=1.24,
                img=f"img/p{i + 1}.jpg",
                quand=0.8 * (1 + i),
                coul=d.C[c],
                dos=d.C["paille"],
                bas=False,
                motif=motif,
                finale=i == 2,
            )
        )
    cam = [[0, [-0.35, -2.3, 3.9], [-0.1, -0.03, 0], 42], [du - 2.0, [0.35, -2.0, 3.9], [0.1, -0.03, 0], 42], [du, [0.9, -1.6, 3.0], [0.9, -0.3, 0], 42]]
    return dict(mode="volets", table="#7A2F28", page=[4.5, 2.35], cases=C, cam=cam, plonge=[du - 2.0, du - 0.16], diaph=6.0)


@scenario
def paper_toys_wheel():
    import cutout_drawings as d

    du, w, Ra, Rd = 7.6, 1.04, 1.22, 1.56
    disc = [d.pc(d.rond(0, 0, Rd, 40), "safran", -0.016), d.pc(d.rond(0, 0, Rd - 0.05, 40), "creme", -0.003, e=0.005)]
    h = w * 9 / 16
    window = d.box(-w / 2, Ra - h / 2, w / 2, Ra + h / 2)
    card = d.box(-1.36, -0.72, 1.36, 1.64).buffer(0.06)
    front = [d.pc(card.difference(window.buffer(0.004)), "foret", 0.05, e=0.03), d.pc(d.rond(0, 0, 0.055), "or_", 0.08, e=0.03)]
    cam = [[0, [-0.45, -3.0, 1.15], [0, 0.1, 0.84], 42], [3.8, [-0.05, -2.65, 1.12], [0, 0.12, 0.86], 42], [du, [0.15, -2.2, 1.15], [0, 0.15, 1.06], 42]]
    S = dict(
        mode="roue",
        table="#2F4A3C",
        w=w,
        rayon=Ra,
        images=[f"img/p{i}.jpg" for i in (1, 2, 3, 4)],
        finale=3,
        sol=-0.78,
        disque=exported(disc),
        face=exported(front),
    )
    return dict(S, penche=80, bas=0.0, crans=[1.5, 3.0, 4.5], cam=cam, plonge=[du - 2.0, du - 0.16], diaph=6.0)


@scenario
def paper_toys_flipbook():
    cam = [[0, [-0.4, -4.8, 3.4], [0, 0.0, 0.3], 40], [4.0, [-0.2, -5.0, 2.5], [0.0, 0.05, 0.55], 42]]
    return dict(mode="folio", table="#23302F", w=1.6, h=0.9, ratio=16 / 9, images=[f"img/p{i}.jpg" for i in range(1, 9)], debit=6, cam=cam)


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
    return dict(fils=threads, rouge=red, rouge_t=[0.1, 3.0], photo="img/p4.jpg", tisse=[4.5, 5.75], plonge=[4.95, 7.0], cam=cam)


@scenario
def thread_writing():
    u = np.linspace(0, 1, 80)
    strokes = [
        [[round(float(-2 + 4 * v), 4), round(float(0.6 * np.sin(6 * v)), 4), 0.03] for v in u],
        [[round(float(-1 + 2 * v), 4), round(float(-0.8 + 0.2 * np.cos(5 * v)), 4), 0.03] for v in u],
    ]
    cam = [[0, [-1.5, -2.2, 4.6], [-1.5, 0.05, 0], 50], [3.6, [-0.5, -2.4, 6.2], [-0.5, 0, 0], 50], [7.2, [0, -1.9, 8.4], [0, 0.0, 0], 50]]
    return dict(soie="img/p1.jpg", traits=strokes, debut=0.2, fin=6.4, cam=cam, diaph=5.0)


@scenario
def thread_flight():
    P = [dict(img="img/p1.jpg", w=1.6, h=0.9, tenue=1.0), dict(img="img/p2.jpg", w=1.6, h=0.9, tenue=1.5)]
    return dict(photos=P, vol=1.2, nuages=["img/c1.png", "img/c2.png"], nb=6)


@scenario
def silk_fans():
    L = [f"img/p{i}.jpg" for i in range(1, 9)]
    A = [[0, 0, 0, 0], [4.2, 0, 0, 0], [5.1, -2.9, 0, -9], [15.6, -1.0, 0, -4.5]]
    B = [[0, 2.9, 0, 9], [4.2, 2.9, 0, 9], [5.1, 0, 0, 0], [15.6, 1.0, 0, 4.5]]
    E = [dict(lames=L[:4], y=0.0, pas=15.9, t0=0.3, t1=1.2, incline=A), dict(lames=L[4:], y=0.14, pas=15.9, t0=4.8, t1=5.7, incline=B, sens=-1)]
    cam = [
        [0, [0, -4.6, 0.70], [0, 0, 0.66], 50],
        [1.4, [0, -3.42, 0.96], [0, 0, 0.93], 50],
        [9.8, [0, -6.7, 0.60], [0, 0, 0.46], 50],
        [15.6, [0, -6.05, 0.62], [0, 0, 0.50], 50],
    ]
    disc = dict(img="img/p1.jpg", r=0.47, y=-0.22, trajet=[[0, 0, -2.4, 0], [10.2, 0, -2.4, -20], [11.4, 0, 0.30, 0], [15.6, 0, 0.32, 1.5]])
    return dict(R=1.45, demi=8.05, tex=[0.26, -0.08, 1.47], coul_fond="#8FC0EE", lien=[9.0, 10.8], creux=0.42, eventails=E, rond=disc, cam=cam, diaph=5.6)


@scenario
def paper_tunnel_box():
    rings = [[1.0, 1.2, 0.7, 4.2, 2.6, "#3F8FE6", 9], [2.6, 1.0, 0.6, 4.2, 2.6, "#1C4FB0", 11]]
    layers = [dict(img="img/c1.png", w=0.8, h=1.2, y=1.8, x=-1.1, z=-0.5, tour=2.0)]
    thread = [[round(float(x), 4) for x in (0.3 * np.sin(v), v, 0.1 * np.cos(2 * v))] for v in np.linspace(-3.0, 5.5, 40)]
    cam = [[0, [0, -5.0, 0.1], [0, 0, 0], 40], [3.0, [0, -2.0, 0.05], [0, 4, 0], 45]]
    return dict(
        photo="img/p2.jpg", photo_w=3.2, photo_y=6.0, anneaux=rings, plans=layers, lampes=[[1.8, 30, [1, 0.9, 0.7]]], fil=thread, cam=cam, plonge=[3.0, 5.0]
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
    return dict(faces=[f"img/p{i}.jpg" for i in range(1, 9)], pw=1.14, ph=1.0, table=-1.30, tour=turn, cam=cam, diaph=2.4)


@scenario
def pleated_lanterns():
    L = [
        dict(img="img/p5.jpg", coul="#F4EEE2", x=-1.30, y=0, r=0.56, z=[[0, -1.0], [30, 14.6]], ouvre=0.2),
        dict(img=None, coul="#4E9FEA", x=1.32, y=0.35, r=0.56, z=[[0, -1.45], [30, 14.15]], ouvre=0.4),
    ]
    return dict(
        lampions=L, eau=-2.6, foule=10, fils=1, cam=[[0, [-0.75, -4.4, -0.9], [-0.75, 0, -0.75], 45], [3.0, [-0.25, -6.5, 0.05], [0, 0, 0], 50]], diaph=3.2
    )


# ---------- light (lib/bl_setup.py: frame_list_args): one value per frame, N frames
@scenario
def balloon_tunnel():
    A = [dict(y=j * 7.0, img=f"img/p{j + 1}.jpg", masque="img/mask.png", l=2.4, h=1.35, x=0, lum=[0.9] * N, vis=[1.0] * N) for j in range(2)]
    return dict(arches=A, cam=[[0.2, -4.5 + 0.05 * i, 1.4, 0.06, 1.0, 1.25, 26.0, 4.0, 4.2, 0.0] for i in range(N)], rayon=2.15, haut=3.75, lampes=40)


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
            masque="img/mask.png",
            pose=[[0.5]] * N,
            lum=[1.0] * N,
            vis=[1.0] * N,
        )
    ]
    return dict(photos=P, cam=[[-0.9, -4.1 + 0.05 * i, 1.5, 1.1, 0.1, 1.46, 30.0, 3.2, 3.7, 0.0] for i in range(N)], debut=-3.2, trous=[[-1.6, 1.6]])


@scenario
def glass_bubbles():
    ap = 16 / 9
    layers = [dict(img="img/p6.jpg", masque=None, z=3.0, ap=ap), dict(img="img/p7.jpg", masque="img/mask.png", z="img/z_bubble.npy", ap=ap)]
    B = [dict(c=[0, 0, 0.2], lacet=0.0, f=0.8, sol="eau", decor=dict(confettis=12), couches=layers)]
    cam = [[0.3 + 0.02 * i, -4.2, 0.4, 0, 0, 0.2, 34.0, 0, 0, 2.4, 4.0, 0] for i in range(N)]
    one = [[1.0] * N]
    return dict(rec=0.86, poussiere=5, etoiles=30, bulles=B, cam=cam, verre=one, lum=one, net=one, flotte=one, tau=[0.0] * N, eau=-1.75)


@scenario
def photo_relief():
    ap = 16 / 9
    layers = [
        dict(img="img/p8.jpg", masque=None, z="img/z_far.npy", ap=ap, deborde=0.2),
        dict(img="img/p1.jpg", masque="img/mask.png", z="img/z_near.npy", ap=ap),
    ]
    full = [[1.0, 1.0, 1.0]] * N
    lamp = dict(taille=0.45, rvb=[1, 0.97, 0.92], traj=[[-0.35, 3.5, 0.55, 27.0, 0.05, 5.0, -0.12]] * N)
    return dict(
        relief=dict(couches=layers, f=1.0), cam=[[0.05 * i, 0.3, 0, 0.01, 0, 1.0, 0, 0, 8.0, 5.0] for i in range(N)], ambiance=[full, full], lumieres=[lamp]
    )


# ---------- terrain, temples, bridge (lib/bl_setup.py: frame_range_args): the frame is the time unit
def flight(**more):
    """a flight over the Annapurna range, on a coarse terrain"""
    G = nepal("A_gorge")
    S = {k: G[k] for k in ("soleil", "couleur_soleil", "ciel", "brume", "camera", "fil", "largeur", "force_fil", "couleur_fil", "garde")}
    return dict(S, maille=8, **more)


@scenario
def real_terrain():
    return flight()


@scenario
def real_terrain_mist():
    G = nepal("A_gorge")
    return flight(brume_basse=G["brume_basse"], ciel_physique=G["ciel_physique"])


@scenario
def real_terrain_towers():
    F = nepal("F_tours")
    return flight(camera=F["camera"], fil=F["fil"], tours=F["tours"], gras=F["gras"], couleur_tours=F["couleur_tours"])


@scenario
def real_terrain_bus():
    E = nepal("E_bus1")
    S = {k: E[k] for k in ("soleil", "couleur_soleil", "ciel", "brume", "donnees", "chaussee", "eau", "etages", "garde", "monotone", "obturateur")}
    return dict(S, maille=8, pres=3.0, camera=[E["camera"][0], E["camera"][4]], bus=dict(taille=E["bus"]["taille"], pos=E["bus"]["pos"][:5]))


@scenario
def scale_model():
    O = nepal("O_maquette")
    return dict(O, camera=O["camera"][:4], lisse=6)


@scenario
def standing_title():
    T = nepal("T1")
    return dict(
        camera=T["camera"],
        titre=dict(maille="img/title_mesh.npz", pos=T["titre"]["pos"], haut=T["titre"]["haut"], az=184, ciel="{DATA}/ciels/belfast_sunset_puresky.hdr"),
    )


@scenario
def temple():
    C = nepal("C_montee")
    C.update(photos=[f"img/p{i}.jpg" for i in (1, 2, 3, 4)], montagne="img/mountain.png", moulins=2)
    return C


@scenario
def temple_realistic():
    R = nepal("R_montee")
    for k in ("roues", "feuilles"):
        R.pop(k)
    R.update(photos=[f"img/p{i}.jpg" for i in (1, 2, 3, 4)], photos_roue={"2": "img/p5.jpg"}, montagne="img/mountain.png", moulins=2, maille_roc=160, lissage=1)
    R["camera"] = [R["camera"][0], R["camera"][-1]]
    return R


@scenario
def suspension_bridge():
    P = nepal("P_pont")
    n = 4
    S = dict(x=P["x"], z=P["z"][:n], tirages=[t[:2] for t in P["tirages"][:n]], images=["p1", "p2"], larg=P["larg"], haut=P["haut"])
    return dict(S, camera=P["camera"][:n], entree=0, sortie=n, soleil=P["soleil"])


# ---------- scenes with their own file
@scenario
def board_game():
    n = 4
    pawns = [[[100 + 60 * k + 5 * f, 120, 0.0, 0.0, 0.3 * k, 1.0] for k in range(3)] for f in range(n)]
    return dict(
        plateau="img/board", W=480, H=270, n=n, pions=pawns, de=[None, [240, 135, 0.2, 1, 0, 0, 0], [250, 140, 0.1, 0.92, 0.38, 0, 0], None], rang=[0, 3, 7, 12]
    )


@scenario
def figures():
    """a slab with a hole and one bone that swings"""

    def ring(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    bone = dict(n="bras", a=[0.5, 0.5], b=[0.5, 0.3], parent=None, sig=0.05, amp=10.0, per=3, ph=0.0, tx=0.0, ty=0.0, pt=3, plie=0.0)
    return dict(w=400, h=300, images=2, sol=0.85, polys=[[ring(0.2, 0.3, 0.8, 0.8), ring(0.4, 0.5, 0.6, 0.6)]], os=[bone], sortie="out/figures/")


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
            S["fps"] = 30  # what the styles add; the toolbox would take 25
        with open(f"{HERE}/{name}.json", "w") as f:
            json.dump(rounded(S), f, separators=(",", ":"))
            f.write("\n")
        print(f"{name}.json", os.path.getsize(f"{HERE}/{name}.json"))
