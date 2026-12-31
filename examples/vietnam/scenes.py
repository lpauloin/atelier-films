"""scenes.py: the 3D scenes of this film (photos, sets, paths, cameras) for styles/viet_c.py. Durations come from the music beats: (music, beats)."""
import json, os, math, subprocess
from atelier import project
import cutout_drawings as d
from atelier.themes import popup_paper as V
from atelier.themes.popup_paper import D, Tirage
from atelier.maps import light_map
R = json.load(open(D + "/work/rythme.json")); d.DOSSIER[0] = D + "/visuels/papier"
# durations in seconds, independent of the music; volets (flaps) and roue (wheel): one move every BAT seconds
DUREES = dict(couv=16 * 60 / R["VN2a"]["bpm"] + .12, mekong=7.4, volets=7.6, folio=13 * 60 / R["VN2a"]["bpm"] + .12, cascade=7.4, gare=15 * 60 / R["VN3b"]["bpm"] + .12, lac=14 * 60 / R["VN7b"]["bpm"] + .12, roue=7.6, iles=7.4, ferme=10 * 60 / R["VN8b"]["bpm"] + .12)
ORDRE = list(DUREES); BAT = dict(volets=2 * 60 / R["VN9a"]["bpm"], roue=4 * 60 / R["VN12b"]["bpm"])
def duree(n): return DUREES[n]
_sans = lambda f: f.rsplit(".", 1)[0] if f.lower().endswith((".jpg", ".jpeg", ".heic", ".png")) else f
S = {l.split("\t")[0]: _sans(l.split("\t")[1]) for l in open(D + "/../Vietnam/work/selection.tsv").read().splitlines()}
def nom(x): return S.get(f"Vietnam-{x}", str(x))                                   # album number -> file name
# the photo the camera reaches at the end of each scene: the next view of the film is the same one
FIN = dict(couv=Tirage(nom("042")), mekong=Tirage(nom("192")), volets=Tirage(nom("376")), cascade=Tirage(nom("439"), c=(.5, .42)), gare=Tirage(nom("490"), c=(.5, .52)), lac=Tirage(nom("623")), roue=Tirage(nom("757")), iles=Tirage(nom("835")))
TABLE = dict(couv="#3B2A26", carte1="#23474A", mekong="#23474A", carte2="#2E4438", cascade="#2E4438", gare="#56362C", lac="#4A3047", carte3="#1E4A60", iles="#1E4A60", ferme="#3B2A26", volets="#7A2F28", roue="#2F4A3C", folio="#23302F", leporello="#8C5A34")
HCM = ("Thành phố Hồ Chí Minh", "Saigon", 10.776, 106.70); BMT = (12.667, 108.038)
CARTES = dict(
    carte1=dict(c=(10.35, 106.12, 1.42), route=[("car", [HCM[2:], (10.52, 106.42), (10.40, 106.18), (10.336, 106.033)]), ("bateau", [(10.336, 106.033), (10.27, 105.93), (10.12, 105.90), (10.034, 105.787)]), ("car", [(10.034, 105.787), (10.14, 105.70), (10.292, 105.757)]), ("car", [(10.292, 105.757), (10.42, 105.95), (10.47, 106.2), (10.62, 106.5), HCM[2:]])],
                lieux=[(*HCM, -1.02, .10, .17, .15), ("Cái Bè", "le Mékong", 10.336, 106.033, .44, -.26, .15, 0), ("Cần Thơ", "le delta", 10.034, 105.787, -.52, -.16, .15, 1), ("Sa Đéc", "la maison de L'Amant", 10.292, 105.757, -.62, .12, .15, 2)], deja=[], rose=(1.66, -.52, .20), decor=[("palmier", 10.62, 104.95, .26), ("maison", 10.55, 105.42, .22), ("palmier", 9.90, 106.28, .22), ("pagode", 10.86, 107.12, .30), ("sampan", 10.27, 107.17, .20)]),
    carte2=dict(c=(11.72, 107.75, .70), route=[("car", [HCM[2:], (10.95, 107.1), (11.25, 107.5), (11.64, 107.745)]), ("car", [(11.64, 107.745), (11.58, 108.0), (11.75, 108.35), (11.94, 108.44)]), ("train", [(11.94, 108.44), (11.90, 108.54), (11.96, 108.60)]), ("car", [(11.96, 108.60), (12.10, 108.42), (12.25, 108.30), (12.41, 108.18)]), ("car", [(12.41, 108.18), (12.55, 108.12), BMT])],
                lieux=[(*HCM, -.34, -.30, .15, .15), ("Thác Đam B'ri", "les chutes", 11.64, 107.745, -.52, -.06, .14, 0), ("Đà Lạt", "la ville des fleurs", 11.94, 108.44, .66, -.10, .15, 1), ("Hồ Lắk", "le lac", 12.41, 108.18, -.62, .0, .14, 3), ("Buôn Ma Thuột", "le pays du café", *BMT, .84, .0, .15, 4)], deja=[], rose=(1.75, -.18, .22), decor=[("palmier", 11.3, 105.2, .30), ("pagode", 12.15, 105.0, .42), ("palmier", 12.6, 106.7, .30), ("bambous", 11.0, 106.0, .28), ("sapin", 12.3, 108.75, .22), ("sapin", 11.75, 108.62, .20), ("elephant", 12.75, 107.45, .22), ("sampan", 10.75, 109.9, .22)]),
    carte3=dict(c=(10.72, 107.75, .385), route=[("avion", [BMT, (11.9, 107.6), (11.2, 107.0), HCM[2:]]), ("avion", [HCM[2:], (10.0, 107.2), (9.2, 107.1), (8.69, 106.605)])],
                lieux=[("Buôn Ma Thuột", "les hauts plateaux", *BMT, .62, -.10, .16, .15), (*HCM, -.70, .06, .16, 0), ("Côn Đảo", "l'archipel", 8.69, 106.605, -.66, .02, .18, 1)], deja=[[HCM[2:], (10.95, 107.1), (11.64, 107.745), (11.75, 108.35), (11.94, 108.44), (12.41, 108.18), BMT]], rose=(1.72, .10, .24), decor=[("palmier", 12.3, 104.6, .30), ("ile", 8.95, 109.4, .30), ("sampan", 9.6, 103.2, .24), ("sampan", 10.1, 110.6, .22)]))
def carte(n, du):
    C = CARTES[n]; la, lo, k = C["c"]; A = [[(float(a), float(b)) for a, b in q] for q in light_map._anneaux(la - 2.2 / k, la + 2.2 / k, lo - 3.4 / k, lo + 3.4 / k)]; lg = [sum(math.dist(a, b) for a, b in zip(P[:-1], P[1:])) ** .6 for g, P in C["route"]]; t, T = 1.0, []; tot = du - 2.0
    for l in lg: e = tot * l / sum(lg); T.append((t, t + e * .94)); t += e
    E = [x[:7] + (x[7] if isinstance(x[7], float) else T[x[7]][1] - .12,) for x in C["lieux"]]; page, che = d.carte(A, la, lo, k, C["route"], .062, C["deja"], E, decor=C.get("decor", ()), rose=C.get("rose")); return page, [dict(genre=c["genre"], P=c["P"], t0=a, t1=b) for c, (a, b) in zip(che, T)]
VUE_CARTE = [[0, -2.35, 3.75], [0, .03, .0], 37]
def _p(P): return d.exporter({"fond": [], "couches": [dict(t="F", p=P)]})["couches"][0]["p"]
def preparer(noms):
    o = {}
    for n in noms:
        du = duree(n); s = dict(table=TABLE[n]); py = "paper/popup_book.py"
        if n.startswith("carte"):
            page, tr = carte(n, du); s.update(mode="carte", apres=d.exporter(page), troncons=tr, vehicules=dict(car=_p(d.car(.30)), bateau=_p(d.objet("sampan", .24)), train=_p(d.objet("loco", .24))), avion=.36, cam=[[0, *VUE_CARTE], [du, *VUE_CARTE]], diaph=6.)
        elif n in ("mekong", "cascade", "gare", "lac", "iles", "couv", "ferme"):
            p = d.PAGES[{"couv": "saigon", "ferme": "saigon"}.get(n, n)](); pl = dict(mekong=("Sông Mê Kông", "le Mékong", "16 mai", -1.22, -.74), cascade=("Thác Đam B'ri", "les chutes", "20 mai", -1.22, -.70), gare=("Ga Đà Lạt", "la gare", "21 mai", -1.32, -.80), lac=("Hồ Lắk", "le lac", "22 mai", -1.25, -.80), iles=("Côn Đảo", "l'archipel", "25 au 28 mai", -.95, -.66)).get(n)
            if pl: p["couches"].append(dict(t="F", x=pl[3], y=pl[4], lacet=6, ang=70, quand=.45, p=d.plaque(*pl[:3], .205, 1.25)[0]))
            s["apres"] = d.exporter(p)
            if n in FIN: s["photo"] = dict(img=V.tex_tirage(FIN[n]), x=1.42, y=-.60, w=1.16, lacet=-8, ang=77, quand=.30); s["plonge"] = [du - 2.35, du - .16]
            if n in ("couv", "ferme"):
                s.update(mode="ouvre", couv_img="img:" + D + "/visuels/couverture.png", couverture="#7E1A1C", couv_titre=_p(d.etiquette_couverture()[0]))
                if n == "couv": s.update(page=[2.35, 4.9], cam=[[0, [1.18, -2.85, 3.75], [1.18, -.10, .1], 42], [2.2, [1.18, -3.0, 3.75], [1.15, -.08, .1], 42], [4.9, [.15, -5.1, 3.0], [.05, .05, .35], 42], [du, [.5, -4.6, 2.5], [.3, .0, .35], 42]])
                else: s.update(inverse=du, page=[2.9, du - 1.9], cam=[[0, [.1, -4.9, 2.8], [.05, .05, .35], 42], [2., [.0, -5.2, 3.1], [.05, .05, .3], 42], [5.2, [1.1, -3.4, 3.8], [1.15, -.06, .15], 42], [du, [1.18, -2.95, 3.85], [1.18, -.10, .1], 42]])
            else:
                av = None; t0 = .15 if av else 0.
                if av: s["avant"] = d.exporter(carte(av, duree(av))[0])          # the map as it was left
                s.update(page=[t0, t0 + 1.75], cam=[[0, *VUE_CARTE] if av else [0, [-.5, -4.7, 3.5], [0, .0, .25], 40], [2.0, [-.35, -5.05, 2.75], [-.02, .05, .38], 42], [du - 1.9, [.12, -4.9, 2.35], [.02, .0, .38], 42], [du, [.5, -4.4, 2.1], [.45, -.1, .4], 42]])
        elif n == "leporello":
            py = "paper/paper_toys.py"; I = [V.tex_recadre(nom(x), r) for x, r in PORTRAITS]; W, k = 1.18, len(I); pas = W * math.cos(math.radians(24)); s.update(mode="accordeon", w=W, h=1.12, images=[i[0] for i in I], ratios=[i[1] for i in I], ouvert=24, retard=.33, deplie=1.2, debut=-.4, lueur=.6, diaph=3.5, cam=[[0, [pas * .55, -3.3, 1.0], [pas * .75, 0, .56], 42], [du * .5, [pas * (k * .5 - .15), -3.35, .95], [pas * k * .5, 0, .56], 42], [du, [pas * (k - .85), -3.3, 1.0], [pas * (k - 1.), 0, .56], 42]])
        elif n == "volets":
            py = "paper/paper_toys.py"; b = BAT["volets"]; C = []; mot = [d.lotus(.30), d.objet("sampan", .27), d.bouge(d.lampion(.10, "safran"), 0, .33), d.objet("maison", .32), d.objet("palmier", .36), d.objet("bambous", .34)]
            for i, (x, c) in enumerate(zip([nom(q) for q in ("DSCF6406", "351", "331", "DSCF6546", "DSCF6535")] + [FIN["volets"].n], ("jade", "vermillon", "mer", "safran", "prune", "foret"))):
                C.append(dict(x=(i % 3 - 1) * 1.42, y=.47 - (i // 3) * .98, w=1.24, img=V.tex_tirage(FIN["volets"]) if i == 5 else V.tex_tirage(Tirage(x), 1280), quand=b * (1 + i), coul=d.C[c], dos=d.C["paille" if c != "safran" else "corail"], bas=i > 2, motif=_p(d.bouge(mot[i], 0, -.18)), finale=i == 5))
            s.update(mode="volets", page=[4.5, 2.35], cases=C, cam=[[0, [-.35, -2.3, 3.9], [-.1, -.03, 0], 42], [du - 2., [.35, -2.0, 3.9], [.1, -.03, 0], 42], [du, [.9, -1.6, 3.], [.9, -.3, 0], 42]], plonge=[du - 2.0, du - .16], diaph=6.)
        elif n == "roue":
            py = "paper/paper_toys.py"; b = BAT["roue"]; w, Ra, Rd = 1.04, 1.22, 1.56; ims = [V.tex_tirage(Tirage(nom(q)), 1280) for q in ("700", "725", "690")] + [V.tex_tirage(FIN["roue"])]
            dis = [d.pc(d.unary_union([d.rond(0, 0, Rd, 40)] + [d.rond(Rd * math.cos(a), Rd * math.sin(a), .080, 8) for a in [2 * math.pi * i / 48 for i in range(48)]]), "safran", -.016), d.pc(d.rond(0, 0, Rd - .05, 40), "creme", -.003, e=.005)]
            h = w * 9 / 16; fen = d.box(-w / 2, Ra - h / 2, w / 2, Ra + h / 2); car = d.box(-1.36, -.72, 1.36, 1.64).buffer(.06); fc = [d.pc(car.difference(fen.buffer(.004)), "foret", .05, e=.03), d.pc(fen.buffer(.045).difference(fen.buffer(.004)), "or_", .08, e=.010), d.pc(car.buffer(-.05).difference(car.buffer(-.065)).difference(fen.buffer(.1)), "safran", .08, e=.006), d.pc(d.rond(0, 0, .055), "or_", .08, e=.03)]
            for tx, h_, ix, y, c in (("Buôn Ma Thuột", .25, 4, .52, "creme"), ("le pays du café  ·  23 et 24 mai", .14, 2, .30, "safran")): A = d.lettres(tx, d.PT, h_, ix); fc.append(d.pc(d.af.translate(A, -(A.bounds[0] + A.bounds[2]) / 2, y), c, .08, e=.014))
            for x in (-.62, .62): fc += d.monte(d.bouge(_cafe(.66), x * 1.25, -.66, miroir=x > 0), .08)
            s.update(mode="roue", w=w, rayon=Ra, images=ims, finale=3, sol=-.78, disque=_p(dis), face=_p(fc), penche=80, bas=0., crans=[b * (i + 1) - .06 for i in range(3)], cam=[[0, [-.45, -3.0, 1.15], [0, .1, .84], 42], [3.8, [-.05, -2.65, 1.12], [0, .12, .86], 42], [du, [.15, -2.2, 1.15], [0, .15, 1.06], 42]], plonge=[du - 2.0, du - .16], diaph=6.)
        elif n == "folio":                                                      # the dance: the video plays non-stop inside a standing print, a single page is turned
            I, r = images_video(*VIDEO, du); p = d.bal(); p["couches"].append(dict(t="F", x=-1.0, y=-.66, lacet=6, ang=70, quand=.35, p=d.plaque("Thành phố Hồ Chí Minh", "Saigon", "19 mai", .18, 1.4)[0])); h = 1.30
            s.update(mode="tourne", apres=d.exporter(p), photo=dict(film=I, x=.72, y=-.42, w=h * r, h=h, lacet=-6, ang=80, quand=.10), page=[0., 1.75], plonge=[du - 2.9, du - .3], cam=[[0, [-.4, -4.8, 3.4], [0, .0, .3], 40], [2.0, [-.2, -5.0, 2.5], [.0, .05, .55], 42], [du - 2.9, [-.05, -4.9, 2.4], [.02, .05, .55], 42], [du, [.5, -4.3, 2.1], [.45, -.1, .6], 42]])
        o[n] = (py, s, du)
    return o
def _cafe(h):
    """coffee branch: leaves and red cherries"""
    P = [d.pc(d.ruban([(0, 0), (.05 * h, .5 * h), (0, h)], .03 * h, .014 * h), "ecorce", 0)]
    for i in range(4):
        y = h * (.22 + .22 * i)
        for m in (-1, 1): P += [d.pc(d.poly([(m * .02 * h, y), (m * .22 * h, y + .13 * h), (m * .46 * h, y + .10 * h), (m * .25 * h, y - .02 * h)], 6), ("feuille", "jade")[(i + (m > 0)) % 2], .010 + .004 * i)] + [d.pc(d.rond(m * (.05 + .05 * j) * h, y - .025 * h + .03 * h * (j % 2), .034 * h), "vermillon", .026 + .003 * j) for j in range(2)]
    return P
VIDEO = ("DSCF6604.MOV", 2.0)                                                       # shot at 50 frames per second: every other frame at 30 per second = perfectly even motion, barely sped up (x 1.2)
def images_video(f, debut, du):
    import cv2; q = D + "/work/bl/tex/danse"; os.makedirs(q, exist_ok=True); n = int(du * 30) + 2
    if len([x for x in os.listdir(q) if x.endswith(".jpg")]) < n: subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(debut), "-i", f"{D}/originaux/{f}", "-vf", "select='not(mod(n,2))',setpts=N/30/TB,scale=-2:1440:flags=lanczos", "-r", "30", "-frames:v", str(n), "-q:v", "2", q + "/%04d.jpg"], check=True)
    I = [f"{q}/{i + 1:04d}.jpg" for i in range(n)]; a = cv2.imread(I[0]); return I, a.shape[1] / a.shape[0]
PORTRAITS = [("009", (0, 0, 1, 1)), ("DSCF6246", (.150, 0, 1, 1)), ("DSCF6255", (.40, 0, 1, 1)), ("DSCF6420", (.08, .12, .82, 1)), ("DSCF6183", (.62, .14, 1, .95)), ("626", (.12, .06, 1, .96)), ("DSCF6241", (.18, 0, .86, 1)), ("700", (0, .08, .62, 1)), ("DSCF6237", (.12, 0, 1, 1)), ("712", (.22, .36, .66, 1)), ("DSCF6172", (.67, .20, .94, .86))]
