"""The viet_b style: painted poster, cinema hall, living photos and gags. The poster, the night street, the poses of
one scene and the frames of the board game are drawn stand-ins."""

from atelier import project
import _assets

_assets.image("visuels/affiche.png", 1344, 756, 13)  # the painted poster
_assets.image("visuels/neons.png", 1344, 756, 14)  # the night street of the open-air cinema
POSES = _assets.poses("visuels/demo_pose{}.png", 3)[:2]  # two registered poses of one scene, as visuals: V_demo_pose1, V_demo_pose2
_assets.suite("work/viet_b/demo_oie_img", 70, graine=6, nom="{:04d}.jpg", debut=0)  # frames of the game of the goose
# three friends on one photo: the keys of the piano and the framings look for faces
_assets.visages("DEMO_0012", [(0.22, 0.42, 0.07, 0.11), (0.47, 0.40, 0.07, 0.11), (0.72, 0.43, 0.07, 0.11)])

from atelier.core.montage import P, Chapter
from atelier.themes.painted_poster import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
PAS = 0.5
G = "DEMO_0012"
VILLE = [(0, 0.80), (0.2, 0.84), (0.21, 0.76), (0.3, 0.77), (0.4, 0.83), (0.6, 0.86), (0.8, 0.80), (1, 0.84)]
SALLE = dict(ecran=(0.39, 0.28, 0.65, 0.48), rideau=(0.37, 0.29, 0.67, 0.475))
CARTON = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
TROU = [(0.35, 0.3), (0.65, 0.3), (0.65, 0.7), (0.35, 0.7)]


def _entracte(o, k):
    return enseigne(o, "Giờ nghỉ", "Entracte", (k - 3) * PAS, y=0.40, T=0.19, coulf=CREME) if k > 3 else o


def film():
    affiche = Affiche("affiche", PAS, "Việt Nam", "mai 2024", VILLE, (N[0], (0.12, 0.22, 0.90, 0.90)), titre=3, surgit=6, peint=2, decal=4)
    un = [
        P(Salle(N[1], affiche, PAS, noir=(0, 2), ouvre=(2, 5), avance=(3, 8), **SALLE), 16),
        P(Generique(POSES, [(0.3, 0.45, 0.3), (0.5, 0.42, 0.3), (0.7, 0.45, 0.3)], PAS, L=1200), 6, "saute", 0.5),
        *suite([P(Plein(N[2]), 4, "brosse", 0.7), P(Plein(N[4], z=(1.05, 1.0), pan=((0.3, 0.5), (0.7, 0.5))), 4)], "Sài Gòn", "Saigon", "10–15"),
        P(Vivante(POSES, PAS), 6, "clap", 0.6),
        P(Vivante(POSES, PAS, gamme=[0, 1, 1, 0], par=2, entier=True), 4, "fondu", 0.5),
        P(Plateau(f"{CACHE}/demo_oie_img"), 4, "clap", 0.6),
        P(Debout([N[3], N[8]], PAS, 1), 6),
        P(Duel(G, PAS, (0, 0.46, 0.45), (0.45, 1.0, 0.45), fin=5), 8),
    ]
    deux = [
        P(Bascule([N[5], N[6], N[7]], PAS, chute=6.5), 8),
        P(Piano([[N[0], N[1]], [N[2], G], [N[4], N[5]], [N[6], N[7]], [N[9], N[10]], [N[11], N[0]]], PAS, [(0, 0), (1, 2), (2, 4), (3, 1), (4, 3), (5, 5)]), 8),
        P(Salle(N[1], Plein(N[9]), PAS, noir=(3, 6), ouvre=(2, 5), avance=(0, 4), sens=-1, sur=_entracte, **SALLE), 8),
        *suite([P(Scope(N[10], PAS, (0.5, 0.5)), 6, "clap", 0.6)], "Thác", "la cascade", "20", coin="hg"),
        P(Convoi([N[5], N[6], N[7], N[9]], PAS, essais=2, tous=1), 8),
        P(Secoue(Plein(N[11]), PAS, (1, 3)), 4),
        P(Calage(POSES, [((0.3, 0.4), (0.3, 0.7)), ((0.5, 0.45), (0.5, 0.75))], PAS, par=2, coups=True), 6),
        P(CadreFixe(POSES, PAS, [[(CARTON, 255)]] * 2, CARTON, TROU, par=2), 6),
        P(Cinemur(Vivante(POSES, PAS), PAS, avance=(2, 5)), 8),
    ]
    return [Chapter("viet_b", "DEMO", 0, un, fin=0.5), Chapter("viet_b 2", "DEMO", 0, deux, fin=1.0)]
