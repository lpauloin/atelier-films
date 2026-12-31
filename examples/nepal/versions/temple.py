"""temple.py: version 2. The pilgrimage: a temple above the clouds, the photos turn on the prayer wheels; behind the gate, the mountain."""
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *
OR = (120, 205, 255)
def titre(o, t): return poser(o.copy(), "NÉPAL", .5, .70, .17, OR, smooth((t - 1.2) / 1.2) * smooth((6.2 - t) / .9), "c", CIN) if 1.2 < t < 6.2 else o
def ph(n, T, tr="coupe", dt=.5, sens="avant", l=None, **k): return P(Vue(n, sens, **k), T, tr, dt, dessus=lieu(l, None, CIN, OR) if l else None)
def film():
    A = [P(Suite("arrivee", texte=titre), 15), ph("L_DSCF8720", 6, "moulin", 1.1, "monte", "SWAYAMBHUNATH"), ph("L_DSCF8738", 5), ph("L_DSCF8731", 5, "moulin", .9), P(Haut("L_DSCF8755"), 7, "fondu", .6), ph("L_DSCF8762", 5, cy=.6), ph("L_DSCF8777", 5, "moulin", .9, cy=.0),
         P(Suite("moulin1"), 12, "fondu", .8), ph("L_DSCF9137", 6, "moulin", 1.0), ph("L_DSCF9124", 5), ph("S_P1070263", 5, "moulin", .9), ph("L_DSCF9067", 5), ph("S_P1070037", 5, "moulin", .9), ph("L_DSCF9244", 6)]
    B = [P(Suite("montee"), 13, "fondu", .8), ph("S_P1070668", 6, "moulin", 1.0, "avant", "PATAN"), ph("S_P1070693", 6), ph("S_P1070539", 6, "moulin", .9), ph("S_P1070531", 6), ph("S_P1070071", 6, "moulin", .9), ph("L_DSCF9267", 6), ph("L_DSCF9258", 6, "moulin", .9), ph("L_DSCF9272", 6, "fondu", .6), ph("L_DSCF9275", 6), P(Cote("L_DSCF9437", "S_IMG_1886", "L_DSCF9282"), 8, "fondu", .5), P(Suite("moulin2"), 13, "fondu", .8),
         ph("L_DSCF9402", 7, "moulin", 1.0, "avant", "BODNATH"), ph("L_DSCF9394", 6), ph("L_DSCF9397", 6, "moulin", .9), P(Cote("L_DSCF9362", "L_DSCF9360", "L_DSCF9363"), 8, "fondu", .5), ph("L_DSCF9431", 7, "moulin", 1.0, "droite", "PASHUPATINATH"), ph("L_DSCF9410", 6), ph("L_DSCF9421", 6, "fondu", .6), ph("L_DSCF9448", 6, "moulin", .9, "avant", "PATAN"), ph("L_DSCF9455", 6, "fondu", .6, "arriere"), ph("L_DSCF9466", 7)]
    C = [P(Suite("drapeaux"), 9, "fondu", .9), ph("L_DSCF9406", 5, "moulin", 1.0), P(Haut("L_DSCF9099"), 6, "monte", .7), ph("L_DSCF9081", 5, "fondu", .8), ph("L_DSCF8938", 5, "moulin", 1.0), ph("L_DSCF9094", 5, "fondu", .8, "droite"), ph("L_DSCF9326", 6, "fondu", .7), P(Suite("porte"), 19, "fondu", .8), ph("L_DSCF9155", 8, "fondu", 1.2, "monte"), P(Large("L_DSCF9182"), 9, "fondu", .8), ph("L_DSCF9186", 6, "fondu", .8), ph("L_DSCF9382", 9, "fondu", 1.2, "arriere")]
    return [Chapter("temple", "NP6b", 1, A, 1.4), Chapter("visages", "NP5a", 1, B, 1.6, .2), Chapter("porte", "NP6b", 62, C, 3., .3)]
