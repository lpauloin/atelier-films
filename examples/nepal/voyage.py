"""voyage.py: a single journey, a single camera. Each place is a giant photo standing at the edge of the trail: we enter it, move from photo to photo, come out at the same spot and set off again.
The thread: the mountain (we see it) -> the city (the gate opens onto it) -> the trail -> the mist (it hides) -> dawn (there it is) -> the way back -> the city -> its true size."""
import couleurs
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *
from atelier.core.transitions import Through, Neighbor
from atelier.terrain.flight import Flight
from atelier.terrain.scroll import Scroll, Align
from atelier.core.gags import Jumps, Bridge
from montagne import compteur, tours
def vol(n, T, **k): return P(Flight("V_" + n, **k), T)
def ph(n, T, tr="coupe", dt=1.8, sens="avant", l=None, **k): return P(Vue(n, sens, **k), T, tr, dt, dessus=lieu(*l) if l else None)
def tv(f=1.): return Through(f)
def d(s, f): return Neighbor(s, f)
MUR = """L_DSCF8748 L_DSCF8706 L_DSCF9377 L_DSCF9399 L_DSCF9405 L_DSCF9417
L_DSCF8726 L_DSCF9446 L_DSCF9459 L_DSCF9376 L_DSCF9475 L_DSCF9429
L_DSCF9366 L_DSCF9438 L_DSCF8753 L_DSCF9398 L_DSCF9365 L_DSCF9387
L_DSCF9408 L_DSCF9441 L_DSCF9454 L_DSCF9443 L_DSCF9420 L_DSCF9379
L_DSCF9458 L_DSCF8751 L_DSCF9485 L_DSCF9445 L_DSCF8766 L_DSCF9395
L_DSCF9439 S_P1070674 L_DSCF9433 L_DSCF9460 L_DSCF9471 L_DSCF9382""".split()
def film():
    A = [vol("ville", 38, texte=compteur)]
    K1 = [ph("L_DSCF8744", 7), ph("L_DSCF9371", 6, d("bas", "ville")), ph("L_DSCF8712", 7, d("droite", "ville")), ph("L_DSCF8731", 7, d("droite", "ville"), l=("SWAYAMBHUNATH",)), P(Scroll("R_montee"), 13), ph("L_DSCF8752", 6, sens="monte"), ph("L_DSCF8738", 6, d("haut", "ville")), ph("L_DSCF8714", 6, tv()), P(Scroll("R_ville"), 12),
          ph("L_DSCF8760", 6), ph("L_DSCF8762", 6, d("droite", "ville"), cy=.6), ph("L_DSCF8767", 6, tv()), ph("L_DSCF8755", 7, d("haut", "ville"), sens="monte"), ph("L_DSCF9326", 6, d("bas", "ville")), P(Scroll("R_porte"), 14)]
    B = [vol("bus1", 22), ph("L_DSCF8784", 7), ph("S_P1070022", 7, tv()), ph("S_P1070037", 7, d("droite", "bus1")), vol("bus2", 22), ph("L_DSCF8806", 8), ph("S_P1070052", 7, tv()), ph("S_P1070080", 7, d("droite", "camp")), ph("L_DSCF8849", 7, tv()), P(Bridge("L_DSCF8942"), 15), ph("L_DSCF8847", 7), vol("landrukb", 20), ph("L_DSCF8897", 8, Align(), 1.8, "arriere", ("LANDRUK", "1 648 m")), ph("L_DSCF8872", 7, tv(), sens="droite"), ph("L_DSCF8882", 7, tv()), ph("L_DSCF8893", 8, d("droite", "landruk")), ph("S_P1070105", 7, tv()), ph("L_DSCF8919", 7, d("gauche", "landruk")),
         vol("chhomrongb", 19), ph("L_DSCF8971", 7), ph("S_P1070243", 8, tv()), ph("S_P1070221", 8, d("bas", "chhomrong"), l=("JHINU",)), ph("L_DSCF8938", 7, d("droite", "chhomrong")), ph("L_DSCF8973", 7, d("haut", "chhomrong"), sens="monte"), ph("L_DSCF8975", 8, tv())]
    C = [vol("himalayab", 10), ph("L_DSCF9051", 4), ph("L_DSCF9011", 4, tv(), 2.0), ph("L_DSCF9047", 4, d("droite", "himalaya"), 2.0), ph("L_DSCF9067", 4, tv(), 2.0), ph("L_DSCF9064", 4, tv(), 2.0, "droite"), ph("L_DSCF9080", 4, tv(), 2.0, l=("DEURALI", "3 178 m")), ph("L_DSCF9094", 4, tv(), 2.0, "gauche"), ph("L_DSCF9124", 4, d("droite", "himalaya"), 2.0), vol("abcb", 10), ph("L_DSCF9140", 4), P(Jumps(("L_DSCF9141", "L_DSCF9144", "L_DSCF9147"), "L_DSCF9185"), 7), ph("S_P1070346", 3), ph("S_P1070344", 5, tv(), 2.0, cy=.38, force=.4)]
    M = [ph("L_DSCF9151", 7, tv(), 2.0, "droite"), ph("L_DSCF9155", 6, tv(), 2.0), P(Suite("paroi"), 10, Align(), 2.0), P(Large("L_DSCF9170"), 9, d("droite", "mur"), 1.8), ph("L_DSCF9160", 6, tv()), ph("L_DSCF9180", 6, d("droite", "mur"), sens="arriere"), ph("L_DSCF9159", 6, tv()), ph("L_DSCF9185", 6, d("haut", "mur"), sens="monte"), ph("L_DSCF9190", 6, tv()), ph("L_DSCF9192", 6, tv())]
    F = [ph("L_DSCF9197", 7, d("gauche", "mur")), ph("L_DSCF9217", 7, d("bas", "mur")), ph("L_DSCF9218", 7, d("gauche", "descente")), ph("L_DSCF9228", 6, tv(), sens="monte"), ph("L_DSCF9249", 7, tv()), ph("L_DSCF9251", 7, d("gauche", "descente"), sens="droite"), vol("ghandrukb", 16), ph("L_DSCF9295", 7), ph("L_DSCF9263", 7, d("bas", "ghandruk")), ph("L_DSCF9287", 7, tv()), ph("S_P1070539", 7, d("gauche", "ghandruk")), ph("S_P1070565", 7, tv()), ph("L_DSCF9307", 6, d("gauche", "ghandruk"), sens="droite"), ph("L_DSCF9311", 7, tv()), vol("pokharab", 15), ph("L_DSCF9346", 7), ph("L_DSCF9333", 7, d("gauche", "lac")), ph("S_P1070629", 7, d("gauche", "lac")), ph("L_DSCF9341", 7, tv(), sens="droite")]
    K2 = [vol("ville2b", 15), ph("L_DSCF9402", 7, l=("BODNATH",)), ph("L_DSCF9394", 6, tv()), ph("L_DSCF9403", 6, d("haut", "temples"), sens="monte"), ph("L_DSCF9397", 6, tv()), P(Scroll("R_moulin2"), 12), ph("L_DSCF9431", 7, sens="droite", l=("PASHUPATINATH",)), ph("L_DSCF9410", 6, d("droite", "temples")), ph("L_DSCF9421", 6, tv()), ph("L_DSCF9372", 7, d("droite", "temples"), l=("DURBAR SQUARE",)), ph("L_DSCF9370", 6, tv()), ph("L_DSCF9444", 7, d("droite", "temples"), l=("PATAN",)), ph("L_DSCF9448", 6, tv()), ph("S_P1070668", 7, d("droite", "temples")), ph("S_P1070693", 6, tv()), P(Scroll("R_moulin1"), 12), ph("S_P1070650", 7), P(Mur(MUR, 6, 16, 35), 17, d("haut", "temples"), 1.8)]
    G = [vol("fin", 29, texte=lambda o, t: tours(o, t - 42 / 30))]
    for c, k in ((K1, 1), (B, 2), (M, 1), (F, 1), (K2, 1)):              # enough time to look at each photo between two transitions
        for p in c: p.temps += k if isinstance(p.vue, (Vue, Large)) else 0
    return [Chapter("montagne", "NP1a", 0, A), Chapter("ville", "NP6b", 2, K1, croise=4.5), Chapter("sentier", "NP2a", 2, B, croise=4.), Chapter("brume", "NP3a", 2, C, croise=5.), Chapter("mur", "NP1b", 36, M, croise=5.), Chapter("retour", "NP7a", 2, F, croise=4.5), Chapter("temples", "NP6a", 2, K2, croise=4.), Chapter("tours", "NP1a", 53, G, 3., croise=5.)]
