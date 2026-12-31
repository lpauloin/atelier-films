"""nepal.py: the complete film. The scale model opens, the flyover goes on; Kathmandu is the temple, its gate opens onto the mountain; the trek, the mist, the wall at dawn, the way back, Kathmandu again, and the Eiffel towers."""
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *
from atelier.themes import bare as an
from montagne import compteur, tours
OR = (120, 205, 255)
def ph(n, T, tr="coupe", dt=.5, sens="avant", l=None, **k): return P(Vue(n, sens, **k), T, tr, dt, dessus=lieu(*l) if l else None)
def su(n, T, tr="fondu", dt=.8, **k): return P(Suite(n, **k), T, tr, dt)
def ha(n, T, tr="monte", dt=.7, l=None): return P(Haut(n), T, tr, dt, dessus=lieu(*l) if l else None)
def titre(o, t): return poser(o.copy(), "KATMANDOU", .5, .72, .15, OR, smooth((t - 1.4) / 1.1) * smooth((6.4 - t) / .9), "c", CIN) if 1.4 < t < 6.4 else o
def kt(n): return (n, None, CIN, OR)
MUR = """L_DSCF8748 L_DSCF9371 L_DSCF9377 L_DSCF9399 L_DSCF9405 L_DSCF9417 L_DSCF8726
L_DSCF9446 L_DSCF9459 L_DSCF9376 L_DSCF9475 L_DSCF9429 L_DSCF9366 L_DSCF9438
L_DSCF8753 L_DSCF9398 L_DSCF9365 L_DSCF9387 L_DSCF9441 L_DSCF9454 L_DSCF9408
L_DSCF9443 L_DSCF9420 L_DSCF9379 L_DSCF9458 L_DSCF8751 L_DSCF9485 L_DSCF9445
L_DSCF8766 L_DSCF9395 L_DSCF9439 S_P1070674 L_DSCF9433 L_DSCF9460 L_DSCF9471 L_DSCF9382""".split()
def film():
    A = [su("ouverture", 34, "coupe", texte=compteur)]
    K1 = [su("arrivee", 15, "nuage", 2.0, texte=titre), ph("L_DSCF8708", 5, "moulin", 1.0), ph("L_DSCF8706", 5), ph("L_DSCF8712", 6, "moulin", .9), ph("L_DSCF8731", 6, "fondu", .6, "avant", kt("SWAYAMBHUNATH")), ph("L_DSCF8720", 5, "moulin", .9, "monte"), ph("L_DSCF8714", 5), ha("L_DSCF8773", 7), ph("L_DSCF8752", 5, "moulin", .9, "monte"), ph("L_DSCF8738", 5),
          su("ville", 12), ph("L_DSCF8760", 5, "moulin", .9, "arriere"), ph("L_DSCF8762", 5, cy=.6), ph("L_DSCF8777", 5, "moulin", .9, cy=.0), ph("L_DSCF8767", 6), P(Cote("L_DSCF8755", "L_DSCF8733", "L_DSCF8727"), 7, "fondu", .5), P(Large("L_DSCF8744"), 8, "moulin", 1.0), su("montee", 12), ph("L_DSCF9326", 5, "fondu", .6), su("porte", 18)]
    B = [ph("L_DSCF8784", 8, "nuage", 1.6, "droite"), ph("S_P1070037", 7), ph("S_P1070052", 7), ph("S_P1070080", 7), ph("S_P1070071", 7, "glisse", .5),
         ph("L_DSCF8806", 8, "nuage", 1.4, "avant", ("AUSTRALIAN CAMP", "2 055 m")), ph("L_DSCF8849", 7), ph("L_DSCF8847", 7, "glisse", .5), ph("L_DSCF8862", 7, "fondu", .6, "gauche"), su("sud", 17, "nuage", 1.4), ph("L_DSCF8897", 8, "fondu", 1.0, "arriere", ("LANDRUK", "1 648 m")), ph("L_DSCF8872", 7, "coupe", .5, "droite"), ph("L_DSCF8882", 7), ph("L_DSCF8893", 7), ph("S_P1070105", 7), ph("L_DSCF8919", 7, "zoom", .6), ph("L_DSCF8938", 7), ph("S_P1070221", 7, "coupe", .5, "arriere", ("JHINU",)), ha("L_DSCF8920", 9), ph("L_DSCF8949", 7, "fondu", .6),
         ph("L_DSCF8971", 8, "fondu", .8, "avant", ("CHHOMRONG", "2 197 m")), ph("S_P1070243", 7), ph("L_DSCF8973", 7, "coupe", .5, "monte"), ph("L_DSCF8975", 8)]
    C = [ph("L_DSCF8993", 4, "nuage", 1.6), ph("L_DSCF9001", 4, "fondu", .8), ph("L_DSCF9011", 4), ph("S_P1070263", 4), su("gorge", 9, "nuage", 1.6), ph("L_DSCF9051", 4, "nuage", 1.4, "avant", ("HIMALAYA", "2 842 m", DIN, (255, 255, 255), "d")), ph("L_DSCF9064", 4, "fondu", 1., "droite"), ph("L_DSCF9047", 4), ph("L_DSCF9067", 4), ph("L_DSCF9080", 4, "nuage", 1.4, "avant", ("DEURALI", "3 178 m")), ph("L_DSCF9081", 4), ph("L_DSCF9094", 4, "fondu", 1., "gauche"), ph("L_DSCF9115", 4, "fondu", .8), ph("L_DSCF9124", 4), ph("L_DSCF9137", 4), ph("L_DSCF9140", 4, "nuage", 1.6), P(Cote("L_DSCF9141", "L_DSCF9144", "L_DSCF9147"), 5, "fondu", .6), ph("S_P1070344", 5, cy=.38, force=.4)]
    E = [ph("L_DSCF9151", 7, "nuage", 2.2, "droite", ("CAMP DE BASE", "4 130 m")), su("paroi", 10, "nuage", 1.6), P(Large("L_DSCF9170"), 8, "fondu", .8), ph("L_DSCF9160", 5), ph("L_DSCF9180", 5, "coupe", .5, "arriere"), ph("L_DSCF9159", 5), ph("L_DSCF9185", 5, "fondu", .7, "monte"), ph("L_DSCF9190", 5), ph("L_DSCF9192", 6)]
    F = [su("fin", 19, "nuage", 1.6), ph("L_DSCF9197", 6), ph("L_DSCF9200", 6, "fondu", .6), ph("L_DSCF9217", 6), ph("L_DSCF9218", 6, "glisse", .5), ph("L_DSCF9228", 6, "fondu", .7, "monte"), ph("L_DSCF9244", 6), ph("L_DSCF9249", 6), ph("L_DSCF9251", 6, "coupe", .5, "droite"), ph("L_DSCF9263", 6, "monte", .6), ph("L_DSCF9272", 6, "fondu", .6), ph("S_P1070481", 6, cy=.0), ph("L_DSCF9287", 6), ph("L_DSCF9295", 6, "fondu", .7, "avant", ("GHANDRUK", "2 022 m")), ph("S_P1070539", 6), ph("L_DSCF9275", 6), ph("S_P1070565", 6), ph("L_DSCF9307", 6, "fondu", .7, "droite"), ph("L_DSCF9311", 6),
         P(Profil(Vue("L_DSCF9309", "gauche"), 11.0, [("Australian Camp", .12), ("Landruk", .12), ("Chhomrong", .12), ("Bamboo", .20), ("Deurali", .12), ("Annapurna Base Camp", .12), ("Ghandruk", .12), ("Birethanti", .12)]), 20, "fondu", .7), ph("L_DSCF9346", 7, "nuage", 1.4, "avant", ("POKHARA",)), ph("L_DSCF9333", 6), ph("S_P1070629", 6), ph("L_DSCF9341", 7, "fondu", .8, "droite")]
    K2 = [su("moulin2", 12, "nuage", 1.6), P(Cote("L_DSCF9362", "L_DSCF9360", "L_DSCF9363"), 7, "fondu", .5), ph("L_DSCF9402", 6, "moulin", 1.0, "avant", kt("BODNATH")), ph("L_DSCF9394", 5), ha("L_DSCF9392", 7), ph("L_DSCF9403", 5, "moulin", .9, "monte"), ph("L_DSCF9397", 5), ph("S_P1070668", 5, "moulin", .9),
          ph("L_DSCF9431", 6, "moulin", 1.0, "droite", kt("PASHUPATINATH")), ph("L_DSCF9422", 5), ph("L_DSCF9410", 5, "moulin", .9), ph("L_DSCF9421", 5), ph("L_DSCF9372", 6, "moulin", 1.0, "avant", kt("DURBAR SQUARE")), ph("L_DSCF9370", 5), ph("L_DSCF9378", 5, "moulin", .9), P(Cote("L_DSCF9437", "S_IMG_1886", "L_DSCF9457"), 7, "fondu", .5),
          ph("L_DSCF9444", 6, "moulin", 1.0, "avant", kt("PATAN")), ph("L_DSCF9448", 5), ph("S_P1070693", 5), ph("L_DSCF9455", 5, "moulin", .9, "arriere"), ph("L_DSCF9466", 5), ph("L_DSCF9468", 5, "moulin", .9), P(Mur(MUR, 6, 16, 35), 17, "fondu", .8), su("moulin1", 12), ph("S_P1070650", 6, "moulin", .9), su("drapeaux", 9), ph("L_DSCF9406", 6, "monte", .7, "monte")]
    G = [su("tours", 25, "nuage", 2.0, texte=tours)]
    return [Chapter("ouverture", "NP1a", 0, A, 1.2), Chapter("katmandou", "NP6b", 1, K1, 1.6, .3), Chapter("route", "NP2a", 2, B, 1.2), Chapter("brume", "NP3a", 2, C, 2.0, .6), Chapter("mur", "NP1b", 38, E, 1.4, .3), Chapter("retour", "NP7a", 1, F, 1.6, .2), Chapter("temples", "NP6a", 1, K2, 1.6, .3), Chapter("tours", "NP1a", 56, G, 2.5, .2)]
