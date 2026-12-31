"""histoire.py: Spitsbergen, a Nordic tale. The story starts on the last evening and goes back through the encounters; shots counted in music beats."""
import json
from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *
from atelier.maps.sea_chart import SeaMap
R = json.load(open(D + "/work/rythme.json")); PAS = [.5]
def mus(m): PAS[0] = 60 / R[m]["bpm"]; return m
def pl(n, T, tr="coupe", dt=.5, **k): return P(Plein(n, pas=PAS[0], **k), T, tr, dt)
def vis(n, T, tr="coupe", dt=.5, z=(1.13, 1.22), anc=(.45, .42), **k): return P(Plein(n, z=z, ancre=anc, k=.25, **k), T, tr, dt)      # generated visual: framed so that the watermark in the bottom right corner falls outside the frame
def he(n, T, tr="coupe", dt=.5, **k): return P(Heros(n, pas=PAS[0], **k), T, tr, dt)

def banquet():
    m = mus("SP7_a"); return Chapter("Le dernier soir", m, 0, [
        vis("V_valhalla", 16, dit=["Le dernier soir, dans la halle des voyageurs,", "on leva les verres comme au banquet des dieux."], z=(1.14, 1.24)),
        pl("J10_DSCF7762", 4, "noir", .5, k=.35), pl("J10_DSCF7757", 2, k=.35), pl("J10_DSCF7765", 4, k=.35), pl("J10_DSCF7766", 4, k=.35), pl("J10_DSCF7755", 2, k=.35), pl("J10_DSCF7768", 2, k=.35), pl("J10_DSCF7763", 4, k=.35),
        P(Recit("J10_DSCF7770", ["Et chacun conta ce qu'il avait vu,", "là-haut, au pays des géants."]), 14, "fondu", .6),
    ], fin=1.6)
def terre():
    m = mus("SP1_a"); return Chapter("La terre de l'hiver", m, 0, [
        P(Titre("J03_DSCF7102", "Spitzberg", "un conte du Nord"), 13),
        pl("J03_DSCF7104", 10, "luma", 1.2, dit=["On raconte qu'au nord du nord,", "il est une terre que l'hiver n'a jamais quittée."]),
        pl("J03_DSCF7193", 4, "fondu", .7), pl("J03_DSCF7078", 8, "luma", 1.0, tilt=(.66, .36)), pl("SAV_DSCF7499", 7, "fondu", .8),
        vis("V_odin", 11, "luma", 1.0, haut=True, dit=["Odin y envoie ses messagers ailés,", "pour savoir qui ose y marcher."]),
        pl("SAV_DSCF7268", 4, "aile", .7), pl("J03_DSCF7271", 4, "aile", .7), pl("J03_DSCF7097", 4),
        vis("V_geants", 10, "luma", 1.0, dit=["Là dorment les géants du givre."]), pl("J06_DSCF7509", 5, "luma", .9, eclat=.5),
        pl("J09_IMG_0127", 4, "brise", .9, eclat=.5), pl("J07_DSCF7591", 4), pl("J07_DSCF7563", 4, "zoom", .6),
        vis("V_drakkar", 11, "luma", 1.0, anc=(.42, .62), haut=True, dit=["Cet été-là, une compagnie vint du Sud,", "par la mer."]), pl("J09_DSCF7695", 5, "fondu", .8),
        pl("J03n_DSCF7305", 9, "fondu", .8, dit=["Elle planta ses tentes au pied des glaces."]),
    ], fin=2.)
def renard():
    m = mus("SP4_b"); p = PAS[0]; return Chapter("La légende du Renard", m, 0, [
        P(Chap("J03n_DSCF7306", "La légende du Renard", "celui qui vint dans la nuit sans nuit"), 10),
        vis("V_ours", 14, "luma", .8, dit=["Chaque nuit, l'un d'eux veillait,", "car l'ours blanc rôde sur ces rivages."]), pl("J03n_DSCF7302", 6, "fondu", .6),
        pl("J03n_DSCF7300", 4), pl("J03n_DSCF7354", 4),
        pl("J03n_DSCF7343", 10, "aile", .6, dit=["Mais ce fut un autre qui vint."]),
        he("J03n_DSCF7346", 2, "brise", .5), he("J03n_DSCF7352", 2), he("J03n_DSCF7343", 2), he("J03n_DSCF7351", 2),
        he("J03n_DSCF7353", 10, nom="Renard polaire", sous="le gardien des grèves"),
        he("J03n_DSCF7353", 2, "coupe", ancre=(.58, .47), z=(1.45, 1.47)), he("J03n_DSCF7353", 2, ancre=(.60, .45), z=(2.0, 2.03)), he("J03n_DSCF7343", 2, ancre=(.60, .50), z=(1.8, 1.83)), he("J03n_DSCF7351", 2, ancre=(.74, .43), z=(1.9, 1.93)),
        he("J03n_DSCF7351", 14, "luma", .7, dit=["Petit frère de Loki, curieux et sans peur,", "il fit le tour du camp, et s'en alla."]),
        pl("J03_DSCF7209", 4, "fondu", .6), pl("J03_DSCF7196", 6),
    ], fin=1.6)
def vi(n, debut, T, tr="coupe", dt=.5, vitesse=1., **k): return P(Film(n, debut, round(T * PAS[0] * vitesse + 1.2, 1), vitesse, **k), T, tr, dt)
def geants():
    m = mus("SP3_b"); return Chapter("Les Géants du givre", m, 0, [
        P(Chap("J07_DSCF7591", "Les Géants du givre", "ils dorment debout, les pieds dans la mer"), 8),
        pl("J06_DSCF7525", 9, "luma", 1.0, dit=["Les anciens les nommaient Jötnar.", "Nul ne les réveille sans trembler."], eclat=.5),
        pl("SOP_IMG_0330", 6, "fondu", .7, tilt=(.64, .38)), pl("CLA_DSCN3748", 7, "luma", .9, tilt=(.66, .36)), pl("J06_DSCF7503", 6, "fondu", .8), pl("J09_IMG_0128", 4, "brise", .9, eclat=.5),
        pl("SOP_IMG_0193", 9, "luma", 1.0, dit=["Alors la compagnie mit ses drakkars à l'eau,", "et s'en alla saluer les géants."]),
        vi("MADv_P1010261", 15.5, 7, "aile", .8), pl("SOP_IMG_0176", 3), pl("ANL_P1010267", 4), pl("J04_IMG_0094", 3), pl("J04_IMG_0113", 4, "luma", .8, eclat=.4), pl("J04_IMG_0081", 3),
        vi("MADv_P1010263", 13.5, 7, "fondu", .6), pl("J09_IMG_0125", 8, "luma", .9, dit=["Si petits, sous leurs murailles bleues."]), pl("ANL_P7180048", 4),
        pl("J07_DSCF7563", 2, "brise", .8), pl("J07_DSCF7565", 2), vi("MADv_P1010270", 4, 5, "coupe"), pl("J09_DSCF7681", 3),
        pl("J09_DSCF7678", 8, "luma", .9, dit=["Ils marchèrent même sur le dos du plus vieux."]), pl("J05_DSCF7422", 4), pl("J07_DSCF7588", 4, "fondu", .7, eclat=.5), pl("J07_DSCF7590", 5, eclat=.5),
    ], fin=2.)
def seigneurs():
    m = mus("SP6_a"); return Chapter("Les Seigneurs de la toundra", m, 0, [
        P(Chap("SAV_DSCF7456", "Les Seigneurs de la toundra", "ils portent la forêt sur leur front"), 10),
        pl("SAV_DSCF7456", 10, "luma", 1.0, dit=["Un matin, sur la crête, une ombre couronnée."], k=1.1), pl("SAV_DSCF7454", 4), pl("J05_DSCF7370", 4, "fondu", .6),
        he("J06_DSCF7468", 10, "luma", .8, nom="Renne du Svalbard", sous="plus petit, plus rond, les pattes courtes", bas=True),
        he("J06_DSCF7465", 2, "brise", .5), he("J06_DSCF7466", 2), he("J06_DSCF7469", 2), he("J06_DSCF7481", 2), pl("J06_DSCF7474", 4), he("J06_DSCF7482", 4), he("SAV_DSCF7487", 4), he("CLA_DSCN3742", 4, k=.55),
        vis("V_cerf", 10, "luma", .9, dit=["On dit qu'un cerf broute au toit du Valhalla."]), he("J08_DSCF7672", 9, "luma", .9, dit=["Ceux-ci broutent au bord du monde."]),
        he("J08_DSCF7652", 3, "aile", .6), he("J08_DSCF7645", 3), pl("J08_DSCF7661", 3), pl("J08_DSCF7673", 3), pl("SOP_IMG_0525", 4),
        he("J06_DSCF7491", 8, "luma", .8, dit=["Ils nous regardèrent passer, sans crainte."]),
    ], fin=2.)
def compagnie():
    m = mus("SP2_a"); p = PAS[0]; return Chapter("La Compagnie", m, 0, [
        P(Chap("J02_DSCF7050", "La Compagnie", "venue du Sud, par la mer"), 12), P(SeaMap(), 38, "luma", .8),
        pl("J01_DSCF7017", 10, "luma", .8, dit=["Ils étaient partis d'une ville", "de briques et de bateaux,"], k=.7, haut=True), pl("J01_DSCF7007", 2, k=.7), pl("J01_DSCF7013", 2, k=.7), pl("J01_DSCF7020", 2, k=.7), pl("J01_DSCF7028", 2, k=.7),
        pl("J02_DSCF7036", 4, "glisse", .4, k=.8), pl("J02_DSCF7041", 4, k=.8), pl("J02_DSCF7057", 4, k=.6),
        pl("J02_DSCF7055", 10, "luma", .9, dit=["avaient traversé la brume,"]), pl("J02_DSCF7054", 4),
        pl("J02_DSCF7067", 8, "fondu", .6, dit=["et dressé leur camp au bout du monde."]), pl("J02_DSCF7068", 4), pl("ANL_A_camp", 4, k=.8),
        P(tri(["J09_IMG_0114", "ANL_P1010257", "J09_IMG_0117", "ANL_P1010259"], p, k=.7), 10, "glisse", .4),
        vi("ANL_00077", 4.8, 6, "coupe", k=.6, cy=0.), pl("ANL_P1010267", 6, k=.7), pl("SOP_IMG_6139", 4, k=.7), pl("DAN_IMG_2319", 4, k=.7), pl("ANL_P1010453", 4, k=.7), pl("DAN_IMG_2557", 4, k=.7), pl("ANL_P1010458", 4, k=.7),
        pl("J08_DSCF7632", 4, k=.7), pl("J08_DSCF7668", 4, k=.7), pl("J08_DSCF7671", 4, k=.7),
        vi("ANL_00080", 3.5, 12, "luma", .7, k=.6, dit=["Il y eut même un héros", "pour se baigner chez les géants."]),
        pl("CLA_DSCN3769", 6, "brise", .6, k=.8), pl("J09_DSCF7683", 10, "luma", .8, dit=["Telle était la compagnie."], k=.8),
    ], fin=1.6)
def crete():
    m = mus("SP5_a"); return Chapter("La Crête des vents", m, 0, [
        P(Chap("J08_DSCF7626", "La Crête des vents", "là où le ciel touche la pierre"), 14),
        pl("J07_DSCF7554", 12, "luma", .7, dit=["Ils montèrent jusqu'à la crête des vents,", "pour voir le royaume entier."]),
        pl("J07_DSCF7557", 4), pl("J07_DSCF7558", 4), pl("SOP_IMG_0394", 4, "glisse", .35), pl("DAN_IMG_2473", 4), pl("J07_DSCF7561", 4), pl("J07_DSCF7564", 2, "brise", .5), pl("J07_DSCF7562", 2), pl("SOP_IMG_0376", 4), pl("SOP_IMG_0400", 4),
        pl("MAD_P1010095", 4, "glisse-", .35, k=.8), pl("ANL_P1010449", 4, k=.8), pl("ANL_P1010451", 4, k=.8), pl("J08_DSCF7609", 4, k=.8), pl("J08_DSCF7611", 4, k=.8),
        pl("J08_DSCF7618", 4, "zoom", .5), pl("J08_DSCF7619", 4), pl("J08_DSCF7622", 4), pl("J08_DSCF7626", 4), pl("J08_DSCF7628", 4, k=.8), pl("J08_DSCF7629", 4, k=.8),
        vi("MADv_P1010201", 24, 10, "luma", .6), pl("J08_DSCF7605", 6, "fondu", .5),
        pl("J08_DSCF7608", 14, "luma", .7, dit=["Et le royaume était immense."]), pl("J08_DSCF7621", 8),
    ], fin=1.6)
def retour():
    m = mus("SP8_a"); return Chapter("Le retour", m, 0, [
        pl("J10_DSCF7707", 9, "coupe", dit=["Puis il fallut redescendre", "vers les maisons des hommes."]), pl("J10_DSCF7710", 4), pl("J10_DSCF7730", 4), pl("J10_DSCF7731", 4, k=.8),
        pl("J10_DSCF7704", 10, "luma", .9, ancre=(.42, .30), z=(1.0, 1.0), dit=["L'ours blanc, lui, ne se montra jamais.", "On ne le vit qu'au musée, et c'est très bien ainsi."], k=.6),
        pl("J10_DSCF7764", 9, "fondu", .8, dit=["Voilà ce qui fut conté, le dernier soir."], k=.35),
        he("J03n_DSCF7353", 2, "brise", .6), pl("J06_DSCF7509", 2), he("J06_DSCF7468", 2), pl("SOP_IMG_0193", 2), pl("J07_DSCF7554", 2), he("J08_DSCF7672", 2), pl("J09_DSCF7695", 2), pl("J03n_DSCF7305", 2),
        pl("J10_DSCF7716", 10, "luma", .9, k=.5), he("J03n_DSCF7343", 12, "luma", 1.0, dit=["Et l'on dit que là-haut,", "le renard veille encore."]),
        P(Titre("J03_DSCF7198", "Spitzberg", "juillet 2016"), 14, "noir", 1.2),
    ], fin=3.)
def film(): return [banquet(), terre(), renard(), geants(), seigneurs(), compagnie(), crete(), retour()]
