"""story.py: Spitsbergen, a Nordic tale. The story starts on the last evening and goes back through the encounters; shots counted in music beats."""

import json
from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *
from atelier.maps.sea_chart import SeaMap

R = json.load(open(D + "/work/rhythm.json"))
STEP = [0.5]


def mus(m):
    STEP[0] = 60 / R[m]["bpm"]
    return m


def pl(n, T, tr="cut", dt=0.5, **k):
    return P(FullFrame(n, step=STEP[0], **k), T, tr, dt)


def visual(n, T, tr="cut", dt=0.5, z=(1.13, 1.22), anchor=(0.45, 0.42), **k):
    return P(
        FullFrame(n, z=z, anchor=anchor, k=0.25, **k), T, tr, dt
    )  # generated visual: framed so that the watermark in the bottom right corner falls outside the frame


def he(n, T, tr="cut", dt=0.5, **k):
    return P(Hero(n, step=STEP[0], **k), T, tr, dt)


def banquet():
    m = mus("SP7_a")
    return Chapter(
        "The last evening",
        m,
        0,
        [
            visual("V_valhalla", 16, said=["Le dernier soir, dans la halle des voyageurs,", "on leva les verres comme au banquet des dieux."], z=(1.14, 1.24)),
            pl("J10_DSCF7762", 4, "black", 0.5, k=0.35),
            pl("J10_DSCF7757", 2, k=0.35),
            pl("J10_DSCF7765", 4, k=0.35),
            pl("J10_DSCF7766", 4, k=0.35),
            pl("J10_DSCF7755", 2, k=0.35),
            pl("J10_DSCF7768", 2, k=0.35),
            pl("J10_DSCF7763", 4, k=0.35),
            P(Narration("J10_DSCF7770", ["Et chacun conta ce qu'il avait vu,", "là-haut, au pays des géants."]), 14, "crossfade", 0.6),
        ],
        end=1.6,
    )


def land():
    m = mus("SP1_a")
    return Chapter(
        "The land of winter",
        m,
        0,
        [
            P(Title("J03_DSCF7102", "Spitzberg", "un conte du Nord"), 13),
            pl("J03_DSCF7104", 10, "luma", 1.2, said=["On raconte qu'au nord du nord,", "il est une terre que l'hiver n'a jamais quittée."]),
            pl("J03_DSCF7193", 4, "crossfade", 0.7),
            pl("J03_DSCF7078", 8, "luma", 1.0, tilt=(0.66, 0.36)),
            pl("SAV_DSCF7499", 7, "crossfade", 0.8),
            visual("V_odin", 11, "luma", 1.0, top=True, said=["Odin y envoie ses messagers ailés,", "pour savoir qui ose y marcher."]),
            pl("SAV_DSCF7268", 4, "wing", 0.7),
            pl("J03_DSCF7271", 4, "wing", 0.7),
            pl("J03_DSCF7097", 4),
            visual("V_giants", 10, "luma", 1.0, said=["Là dorment les géants du givre."]),
            pl("J06_DSCF7509", 5, "luma", 0.9, bloom=0.5),
            pl("J09_IMG_0127", 4, "shattering", 0.9, bloom=0.5),
            pl("J07_DSCF7591", 4),
            pl("J07_DSCF7563", 4, "zoom", 0.6),
            visual("V_longship", 11, "luma", 1.0, anchor=(0.42, 0.62), top=True, said=["Cet été-là, une compagnie vint du Sud,", "par la mer."]),
            pl("J09_DSCF7695", 5, "crossfade", 0.8),
            pl("J03n_DSCF7305", 9, "crossfade", 0.8, said=["Elle planta ses tentes au pied des glaces."]),
        ],
        end=2.0,
    )


def fox():
    m = mus("SP4_b")
    p = STEP[0]
    return Chapter(
        "The legend of the Fox",
        m,
        0,
        [
            P(ChapterCard("J03n_DSCF7306", "La légende du Renard", "celui qui vint dans la nuit sans nuit"), 10),
            visual("V_bear", 14, "luma", 0.8, said=["Chaque nuit, l'un d'eux veillait,", "car l'ours blanc rôde sur ces rivages."]),
            pl("J03n_DSCF7302", 6, "crossfade", 0.6),
            pl("J03n_DSCF7300", 4),
            pl("J03n_DSCF7354", 4),
            pl("J03n_DSCF7343", 10, "wing", 0.6, said=["Mais ce fut un autre qui vint."]),
            he("J03n_DSCF7346", 2, "shattering", 0.5),
            he("J03n_DSCF7352", 2),
            he("J03n_DSCF7343", 2),
            he("J03n_DSCF7351", 2),
            he("J03n_DSCF7353", 10, name="Renard polaire", subtitle="le gardien des grèves"),
            he("J03n_DSCF7353", 2, "cut", anchor=(0.58, 0.47), z=(1.45, 1.47)),
            he("J03n_DSCF7353", 2, anchor=(0.60, 0.45), z=(2.0, 2.03)),
            he("J03n_DSCF7343", 2, anchor=(0.60, 0.50), z=(1.8, 1.83)),
            he("J03n_DSCF7351", 2, anchor=(0.74, 0.43), z=(1.9, 1.93)),
            he("J03n_DSCF7351", 14, "luma", 0.7, said=["Petit frère de Loki, curieux et sans peur,", "il fit le tour du camp, et s'en alla."]),
            pl("J03_DSCF7209", 4, "crossfade", 0.6),
            pl("J03_DSCF7196", 6),
        ],
        end=1.6,
    )


def vi(n, start, T, tr="cut", dt=0.5, speed=1.0, **k):
    return P(Film(n, start, round(T * STEP[0] * speed + 1.2, 1), speed, **k), T, tr, dt)


def giants():
    m = mus("SP3_b")
    return Chapter(
        "The Frost Giants",
        m,
        0,
        [
            P(ChapterCard("J07_DSCF7591", "Les Géants du givre", "ils dorment debout, les pieds dans la mer"), 8),
            pl("J06_DSCF7525", 9, "luma", 1.0, said=["Les anciens les nommaient Jötnar.", "Nul ne les réveille sans trembler."], bloom=0.5),
            pl("SOP_IMG_0330", 6, "crossfade", 0.7, tilt=(0.64, 0.38)),
            pl("CLA_DSCN3748", 7, "luma", 0.9, tilt=(0.66, 0.36)),
            pl("J06_DSCF7503", 6, "crossfade", 0.8),
            pl("J09_IMG_0128", 4, "shattering", 0.9, bloom=0.5),
            pl("SOP_IMG_0193", 9, "luma", 1.0, said=["Alors la compagnie mit ses drakkars à l'eau,", "et s'en alla saluer les géants."]),
            vi("MADv_P1010261", 15.5, 7, "wing", 0.8),
            pl("SOP_IMG_0176", 3),
            pl("ANL_P1010267", 4),
            pl("J04_IMG_0094", 3),
            pl("J04_IMG_0113", 4, "luma", 0.8, bloom=0.4),
            pl("J04_IMG_0081", 3),
            vi("MADv_P1010263", 13.5, 7, "crossfade", 0.6),
            pl("J09_IMG_0125", 8, "luma", 0.9, said=["Si petits, sous leurs murailles bleues."]),
            pl("ANL_P7180048", 4),
            pl("J07_DSCF7563", 2, "shattering", 0.8),
            pl("J07_DSCF7565", 2),
            vi("MADv_P1010270", 4, 5, "cut"),
            pl("J09_DSCF7681", 3),
            pl("J09_DSCF7678", 8, "luma", 0.9, said=["Ils marchèrent même sur le dos du plus vieux."]),
            pl("J05_DSCF7422", 4),
            pl("J07_DSCF7588", 4, "crossfade", 0.7, bloom=0.5),
            pl("J07_DSCF7590", 5, bloom=0.5),
        ],
        end=2.0,
    )


def lords():
    m = mus("SP6_a")
    return Chapter(
        "The Lords of the tundra",
        m,
        0,
        [
            P(ChapterCard("SAV_DSCF7456", "Les Seigneurs de la toundra", "ils portent la forêt sur leur front"), 10),
            pl("SAV_DSCF7456", 10, "luma", 1.0, said=["Un matin, sur la crête, une ombre couronnée."], k=1.1),
            pl("SAV_DSCF7454", 4),
            pl("J05_DSCF7370", 4, "crossfade", 0.6),
            he("J06_DSCF7468", 10, "luma", 0.8, name="Renne du Svalbard", subtitle="plus petit, plus rond, les pattes courtes", bottom=True),
            he("J06_DSCF7465", 2, "shattering", 0.5),
            he("J06_DSCF7466", 2),
            he("J06_DSCF7469", 2),
            he("J06_DSCF7481", 2),
            pl("J06_DSCF7474", 4),
            he("J06_DSCF7482", 4),
            he("SAV_DSCF7487", 4),
            he("CLA_DSCN3742", 4, k=0.55),
            visual("V_stag", 10, "luma", 0.9, said=["On dit qu'un cerf broute au toit du Valhalla."]),
            he("J08_DSCF7672", 9, "luma", 0.9, said=["Ceux-ci broutent au bord du monde."]),
            he("J08_DSCF7652", 3, "wing", 0.6),
            he("J08_DSCF7645", 3),
            pl("J08_DSCF7661", 3),
            pl("J08_DSCF7673", 3),
            pl("SOP_IMG_0525", 4),
            he("J06_DSCF7491", 8, "luma", 0.8, said=["Ils nous regardèrent passer, sans crainte."]),
        ],
        end=2.0,
    )


def company():
    m = mus("SP2_a")
    p = STEP[0]
    return Chapter(
        "The Company",
        m,
        0,
        [
            P(ChapterCard("J02_DSCF7050", "La Compagnie", "venue du Sud, par la mer"), 12),
            P(SeaMap(), 38, "luma", 0.8),
            pl("J01_DSCF7017", 10, "luma", 0.8, said=["Ils étaient partis d'une ville", "de briques et de bateaux,"], k=0.7, top=True),
            pl("J01_DSCF7007", 2, k=0.7),
            pl("J01_DSCF7013", 2, k=0.7),
            pl("J01_DSCF7020", 2, k=0.7),
            pl("J01_DSCF7028", 2, k=0.7),
            pl("J02_DSCF7036", 4, "slide", 0.4, k=0.8),
            pl("J02_DSCF7041", 4, k=0.8),
            pl("J02_DSCF7057", 4, k=0.6),
            pl("J02_DSCF7055", 10, "luma", 0.9, said=["avaient traversé la brume,"]),
            pl("J02_DSCF7054", 4),
            pl("J02_DSCF7067", 8, "crossfade", 0.6, said=["et dressé leur camp au bout du monde."]),
            pl("J02_DSCF7068", 4),
            pl("ANL_A_camp", 4, k=0.8),
            P(triptych(["J09_IMG_0114", "ANL_P1010257", "J09_IMG_0117", "ANL_P1010259"], p, k=0.7), 10, "slide", 0.4),
            vi("ANL_00077", 4.8, 6, "cut", k=0.6, cy=0.0),
            pl("ANL_P1010267", 6, k=0.7),
            pl("SOP_IMG_6139", 4, k=0.7),
            pl("DAN_IMG_2319", 4, k=0.7),
            pl("ANL_P1010453", 4, k=0.7),
            pl("DAN_IMG_2557", 4, k=0.7),
            pl("ANL_P1010458", 4, k=0.7),
            pl("J08_DSCF7632", 4, k=0.7),
            pl("J08_DSCF7668", 4, k=0.7),
            pl("J08_DSCF7671", 4, k=0.7),
            vi("ANL_00080", 3.5, 12, "luma", 0.7, k=0.6, said=["Il y eut même un héros", "pour se baigner chez les géants."]),
            pl("CLA_DSCN3769", 6, "shattering", 0.6, k=0.8),
            pl("J09_DSCF7683", 10, "luma", 0.8, said=["Telle était la compagnie."], k=0.8),
        ],
        end=1.6,
    )


def crest():
    m = mus("SP5_a")
    return Chapter(
        "The Ridge of winds",
        m,
        0,
        [
            P(ChapterCard("J08_DSCF7626", "La Crête des vents", "là où le ciel touche la pierre"), 14),
            pl("J07_DSCF7554", 12, "luma", 0.7, said=["Ils montèrent jusqu'à la crête des vents,", "pour voir le royaume entier."]),
            pl("J07_DSCF7557", 4),
            pl("J07_DSCF7558", 4),
            pl("SOP_IMG_0394", 4, "slide", 0.35),
            pl("DAN_IMG_2473", 4),
            pl("J07_DSCF7561", 4),
            pl("J07_DSCF7564", 2, "shattering", 0.5),
            pl("J07_DSCF7562", 2),
            pl("SOP_IMG_0376", 4),
            pl("SOP_IMG_0400", 4),
            pl("MAD_P1010095", 4, "slide-", 0.35, k=0.8),
            pl("ANL_P1010449", 4, k=0.8),
            pl("ANL_P1010451", 4, k=0.8),
            pl("J08_DSCF7609", 4, k=0.8),
            pl("J08_DSCF7611", 4, k=0.8),
            pl("J08_DSCF7618", 4, "zoom", 0.5),
            pl("J08_DSCF7619", 4),
            pl("J08_DSCF7622", 4),
            pl("J08_DSCF7626", 4),
            pl("J08_DSCF7628", 4, k=0.8),
            pl("J08_DSCF7629", 4, k=0.8),
            vi("MADv_P1010201", 24, 10, "luma", 0.6),
            pl("J08_DSCF7605", 6, "crossfade", 0.5),
            pl("J08_DSCF7608", 14, "luma", 0.7, said=["Et le royaume était immense."]),
            pl("J08_DSCF7621", 8),
        ],
        end=1.6,
    )


def return_trip():
    m = mus("SP8_a")
    return Chapter(
        "The return",
        m,
        0,
        [
            pl("J10_DSCF7707", 9, "cut", said=["Puis il fallut redescendre", "vers les maisons des hommes."]),
            pl("J10_DSCF7710", 4),
            pl("J10_DSCF7730", 4),
            pl("J10_DSCF7731", 4, k=0.8),
            pl(
                "J10_DSCF7704",
                10,
                "luma",
                0.9,
                anchor=(0.42, 0.30),
                z=(1.0, 1.0),
                said=["L'ours blanc, lui, ne se montra jamais.", "On ne le vit qu'au musée, et c'est très bien ainsi."],
                k=0.6,
            ),
            pl("J10_DSCF7764", 9, "crossfade", 0.8, said=["Voilà ce qui fut conté, le dernier soir."], k=0.35),
            he("J03n_DSCF7353", 2, "shattering", 0.6),
            pl("J06_DSCF7509", 2),
            he("J06_DSCF7468", 2),
            pl("SOP_IMG_0193", 2),
            pl("J07_DSCF7554", 2),
            he("J08_DSCF7672", 2),
            pl("J09_DSCF7695", 2),
            pl("J03n_DSCF7305", 2),
            pl("J10_DSCF7716", 10, "luma", 0.9, k=0.5),
            he("J03n_DSCF7343", 12, "luma", 1.0, said=["Et l'on dit que là-haut,", "le renard veille encore."]),
            P(Title("J03_DSCF7198", "Spitzberg", "juillet 2016"), 14, "black", 1.2),
        ],
        end=3.0,
    )


def film():
    return [banquet(), land(), fox(), giants(), lords(), company(), crest(), return_trip()]
