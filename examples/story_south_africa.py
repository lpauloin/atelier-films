"""story.py: the film, shot by shot. Durations in music beats (1 beat ~ 0.53 s)."""

from atelier.core.montage import *

WHITE = (245, 250, 255)
GOLD = (70, 170, 255)


def sun(o, t, re):
    return bloom(rays(o, t=t, strength=0.75), 0.45)


def title(txt, y=0.56, size=0.34, colour=WHITE, subtitle=None, delay=0.3):
    def f(o, t, re):
        o = write_text(o, txt, 0.5, y, size, "big", colour, t=t - delay, out=re - 0.15, spacing=0.01)
        return (
            write_text(o, subtitle, 0.5, y + size * 0.42 + 0.05, 0.034, "demi", colour, t=t - delay - 0.7, out=re - 0.15, spacing=0.35, step=0.02)
            if subtitle
            else o
        )

    return f


def title2(o, t, re):
    o = write_text(o, "AFRIQUE", 0.735, 0.33, 0.21, "big", WHITE, t=t - 0.3, out=re - 0.15, spacing=0.02)
    o = write_text(o, "DU SUD", 0.735, 0.53, 0.21, "big", WHITE, t=t - 0.55, out=re - 0.15, spacing=0.045)
    return write_text(o, "PRÉNOM  &  PRÉNOM   ·   OCTOBRE 2022", 0.735, 0.625, 0.030, "demi", WHITE, t=t - 1.3, out=re - 0.15, spacing=0.22, step=0.02)


def title_card(visual, txt, subtitle, beats=8, hz=0.64, tr="crossfade"):
    def d(o, t, re):
        o = write_text(o, txt, 0.5, 0.30, 0.20, "big", WHITE, t=t - 0.25, out=re - 0.2, spacing=0.02)
        return write_text(o, subtitle, 0.5, 0.43, 0.034, "demi", WHITE, t=t - 0.9, out=re - 0.2, spacing=0.35, step=0.02)

    return P(Visual(visual, hz), beats, tr, dt=0.7, over=d, specks=0.25)


def ph(n, b=8, direction="forward", name=None, tr="cut", frame=None, strength=1.0, flat=False, side="l", **k):
    v = Photo(n, frame, direction, strength, flat=True) if flat else Dolly(n, frame, direction, strength)
    return P(v, b, tr, name=name, side=side, **k)


def vid(n, start, b=8, name=None, tr="cut", speed=1.0, **k):
    return P(Video(n, start, b * 0.56 * speed + 1.2, speed), b, tr, name=name, **k)


def burst(ns, b, per=2, name=None, tr="cut", frame=None, **k):
    """burst: same framing for all, one image every `per` beats"""
    return P(Burst([Photo(n, frame, "forward", 0.5, flat=True) for n in ns], [i * per * 0.535 for i in range(len(ns))]), b, tr, name=name, **k)


def wall(panels, b=8, name=None, tr="cut", framings=None, **k):
    """split screen: panels = [(n, x, y, w, h, entry (beats), direction)]"""
    return P(
        Split([(Photo(n, framings(n, 0.24) if framings else None, "forward", 0.6, flat=True), x, y, w, h, e * 0.535, s) for n, x, y, w, h, e, s in panels]),
        b,
        tr,
        name=name,
        **k,
    )


def phone(n):
    return "Phone/" + n


def overture():
    return Chapter(
        "Dawn",
        "1_Aube_a",
        0,
        [
            ph(
                2747,
                12,
                flat=True,
                over=lambda o, t, re: write_text(
                    sun(o, t, re), "PARC KRUGER  ·  5 H 40", 0.5, 0.88, 0.030, "demi", WHITE, t=t - 2.2, out=re - 0.3, spacing=0.4, step=0.03, shadow=0.3
                ),
            ),
            ph(2720, 8, "right", tr="crossfade", dt=1.0),
            ph(2725, 8, "forward", tr="crossfade", dt=0.8),
            ph(2727, 8, "left", tr="crossfade", dt=0.8, flat=True),
            ph(3728, 8, flat=True, tr="crossfade", dt=0.8, over=sun),
            ph(2736, 8, "up", tr="crossfade", dt=0.8),
            ph(3512, 12, flat=True, tr="crossfade", dt=0.8, over=sun, specks=0.3),
            ph(3093, 16, "back", tr="sun", dt=0.6, text=title2),
            ph(3808, 4, tr="zoom", dt=0.3),
            ph(3335, 4, "right"),
            ph(3689, 4),
            ph(3757, 4),
            ph(3081, 4, "left"),
            ph(3452, 4),
            ph(3525, 4),
            ph(2627, 4),
            ph(3738, 4, "right"),
            ph(3792, 4, "left"),
            ph(3566, 4),
            ph(3837, 8),
        ],
        end=1.5,
    )


def red_earth():
    return Chapter(
        "Red earth",
        "2_Piste_a",
        0,
        [
            title_card("track", "TERRE ROUGE", "MARLOTH PARK  ·  AUX PORTES DU KRUGER"),
            ph(phone("IMG-20221014-WA0013.jpeg"), 4, flat=True, tr="crossfade", dt=0.5),
            ph(2465, 8, "right", "COBE À CROISSANT", tr="slide"),
            ph(2469, 8, "left", "GRAND KOUDOU"),
            ph(2538, 8, "forward"),
            wall([(2595, 0, 0, 0.5, 1, 0, "b"), (2593, 0.5, 0, 0.5, 0.5, 1, "r"), (2836, 0.5, 0.5, 0.5, 0.5, 2, "r")], 12, "GUIB  ·  IMPALA"),
            ph(3081, 8, "right", "ZÈBRE DE BURCHELL", tr="slide-"),
            ph(3643, 8, "left"),
            ph(3755, 8, flat=True),
            ph(2668, 8, "forward", "GNOU BLEU"),
            ph(3987, 8, "right", "PHACOCHÈRE"),
            ph(2627, 8, "forward", "GIRAFE", tr="rise"),
            ph(2656, 8, "right"),
            wall([(3763, 0, 0, 0.34, 1, 0, "b"), (3776, 0.34, 0, 0.32, 1, 1, "t"), (3639, 0.66, 0, 0.34, 1, 2, "b")], 12),
            vid(3247, 6, 8),
            ph(2904, 4, "right", "CHOUCADOR", tr="zoom", dt=0.3),
            ph(2935, 4, "left"),
            vid(2526, 3, 8, "TISSERINS"),
            ph(2969, 8, "forward", "VERVET", tr="slide"),
            ph(2740, 8),
            ph(3415, 4, "right", "BABOUIN CHACMA"),
            ph(3429, 4),
            ph(3792, 8, "left"),
            ph(3738, 8, "right", "CALAO TERRESTRE"),
            ph(3678, 8, "left", "TORTUE LÉOPARD"),
            ph(3109, 8, flat=True, tr="crossfade", dt=0.8),
        ],
        end=1.5,
    )


def giants():
    return Chapter(
        "Giants",
        "3_Geants_b",
        0,
        [
            title_card("river", "GÉANTS", "LE PEUPLE DES ÉLÉPHANTS", 16),
            ph(3511, 8, flat=True, tr="crossfade", dt=0.9, over=sun),
            ph(2788, 8, "forward", tr="crossfade", dt=0.8),
            ph(2766, 8, "forward", "ÉLÉPHANT D'AFRIQUE", text=None),
            ph(2855, 8, "right"),
            vid(2854, 20, 16),
            ph(2804, 8, "forward"),
            ph(2807, 4),
            ph(2806, 4),
            ph(3053, 8, "right", tr="slide"),
            ph(3055, 8, "left"),
            vid(3873, 1, 8),
            ph(3405, 4),
            ph(3407, 4),
            vid(3412, 4, 12),
            burst([3768, 3769, 3770, 3771, 3772, 3773], 12, 2, tr="sun", over=sun),
            ph(3746, 8),
            ph(2861, 8, "right"),
            ph(3870, 8, "left"),
            ph(3867, 8),
            burst([3684, 3685, 3686, 3687, 3688, 3689, 3690, 3691], 8, 1, tr="zoom", dt=0.3),
            ph(3691, 12, "forward", text=title("GÉANTS", 0.60, 0.50)),
            ph(3433, 12, flat=True, tr="crossfade", dt=1.0, over=sun),
        ],
        end=2.0,
    )


def big_cats():
    return Chapter(
        "Big cats",
        "4_Fauves_b",
        0,
        [
            title_card("night", "FAUVES", "CEUX QUI CHASSENT", 16),
            ph(3517, 8, flat=True, tr="crossfade", dt=0.8),
            ph(3802, 8, flat=True, tr="crossfade", dt=0.8),
            ph(3331, 4, name="LÉOPARD", tr="zoom", dt=0.3),
            ph(3340, 4),
            ph(3344, 4),
            ph(3347, 4),
            vid(3349, 0, 8),
            ph(3335, 12, "right", text=title("FAUVES", 0.55, 0.50)),
            ph(3450, 4, "forward", "HYÈNE TACHETÉE", tr="slide"),
            ph(3452, 4),
            ph(3454, 4),
            ph(3456, 4),
            vid(3443, 6, 8),
            ph(3753, 8, "right"),
            ph(3542, 8, "forward", "LION", tr="rise"),
            ph(3543, 4),
            ph(3544, 8, "left"),
            ph(3547, 4),
            ph(3807, 8, "right", "LIONCEAUX", tr="crossfade", dt=0.8),
            ph(3808, 8),
            ph(3828, 8, "left"),
            ph(3836, 4),
            ph(3837, 4),
            ph(3832, 8),
            ph(3829, 12, "forward"),
        ],
        end=2.0,
    )


def water():
    return Chapter(
        "Along the water",
        "2_Piste_b",
        8,
        [
            ph(3566, 16, "forward", tr="crossfade", dt=0.9, text=title("AU FIL DE L'EAU", 0.34, 0.17, WHITE, "RIVIÈRES SABIE ET CROCODILE")),
            vid(3558, 2, 8, "HIPPOPOTAME"),
            ph(3466, 8, "forward", frame=(0.02, 0.22, 0.62)),
            ph(2960, 8, "right"),
            ph(2880, 8, "left", "CROCODILE DU NIL", tr="slide"),
            ph(3560, 8, "forward"),
            ph(3525, 8, "forward", "BUFFLE D'AFRIQUE", tr="zoom", dt=0.3),
            ph(3710, 8, "right"),
            ph(3701, 8, flat=True),
            ph(3575, 8, "forward", "COBE À CROISSANT", tr="rise-"),
            ph(3757, 8),
            wall(
                [(3555, 0, 0, 0.5, 0.5, 0, "l"), (3843, 0.5, 0, 0.5, 0.5, 1, "r"), (3498, 0, 0.5, 0.5, 0.5, 2, "l"), (3942, 0.5, 0.5, 0.5, 0.5, 3, "r")],
                12,
                "AIGRETTE  ·  HÉRON  ·  BATELEUR  ·  CALAOS",
            ),
            ph(3586, 4, name="SCINQUE"),
            ph(3661, 4, name="VARAN"),
            ph(3968, 8, "forward", "IMPALAS"),
            ph(3938, 8, "right", "GNOUS"),
            ph(3727, 8, "left", tr="crossfade", dt=0.8, flat=True, over=sun),
            ph(3239, 8, flat=True, tr="crossfade", dt=0.8, over=sun),
            ph(3796, 8, flat=True, tr="crossfade", dt=1.0),
        ],
        end=2.0,
    )


WHALES = json.load(open(D + "/work/whales.json"))


def whale_crop(n, l=0.34):
    x, y, _ = WHALES[str(n)]
    cx, cy = x + 0.12, y + 0.1012
    return (min(1 - l, max(0, cx - l / 2)), min(1 - l * 0.845, max(0, cy - l * 0.4225)), l)


def ocean():
    return Chapter(
        "Ocean",
        "5_Ocean_a",
        4,
        [
            title_card("ocean", "OCÉAN", "DE LA ROUTE DES JARDINS À HERMANUS", 16, 0.60),
            ph(3997, 8, "right", flat=True, tr="crossfade", dt=0.9),
            ph(3999, 8, flat=True, tr="crossfade", dt=0.8),
            ph(4010, 8, "left", flat=True, tr="crossfade", dt=0.8),
            ph(4072, 8, flat=True, tr="crossfade", dt=0.8),
            vid(4092, 11.5, 8, tr="zoom", dt=0.3),
            burst([4021, 4022, 4023, 4024], 8, 2),
            ph(4090, 4, flat=True),
            ph(4006, 4, flat=True),
            vid(4008, 8.5, 12),
            ph(4009, 8, "forward"),
            ph(4078, 8, "forward", tr="slide"),
            ph(4081, 4, flat=True, tr="crossfade", dt=0.5),
            ph(4096, 4, flat=True),
            ph(4111, 8, "up", flat=True, tr="rise"),
            ph(4105, 8, flat=True),
            vid(4108, 2, 8),
            ph(4149, 8, "forward", flat=True, tr="zoom", dt=0.3),
            wall([(4155, 0, 0, 0.34, 1, 0, "b"), (4161, 0.34, 0, 0.33, 1, 1, "t"), (4165, 0.67, 0, 0.33, 1, 2, "b")], 12),
            ph(4168, 8, flat=True, over=sun),
            ph(4124, 8, "forward", "GOÉLAND DOMINICAIN", tr="slide"),
            ph(4127, 8),
            ph(4282, 4, flat=True, tr="zoom", dt=0.3),
            ph(4286, 4, flat=True),
            ph(4287, 8, flat=True),
            ph(4133, 8, "forward", "CORMORAN"),
            ph(4205, 8, "forward", "DAMAN DES ROCHERS"),
            ph(4175, 4),
            ph(4184, 4),
            ph(4208, 8, "right"),
            wall(
                [(4212, 0, 0, 0.5, 0.5, 0, "l"), (4214, 0.5, 0, 0.5, 0.5, 1, "r"), (4223, 0, 0.5, 0.5, 0.5, 2, "l"), (4237, 0.5, 0.5, 0.5, 0.5, 3, "r")],
                16,
                "BALEINES FRANCHES AUSTRALES  ·  HERMANUS",
                tr="crossfade",
                dt=0.8,
                framings=whale_crop,
            ),
            P(Burst([Photo(n, whale_crop(n), "forward", 0.4, flat=True) for n in (4222, 4223, 4236, 4237, 4244, 4245)], [i * 2 * 0.52 for i in range(6)]), 12),
            ph(4437, 8, flat=True, tr="crossfade", dt=0.8),
            ph(4460, 8, flat=True),
            ph(4514, 8, flat=True),
            ph(4508, 8, flat=True),
            burst([4510, 4511], 8, 4),
            burst([4663, 4664, 4665], 8, 2),
            ph(4662, 12, flat=True, name="BALEINE FRANCHE AUSTRALE"),
            ph(4689, 8, "forward", flat=True),
            ph(4288, 8, "right", flat=True, tr="crossfade", dt=0.8),
            ph(4194, 8, flat=True, tr="crossfade", dt=0.9, over=sun),
            ph(4197, 8, flat=True, tr="crossfade", dt=0.9, over=sun),
            ph(4198, 8, flat=True, tr="crossfade", dt=0.9, over=sun),
            ph(4199, 8, flat=True, tr="crossfade", dt=1.0),
        ],
        end=2.5,
    )


def final():
    def end(o, t, re):
        o = write_text(o, "AFRIQUE DU SUD", 0.5, 0.30, 0.13, "big", WHITE, t=t - 1.0, out=re - 0.6, spacing=0.06, step=0.05)
        return write_text(o, "PRÉNOM  &  PRÉNOM   ·   OCTOBRE 2022", 0.5, 0.40, 0.030, "demi", WHITE, t=t - 2.4, out=re - 0.6, spacing=0.3, step=0.025)

    g = [3808, 3335, 3689, 3757, 4460, 2627, 3525, 4124, 3837]
    g = [3808, 3335, 3689, 3757, 4662, 2627, 5113, 4932, 3837]
    return Chapter(
        "Final",
        "1_Aube_b",
        72,
        [
            ph(2725, 8, "forward", tr="crossfade", dt=1.2, over=title("DEUX AMIS", 0.82, 0.11, WHITE, "ET DES MILLIERS DE KILOMÈTRES", delay=0.8)),
            ph(phone("20221104_163507.jpg"), 8, flat=True, tr="crossfade", dt=0.8, frame=(0, 0.03, 1)),
            ph(phone("20221031_130153.jpg"), 8, flat=True, tr="crossfade", dt=0.8, frame=(0, 0.03, 1)),
            ph(phone("IMG-20221110-WA0010.jpeg"), 8, flat=True, tr="crossfade", dt=0.8),
            ph(4009, 4, tr="zoom", dt=0.3),
            ph(5062, 4),
            ph(4155, 4),
            ph(phone("20221108_101659.jpg"), 4, flat=True, frame=(0, 0.12, 1)),
            wall(
                [
                    (phone("20221108_183822.jpg"), 0, 0, 0.5, 0.5, 0, "l"),
                    (phone("IMG-20221015-WA0001.jpg"), 0.5, 0, 0.5, 0.5, 1, "r"),
                    (phone("20221031_101515.jpg"), 0, 0.5, 0.5, 0.5, 2, "l"),
                    (phone("20221102_164641.jpg"), 0.5, 0.5, 0.5, 0.5, 3, "r"),
                ],
                8,
            ),
            wall([(n, (i % 3) / 3, (i // 3) / 3, 1 / 3, 1 / 3, i, "lrtb"[i % 4]) for i, n in enumerate(g)], 16),
            vid(3349, 0, 8),
            ph(3829, 8, "forward"),
            wall([(5100, 0, 0, 0.40, 1, 0, "b"), (4198, 0.40, 0, 0.60, 1, 1, "r")], 8, tr="crossfade", dt=0.6),
            ph(4197, 12, flat=True, tr="crossfade", dt=1.2, over=sun),
            ph(4199, 12, flat=True, tr="crossfade", dt=1.2),
            ph(5320, 16, flat=True, tr="crossfade", dt=1.5, strength=0.6, over=end),
            P(Black((6, 6, 8)), 8, "crossfade", dt=1.5),
        ],
        end=4.5,
    )


def cap():
    def t(o, t_, re):
        return write_text(
            write_text(o, "VERS LE CAP", 0.5, 0.45, 0.16, "big", WHITE, t=t_ - 0.5, out=re - 0.2, spacing=0.04, shadow=0.25),
            "FRANSCHHOEK  ·  ROBBEN ISLAND  ·  BONNE-ESPÉRANCE",
            0.5,
            0.56,
            0.030,
            "demi",
            WHITE,
            t=t_ - 1.4,
            out=re - 0.2,
            spacing=0.3,
            step=0.02,
        )

    return Chapter(
        "The Cape",
        "5_Ocean_b",
        0,
        [
            P(Video(4825, 15, 10.5), 16, "crossfade", dt=1.0, over=t),
            ph(4806, 8, "right", flat=True, tr="crossfade", dt=0.8),
            ph(4801, 8, flat=True, tr="crossfade", dt=0.8),
            wall([(4809, 0, 0, 0.30, 1, 0, "b"), (4815, 0.30, 0, 0.70, 1, 1, "r")], 8, tr="crossfade", dt=0.6),
            ph(4690, 8, flat=True, tr="crossfade", dt=0.8),
            ph(4839, 8, "left", flat=True, tr="crossfade", dt=0.8),
            ph(4840, 8, flat=True, tr="crossfade", dt=0.8),
            ph(4844, 8, flat=True, tr="zoom", dt=0.3, name="ROBBEN ISLAND"),
            ph(4902, 8, flat=True, tr="crossfade", dt=0.6),
            ph(4903, 8, flat=True, tr="crossfade", dt=0.6),
            ph(4909, 8, "right", flat=True, tr="crossfade", dt=0.6),
            ph(4932, 8, "forward", "OTARIE À FOURRURE", tr="slide"),
            ph(4956, 4),
            vid(4936, 3, 8),
            ph(4983, 4, flat=True, tr="zoom", dt=0.3),
            ph(5233, 4, flat=True),
            ph(5218, 4, flat=True),
            ph(5294, 4, flat=True),
            ph(4995, 8, "right", flat=True, name="HOUT BAY"),
            ph(5007, 8, "forward", "AGAME"),
            ph(5009, 4, flat=True),
            ph(5022, 4, flat=True),
            ph(5028, 8, "forward", flat=True, tr="slide"),
            ph(5030, 4, flat=True),
            ph(5064, 8, "forward", "BONTEBOK"),
            ph(5070, 8, "right", "AUTRUCHES"),
            ph(5075, 4, "left"),
            ph(5093, 8, "forward", flat=True, name="CAP DE BONNE-ESPÉRANCE", tr="rise"),
            ph(5097, 8, flat=True),
            ph(5113, 8, "forward", "MANCHOT DU CAP", tr="zoom", dt=0.3, frame=(0.10, 0, 0.90)),
            ph(5161, 8),
            ph(5326, 4, flat=True),
            ph(5342, 4),
            ph(5376, 8, "forward", flat=True),
            ph(5390, 4, flat=True),
            ph(5177, 8, flat=True, tr="crossfade", dt=0.6),
            ph(5306, 8, "right", flat=True, tr="crossfade", dt=0.8),
            ph(5196, 8, flat=True, tr="crossfade", dt=0.9),
        ],
        end=2.5,
    )


def film():
    return [overture(), red_earth(), giants(), water(), big_cats(), ocean(), cap(), final()]
