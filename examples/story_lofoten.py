"""story.py: Lofoten, summer 2014 — the film shot by shot. Durations in music beats.
Thread: a relief map takes us from stage to stage; at each stop, the photos (tracking moves, scrolling panoramas)."""

from atelier.core.montage import *

WHITE = (250, 252, 255)
RED = (50, 60, 225)
NAMES = {os.path.splitext(f)[0]: f for f in os.listdir(D + "/originals")}


def F(n):
    n = str(n)
    for k in (n, "DSCF" + n):
        if k in NAMES:
            return NAMES[k]
    raise FileNotFoundError(n)


DIRECTIONS = ["forward", "right", "up", "left", "back", "right", "forward", "left", "down"]
_k = [0]


def ph(n, b=4, direction=None, place=None, tr="cut", cy=0.5, strength=1.0, cx=0.5, **k):
    """photo with a tracking move; direction chosen automatically and varied when not given"""
    if direction is None:
        direction = DIRECTIONS[_k[0] % len(DIRECTIONS)]
        _k[0] += 1
    d = k.pop("over", None)
    if place:
        d0 = d
        d = lambda o, t, re: tag((d0(o, t, re) if d0 else o), place, t, re)
    return P(Slide(F(n), direction, strength, cy, cx), b, tr, over=d, **k)


def tag(o, txt, t, re, x=0.5, y=0.93):
    """place name: the same label as on the map; txt can be (text, x, y)"""
    if isinstance(txt, tuple):
        txt, x, y = txt
    e = min(max(0.0, (t - 0.35) / 0.35), max(0.0, re / 0.25))
    return pin(o, txt, x, y, min(1.0, e), 0.060)


def pano(n, b=12, direction="right", place=None, tr="crossfade", dt=0.5, **k):
    return P(Pano(F(n), direction), b, tr, dt=dt, over=(lambda o, t, re: tag(o, place, t, re)) if place else None, **k)


def sun(o, t, re):
    return bloom(rays(o, t=t, strength=0.6, colour=(0.80, 0.90, 1.0)), 0.40)


def glow(o, t, re):
    return bloom(o, 0.45, 0.70)


def wall(panels, b=8, tr="cut", **k):
    """split screen: panels = [(n, x, y, w, h, entry (beats), direction)]"""
    return P(
        Split([(Photo(F(n), None, "forward", 0.6, flat=True), x, y, w, h, e * 0.5, s) for n, x, y, w, h, e, s in panels], background=(250, 250, 246), j=0.008),
        b,
        tr,
        **k,
    )


STAGES = json.load(open(D + "/blender/map/stages.json"))["stages"]
PLACE = dict(bodo="BODØ", stamsund="STAMSUND", nusfjord="NUSFJORD", fredvang="FREDVANG", kvalvika="KVALVIKA", reine="REINE", a="Å")


def journey(k, subtitle, b=8, tr="zoom", dt=0.5):
    """one leg of the map: we leave a stage, we arrive at the next one"""
    e = STAGES[k]
    return P(
        ReliefMap("map", e["i0"] + 1, e["i1"], [(e["from"], PLACE[e["from"]], -0.2, 0.30, None), (e["towards"], PLACE[e["towards"]], 0.70, 1.0, subtitle)]),
        b,
        tr,
        dt=dt,
    )


def departure():
    def title(o, t, re):
        o = write_text(o, "LOFOTEN", 0.29, 0.47, 0.15, "big", WHITE, t=t - 0.5, out=re - 3.6, spacing=0.03, step=0.06, shadow=0.22)
        return write_text(o, "NORVÈGE  –  ÉTÉ 2014", 0.29, 0.575, 0.046, "big", WHITE, t=t - 1.3, out=re - 3.6, spacing=0.22, step=0.02, shadow=0.22)

    eu = P(
        ReliefMap("europe", 1, 210, [("paris", "PARIS", 0.12, 0.58, None), ("oslo", "OSLO", 0.34, 0.64, None), ("bodo", "BODØ", 0.56, 1.0, "CERCLE POLAIRE")]),
        12,
        over=title,
    )
    relief = P(ReliefMap("map", 1, 17, [("bodo", "BODØ", -1.0, 2.0, "CERCLE POLAIRE")]), 2, "crossfade", dt=0.7)  # the relief rises out of the flat map
    return Chapter(
        "Heading north",
        "LF1_b",
        0,
        [
            eu,
            relief,
            ph(4603, 6, "forward", tr="zoom", dt=0.5),
            ph(4601, 6, "right"),
            ph(4623, 8, "right", "BODØ", tr="slide"),
            ph(4629, 4, "forward"),
            ph(4633, 4, "left"),
            journey(0, "JOUR 2  –  FERRY"),
            ph(4641, 4, "right", tr="zoom", dt=0.4),
            ph(4656, 4, "forward"),
            ph(4659, 8, "forward", over=sun),
            ph(4647, 4, "left"),
            ph(4671, 4, "back"),
            wall([(4634, 0, 0, 0.5, 1, 0, "l"), (4669, 0.5, 0, 0.5, 1, 1, "r")], 4),
            ph(4673, 4, "forward", tr="slide"),
            ph(4676, 4, "back"),
            ph(4684, 8, "right", "STAMSUND"),
            ph("IMG_2769", 4, "forward"),
            ph(4696, 4, "left"),
            ph(4694, 4, "forward"),
            ph(4691, 4, "right"),
            ph(4686, 4, "forward"),
            ph(4697, 4, "left"),
            ph(4689, 8, "right", tr="crossfade", dt=0.6),
        ],
        end=2.0,
    )


def ridges():
    return Chapter(
        "Stamsund and Nusfjord",
        "LF2_a",
        0,
        [
            ph(4698, 4, "forward"),
            ph(4699, 4, "up"),
            ph("P1050745", 4, "right"),
            ph(4707, 8, "right", tr="slide"),
            pano(4713, 16, "right"),
            ph(4710, 4, "forward", tr="cut"),
            ph(4719, 4, "back"),
            ph(4721, 4, "forward"),
            ph(4715, 8, "down"),
            ph(4723, 4, "right"),
            ph(4727, 8, "left", tr="slide-"),
            ph(4730, 4, "forward"),
            ph(4745, 8, "forward", tr="zoom", dt=0.4),
            pano(4755, 12, "left"),
            ph(4750, 8, "up", over=glow),
            wall([("P1050750", 0, 0, 0.5, 1, 0, "l"), ("P1080628", 0.5, 0, 0.5, 1, 1, "r")], 4),
            ph(4760, 4, "right"),
            ph("P1080639", 4, "forward"),
            ph(4766, 4, "left"),
            ph("IMG_2770", 4, "forward"),
            ph("IMG_2791", 4, "back", tr="crossfade", dt=0.5),
            journey(1, "JOUR 4  –  À PIED"),
            ph(4772, 4, "right", tr="zoom", dt=0.4),
            ph("P1050807", 4, "forward"),
            ph("P1050827", 4, "back"),
            pano(4778, 12, "right"),
            ph(4792, 8, "down", tr="crossfade", dt=0.5),
            ph(4797, 4, "forward"),
            ph("P1080714", 4, "right"),
            ph("P1080732", 4, "forward"),
            wall([(4829, 0, 0, 0.34, 1, 0, "b"), (4810, 0.34, 0, 0.32, 1, 1, "t"), (4831, 0.66, 0, 0.34, 1, 2, "b")], 8),
            ph(4807, 8, "right", "NUSFJORD", tr="slide"),
            ph(4808, 4, "forward"),
            ph(4825, 8, "forward", tr="crossfade", dt=0.6),  # lull in the music: still water
            ph("P1080770", 4, "forward"),
            ph(4824, 4, "up"),
            ph("P1080796", 4, "right"),
            ph("P1080733", 8, "back", tr="crossfade", dt=0.5),
            ph(4844, 4, "left"),
            ph(4812, 4, "forward", tr="slide"),
            ph(4820, 4, "back"),
            ph(4821, 8, "right"),
        ],
        end=2.0,
    )


def mist():
    return Chapter(
        "Mist and Kvalvika",
        "LF2_b",
        0,
        [
            journey(2, "JOUR 5  –  À PIED", tr="cut"),
            ph(4846, 8, "forward", tr="crossfade", dt=0.6),
            ph("P1050923", 4, "up"),
            ph(4849, 4, "right"),
            pano(4855, 16, "right", dt=0.7),
            ph("IMG_2828", 8, "down", tr="crossfade", dt=0.6),
            ph("IMG_2839", 4, "forward"),
            ph(4860, 8, "right", "FREDVANG", tr="slide"),
            ph("IMG_2841", 4, "forward"),
            ph("IMG_2842", 4, "left"),
            ph("IMG_2853", 4, "forward"),
            ph("IMG_2876", 4, "up"),
            ph(4874, 8, "right", tr="crossfade", dt=0.6),
            journey(3, "JOUR 6  –  À PIED"),
            ph(4885, 4, "right", tr="zoom", dt=0.4),
            ph("P1080861", 4, "forward"),
            ph(4881, 8, "forward", tr="slide"),
            ph(4982, 4, "up"),
            ph(4988, 4, "forward"),
            ph(4985, 4, "right"),
            ph(4908, 4, "left"),
            ph(4878, 4, "forward"),
            ph(4888, 12, "up", tr="crossfade", dt=0.8),  # lull in the music: we climb, the beach comes into view
            pano(4890, 16, "left", ("KVALVIKA", 0.5, 0.27), tr="cut"),  # the music picks up: the panorama bursts open
            ph(4896, 8, "forward", tr="crossfade", dt=0.5),
            ph(4899, 4, "right"),
            ph(4900, 4, "back"),
            ph("P1080910", 4, "forward"),
            ph(4910, 8, "right", tr="slide"),
            pano(4913, 12, "right"),
        ],
        end=2.5,
    )


def south():
    def end(o, t, re):
        o = write_text(o, "LOFOTEN", 0.5, 0.34, 0.15, "big", WHITE, t=t - 1.0, out=re - 0.6, spacing=0.04, step=0.06, shadow=0.3)
        return write_text(o, "31 JUILLET  –  10 AOÛT 2014", 0.5, 0.43, 0.034, "big", WHITE, t=t - 2.2, out=re - 0.6, spacing=0.25, step=0.02, shadow=0.3)

    return Chapter(
        "To the end of the road",
        "LF1_a",
        0,
        [
            ph(4993, 8, "up", tr="crossfade", dt=0.6),
            ph(4998, 4, "forward"),
            ph(5001, 4, "back"),
            ph(5010, 8, "right", "KIRKEFJORD", tr="slide"),
            ph(5012, 8, "forward"),
            ph("P1060011", 4, "left"),
            journey(4, "JOUR 7  –  BATEAU"),
            ph(5315, 4, "back", tr="zoom", dt=0.4),
            ph("P1090019", 4, "forward"),
            ph(5352, 4, "forward"),
            ph(5365, 4, "right"),
            ph(5360, 4, "left"),
            ph(5376, 8, "forward", tr="slide"),
            ph(5395, 8, "right", "REINE", over=glow, tr="crossfade", dt=0.5),
            ph(5405, 8, "left"),
            ph(5424, 4, "forward"),
            ph("P1090100", 4, "back"),
            ph(5449, 8, "down", tr="rise"),
            ph(5467, 8, "right"),
            ph(5475, 4, "forward"),
            ph(5486, 4, "up"),
            ph(5492, 4, "right"),
            ph(5494, 8, "down", tr="crossfade", dt=0.5),
            journey(5, "JOUR 10  –  À PIED"),
            ph(5505, 4, "forward", tr="zoom", dt=0.4, strength=2.6, cx=0.03, cy=1.0),
            ph(5507, 4, "right"),
            ph(5516, 4, "left"),
            pano(5536, 12, "right"),
            ph(5524, 8, "forward", tr="crossfade", dt=0.5),
            journey(6, "RETOUR  –  FERRY"),
            ph(5549, 12, "right", tr="zoom", dt=0.4),
            ph("P1090225", 8, "forward", over=sun, tr="crossfade", dt=0.6),
            ph(5551, 8, "back", tr="crossfade", dt=0.7, over=glow),
            ph("P1090240", 4, "forward", tr="crossfade", dt=0.6),
            ph(5561, 14, "forward", tr="crossfade", dt=1.0, strength=0.6, over=end),
            P(Black((8, 10, 14)), 4, "crossfade", dt=1.5),
        ],
        end=4.0,
    )


def film():
    return [departure(), ridges(), mist(), south()]
