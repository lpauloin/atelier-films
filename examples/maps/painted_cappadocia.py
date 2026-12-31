"""The painting of the Cappadocia map: what is drawn on the paper, stage by stage (the places and the route are in painted_cappadocia.json).

A painted map is content, like a montage: this file belongs to one film. `painted_map.painter` loads it because the JSON
of the trip names it ("painting"); `paint(S, look)` then receives the look that shows the map — the `illuminated` theme —
and draws with its vocabulary: the paper, the pictograms (`maps/pictograms.py`), the lettering, the border, the varnish.
Positions are in map units (the height of the map is 1) multiplied by S, the height in pixels.
"""

import cv2
import numpy as np

from atelier.maps import painted_map


def paint(S, look):
    """Paint the map S pixels high with the vocabulary of the look: -> (background, complete map, stage number of each pixel)."""
    W, H = int(round(S * 16 / 9)), S
    ep = max(1.0, S * 0.0013)
    o = look.paper_stock(W, H, 11).copy()
    P = lambda n: (look.PLACES[n][0][0] * S, look.PLACES[n][0][1] * S)
    V = lambda n: (look.PLACES[n][1][0] * S, look.PLACES[n][1][1] * S)
    r = np.random.default_rng(3)
    for _ in range(170):
        x, y = r.uniform(0.04, 1.74) * S, r.uniform(0.06, 0.96) * S
        for k in (-1, 0, 1):
            look.stroke(o, [(x + k * S * 0.004, y), (x + k * S * 0.007, y - S * 0.008)], look.C("#b9b58a"), ep)
    for x, y, w, h, n, g in (
        (0.42, 0.36, 0.28, 0.11, 8, 1),
        (0.80, 0.95, 0.22, 0.07, 6, 2),
        (1.36, 0.93, 0.30, 0.08, 8, 3),
        (0.17, 0.29, 0.20, 0.09, 6, 4),
        (1.67, 0.76, 0.14, 0.07, 4, 5),
        (0.62, 0.22, 0.16, 0.07, 4, 6),
        (1.70, 0.33, 0.10, 0.06, 3, 8),
        (0.60, 0.52, 0.14, 0.07, 4, 9),
        (1.24, 0.86, 0.12, 0.06, 3, 14),
    ):
        look.massif(o, x * S, y * S, w * S, h * S, n, g, ep=ep)
    o = (o.astype(np.float32) * 0.50 + look.paper_stock(W, H, 11).astype(np.float32) * 0.50).astype(
        np.uint8
    )  # the background relief stays pale: the names come first
    look.river(
        o,
        [
            (0.60 * S, -0.02 * S),
            (0.72 * S, 0.05 * S),
            (0.88 * S, 0.085 * S),
            (1.03 * S, 0.06 * S),
            (1.18 * S, 0.075 * S),
            (1.36 * S, 0.055 * S),
            (1.56 * S, 0.09 * S),
            (1.80 * S, 0.04 * S),
        ],
        S * 0.022,
        ep=ep,
        g=1,
    )
    look.river(
        o,
        [
            (0.50 * S, 1.02 * S),
            (0.44 * S, 0.91 * S),
            (0.37 * S, 0.79 * S),
            (0.30 * S, 0.67 * S),
            (0.225 * S, 0.545 * S),
            (0.12 * S, 0.44 * S),
            (-0.02 * S, 0.40 * S),
        ],
        S * 0.011,
        ep=ep,
        g=2,
    )
    look.volcano(o, 0.125 * S, 0.955 * S, 0.25 * S, 0.185 * S, look.C("#a99aa8"), 1, ep)
    look.massif(o, 0.125 * S, 0.972 * S, 0.26 * S, 0.045 * S, 6, 12, [look.C("#b9ab9c"), look.C("#a8b08c"), look.C("#c9b69a")], ep)
    look.volcano(o, 1.655 * S, 0.585 * S, 0.21 * S, 0.175 * S, look.C("#9ea6b4"), 2, ep)
    look.massif(o, 1.655 * S, 0.60 * S, 0.22 * S, 0.04 * S, 5, 13, [look.C("#b4b0a8"), look.C("#a8b08c"), look.C("#c2b6a0")], ep)
    look.compass_rose(o, 1.65 * S, 0.895 * S, 0.045 * S, ep)
    o = look._tremble(o, S)
    look.pil_text(o, "K", 1.65 * S, 0.828 * S, 0.022 * S, "lum", look.INK)
    o = look.cartouche(o, int(0.07 * S), int(0.085 * S), int(0.56 * S), int(0.185 * S))
    look.pil_text(o, "KAPADOKYA", 0.315 * S, 0.137 * S, 0.050 * S, "lum", look.INK, "mm", 0.10)
    look._name(o, S, "Hasan Dağı", 0.021, look.INK, pos=(0.29, 0.925))
    look._name(o, S, "Erciyes Dağı", 0.019, look.INK, pos=(1.60, 0.650))
    look.pil_text(o, "Kızılırmak", 0.80 * S, 0.135 * S, 0.027 * S, "ital", look.C("#2f5d7a"), "mm", 0.04, halo=look.PAPER)
    b = int(S * 0.030)
    o[:b] = look.iznik_frieze(W, b, 0)
    o[H - b :] = look.iznik_frieze(W, b, 1)[::-1]
    o[:, :b] = cv2.rotate(look.iznik_frieze(H, b, 1), cv2.ROTATE_90_CLOCKWISE)
    o[:, W - b :] = cv2.rotate(look.iznik_frieze(H, b, 0), cv2.ROTATE_90_COUNTERCLOCKWISE)
    for yy, xx in ((0, 0), (0, W - b), (H - b, 0), (H - b, W - b)):
        o[yy : yy + b, xx : xx + b] = look.iznik_corner(b)
    cv2.rectangle(o, (b, b), (W - b - 1, H - b - 1), look.GOLD_DARK, max(2, int(S * 0.0028)))
    background = look.apply_varnish(o, 3, 0.6)
    RT = look.C("#a83a2a")
    st = painted_map.Stages(background.copy(), S, lambda *a: look.cell_noise(*a))  # lays each stage on the map and notes which pixels it painted
    E = [None]

    def start(k):
        E[0] = st.start()  # layer of the stage, on a key-color background
        look.route(E[0], [(P(p) if isinstance(p, str) else (p[0] * S, p[1] * S)) for p in look.JOURNEY[k - 1]], RT, S * 0.0036, S * 0.012)
        for p in look.JOURNEY[k - 1]:
            if isinstance(p, str):
                look.disc(E[0], *P(p), S * 0.0068, RT)
                look.disc(E[0], *P(p), S * 0.0030, look.ENAMEL)
        return E[0]

    def end(k, names):
        st.lay(k, E[0], lambda o: [look._name(o, S, n) for n in names])

    # 1: Güzelyurt, the Red Church, the crater lake
    c = start(1)
    x, y = V("Güzelyurt")
    for i, (dx, dy, s) in enumerate(((-0.075, -0.004, 0.028), (-0.040, -0.012, 0.034), (0.012, -0.006, 0.030), (-0.058, 0.008, 0.0))):
        if s:
            look.house(c, x + dx * S, y + dy * S, s * S, ep=ep)
    look.dome(c, x - 0.002 * S, y - 0.050 * S, 0.017 * S, ep=ep)
    look.minaret(c, x + 0.062 * S, y - 0.004 * S, 0.082 * S, ep)
    look.tree(c, x - 0.092 * S, y - 0.002 * S, 0.05 * S, "cypress", ep)
    x, y = V("Kızıl Kilise")
    look.red_church(c, x, y, 0.078 * S, ep)
    x, y = V("Nar Gölü")
    look.massif(c, x, y - 0.018 * S, 0.15 * S, 0.055 * S, 5, 21, [look.C("#d9c7a0"), look.C("#cdb596"), look.C("#b9ab9c")], ep)
    look.oval(c, x, y - 0.020 * S, 0.052 * S, 0.020 * S, look.C("#4fa6a8"))
    look.oval(c, x - 0.01 * S, y - 0.024 * S, 0.030 * S, 0.008 * S, look.C("#8fcfc9"))
    look.oval(c, x, y - 0.020 * S, 0.052 * S, 0.020 * S, look.SEPIA, ep=ep)
    look.hill(c, x - 0.045 * S, y + 0.006 * S, 0.05 * S, 0.028 * S, look.C("#d9c7a0"), 5, ep)
    look.hill(c, x + 0.040 * S, y + 0.008 * S, 0.06 * S, 0.030 * S, look.C("#cdb596"), 6, ep)
    end(1, ["Güzelyurt", "Kızıl Kilise", "Nar Gölü"])
    # 2: the Ihlara valley, Belisırma, Selime
    c = start(2)
    for fx, fy, g_ in ((0.335, 0.835, 1), (0.445, 0.705, 2), (0.395, 0.625, 4), (0.31, 0.56, 3)):
        look.hill(c, fx * S, fy * S, 0.055 * S, 0.045 * S, [look.C("#d9c7a0"), look.C("#d3a488"), look.C("#cdb596"), look.C("#bfa9bb")][g_ - 1], 40 + g_, ep)
    for i, (fx, fy) in enumerate(((0.345, 0.795), (0.405, 0.745), (0.265, 0.668), (0.345, 0.640), (0.275, 0.575), (0.19, 0.60))):
        look.tree(c, fx * S, fy * S, 0.040 * S, ("poplar", "rounded", "cypress")[i % 3], ep)
    xe, ye = V("Ihlara")
    a2 = 0.020 * S
    f = look.smoothed([(xe - a2 * 1.5, ye), (xe - a2 * 1.5, ye - a2 * 1.6), (xe, ye - a2 * 2.6), (xe + a2 * 1.5, ye - a2 * 1.6), (xe + a2 * 1.5, ye)], 6, False)
    look.poly(c, f, look.C("#e9dcc0"))
    look.stroke(c, f, look.SEPIA, ep, True)
    f = look.smoothed([(xe - a2 * 0.8, ye), (xe - a2 * 0.8, ye - a2 * 1.2), (xe, ye - a2 * 1.9), (xe + a2 * 0.8, ye - a2 * 1.2), (xe + a2 * 0.8, ye)], 6, False)
    look.poly(c, f, look.C("#b4674c"))
    look.disc(c, xe, ye - a2 * 1.15, a2 * 0.30, look.GOLD)
    look.stroke(c, [(xe, ye - a2 * 0.1), (xe, ye - a2 * 0.8)], look.GOLD, ep * 1.4)
    look.stroke(c, [(xe - a2 * 0.35, ye - a2 * 0.55), (xe + a2 * 0.35, ye - a2 * 0.55)], look.GOLD, ep * 1.4)
    x, y = V("Belisırma")
    look.house(c, x - 0.010 * S, y, 0.028 * S, ep=ep)
    look.house(c, x - 0.052 * S, y + 0.006 * S, 0.024 * S, ep=ep)
    x, y = V("Selime")
    for dx, dy, h in ((-0.045, -0.020, 0.070), (-0.010, -0.032, 0.095), (0.033, -0.022, 0.078), (-0.030, 0.004, 0.060), (0.015, 0.006, 0.066)):
        look.chimney(c, x + dx * S, y + dy * S, h * S, ep=ep)
    end(2, ["Ihlara", "Belisırma", "Selime"])
    # 3: Derinkuyu, the dovecotes of Çat, the shepherd
    c = start(3)
    x, y = V("Derinkuyu")
    look.underground_city(c, x, y, 0.085 * S, ep)
    x, y = V("Çat Vadisi")
    look.dovecote(c, x, y, 0.075 * S, ep)
    look.tree(c, x + 0.062 * S, y + 0.002 * S, 0.04 * S, "rounded", ep)
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.040, 0.014), (-0.036, 0.018))):
        look.sheep(c, (0.585 + dx) * S, (0.615 + dy) * S, 0.028 * S, ep)
    end(3, ["Derinkuyu", "Çat Vadisi"])
    # 4: Mustafapaşa, Ortahisar, the bivouac
    c = start(4)
    x, y = V("Mustafapaşa")
    for i, (dx, dy, s) in enumerate(((-0.065, -0.002, 0.032), (-0.025, -0.010, 0.040), (0.030, -0.002, 0.032))):
        look.house(c, x + dx * S, y + dy * S, s * S, [look.C("#ecdcb8"), look.C("#e6cfa0"), look.C("#ecdcb8")][i], ep)
    look.dome(c, x - 0.002 * S, y - 0.050 * S, 0.015 * S, ep=ep)
    look.minaret(c, x + 0.082 * S, y - 0.004 * S, 0.074 * S, ep)
    x, y = V("Ortahisar")
    look.castle_rock(c, x, y, 0.085 * S, 0.085 * S, 4, ep)
    x, y = V("Kamp")
    look.tent(c, x - 0.028 * S, y, 0.050 * S, ep)
    kk = look.kilim(int(0.050 * S), int(0.016 * S), 2)
    c[int(y - 0.012 * S) : int(y - 0.012 * S) + kk.shape[0], int(x + 0.004 * S) : int(x + 0.004 * S) + kk.shape[1]] = kk
    end(4, ["Mustafapaşa", "Ortahisar", "Kamp"])
    # 5: the hot-air balloons, Uçhisar, Love Valley, Rose Valley, Çavuşin
    c = start(5)
    x, y = V("Uçhisar")
    look.castle_rock(c, x, y, 0.090 * S, 0.095 * S, 7, ep)
    x, y = V("Aşk Vadisi")
    for dx, dy, h in (
        (-0.050, -0.022, 0.075),
        (-0.022, -0.030, 0.100),
        (0.010, -0.024, 0.082),
        (0.040, -0.018, 0.066),
        (-0.034, -0.004, 0.058),
        (0.022, -0.002, 0.060),
    ):
        look.chimney(c, x + dx * S, y + (dy + 0.006) * S, h * S, look.C("#efe6d2"), look.C("#b7a892"), ep, False)
    x, y = V("Güllüdere")
    look.massif(c, x, y, 0.15 * S, 0.075 * S, 9, 33, [look.C("#e3b3a6"), look.C("#d9a093"), look.C("#ecc9b8"), look.C("#cf8f84")], ep)
    x, y = V("Çavuşin")
    for dx, dy, h in ((-0.045, 0.0, 0.058), (-0.005, -0.008, 0.074)):
        look.chimney(c, x + dx * S, y + dy * S, h * S, ep=ep)
    look.house(c, x + 0.020 * S, y, 0.028 * S, ep=ep)
    for bx, by, br, c1, c2 in (
        (1.29, 0.44, 0.020, look.TOMATO, look.OCHRE),
        (0.915, 0.27, 0.020, look.COBALT, look.ENAMEL),
        (1.60, 0.355, 0.016, look.TURQ, look.OCHRE),
        (0.745, 0.245, 0.014, look.OCHRE, look.TOMATO),
    ):
        look.balloon(c, bx * S, by * S, br * S, c1, c2, ep)
    end(5, ["Uçhisar", "Aşk Vadisi", "Güllüdere", "Çavuşin"])
    # 6: the Sarıhan caravanserai, Avanos and its potters
    c = start(6)
    x, y = V("Sarıhan")
    look.caravanserai(c, x, y, 0.078 * S, ep)
    x, y = V("Avanos")
    for i, (dx, dy, s) in enumerate(((-0.070, 0.006, 0.028), (-0.034, 0.0, 0.032))):
        look.house(c, x + dx * S, y + dy * S, s * S, ep=ep)
    for i, (dx, s) in enumerate(((0.022, 0.040), (0.048, 0.030), (0.070, 0.036))):
        look.jar(c, x + dx * S, y + 0.004 * S, s * S, [look.C("#b8603f"), look.C("#c9794f"), look.C("#a8553a")][i], ep)
    end(6, ["Sarıhan", "Avanos"])
    return background, look.apply_varnish(st.o, 3, 0.6), st.stage
