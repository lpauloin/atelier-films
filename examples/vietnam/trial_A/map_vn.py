"""map_vn.py: the stages of the trip for the embroidered map (coordinates from the BRIEF)."""

from atelier.themes.lacquer_silk import Map

# motifs: 0 sampan, 1 moped, 2 lotus, 3 locomotive, 4 waterfall, 5 elephant, 6 pagoda, 7 turtle, 8 coffee; positions in 1280 x 720
STAGES = [
    dict(
        vi="Hồ Chí Minh",
        short="Hồ Chí Minh",
        pos=(10.776, 106.700),
        magnifier=True,
        both=True,
        name=(124, 38),
        name_inset=(-22, -24),
        motifs=[(1, 1035, 462, 104)],
    ),
    dict(vi="Cái Bè", pos=(10.336, 106.033), magnifier=True, name_inset=(60, -16)),
    dict(vi="Cái Răng", pos=(10.003, 105.745), magnifier=True, name_inset=(-4, 36), motifs=[(0, 392, 534, 84)]),
    dict(vi="Cần Thơ", pos=(10.034, 105.787), magnifier=True, name_inset=(80, 2)),
    dict(vi="Sa Đéc", pos=(10.292, 105.757), magnifier=True, name_inset=(-30, -28), motifs=[(2, 262, 322, 70)]),
    dict(vi="Đam B’ri", pos=(11.640, 107.745), name=(88, 28), motifs=[(4, 806, 250, 84)]),
    dict(vi="Đà Lạt", pos=(11.940, 108.440), name=(76, 16), motifs=[(3, 1112, 330, 104)]),
    dict(vi="Hồ Lắk", pos=(12.410, 108.180), name=(80, 6), motifs=[(5, 896, 214, 88)]),
    dict(vi="Buôn Ma Thuột", pos=(12.667, 108.038), name=(-146, -14), motifs=[(8, 734, 158, 84)]),
    dict(vi="Côn Đảo", pos=(8.690, 106.605), name=(84, 4), motifs=[(7, 1010, 566, 92)]),
]
JOURNEY = [0, 1, 2, 3, 4, 0, 5, 6, 7, 8, 0, 9, 0]
SOUTH = Map(
    STAGES,
    JOURNEY,
    flights={(8, 0), (0, 9), (9, 0)},
    magnifier=(10.36, 106.20, 218.0, 318, 432, 174),
    rivers=[
        [(10.95, 105.08), (10.70, 105.12), (10.38, 105.44), (10.06, 105.80), (9.80, 106.05), (9.55, 106.30)],
        [(10.90, 105.18), (10.55, 105.45), (10.32, 105.78), (10.28, 106.02), (10.32, 106.36), (10.20, 106.75)],
    ],
    relief=[([(12.9, 108.4), (12.4, 108.5), (12.0, 108.5), (11.6, 108.0)], 0.95, 0.42), ([(13.0, 107.8), (12.4, 107.4)], 0.55, 0.55)],
)
