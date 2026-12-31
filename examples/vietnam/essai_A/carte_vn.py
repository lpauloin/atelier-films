"""carte_vn.py: the stages of the trip for the embroidered map (coordinates from the BRIEF)."""
from atelier.themes.lacquer_silk import Carte
# motifs: 0 sampan, 1 moped, 2 lotus, 3 locomotive, 4 waterfall, 5 elephant, 6 pagoda, 7 turtle, 8 coffee; positions in 1280 x 720
E = [
    dict(vi="Hồ Chí Minh", court="Hồ Chí Minh", pos=(10.776, 106.700), loupe=True, deux=True, nom=(124, 38), noml=(-22, -24), motifs=[(1, 1035, 462, 104)]),
    dict(vi="Cái Bè", pos=(10.336, 106.033), loupe=True, noml=(60, -16)),
    dict(vi="Cái Răng", pos=(10.003, 105.745), loupe=True, noml=(-4, 36), motifs=[(0, 392, 534, 84)]),
    dict(vi="Cần Thơ", pos=(10.034, 105.787), loupe=True, noml=(80, 2)),
    dict(vi="Sa Đéc", pos=(10.292, 105.757), loupe=True, noml=(-30, -28), motifs=[(2, 262, 322, 70)]),
    dict(vi="Đam B’ri", pos=(11.640, 107.745), nom=(88, 28), motifs=[(4, 806, 250, 84)]),
    dict(vi="Đà Lạt", pos=(11.940, 108.440), nom=(76, 16), motifs=[(3, 1112, 330, 104)]),
    dict(vi="Hồ Lắk", pos=(12.410, 108.180), nom=(80, 6), motifs=[(5, 896, 214, 88)]),
    dict(vi="Buôn Ma Thuột", pos=(12.667, 108.038), nom=(-146, -14), motifs=[(8, 734, 158, 84)]),
    dict(vi="Côn Đảo", pos=(8.690, 106.605), nom=(84, 4), motifs=[(7, 1010, 566, 92)]),
]
TRAJET = [0, 1, 2, 3, 4, 0, 5, 6, 7, 8, 0, 9, 0]
SUD = Carte(E, TRAJET, vols={(8, 0), (0, 9), (9, 0)}, loupe=(10.36, 106.20, 218., 318, 432, 174),
    fleuves=[[(10.95, 105.08), (10.70, 105.12), (10.38, 105.44), (10.06, 105.80), (9.80, 106.05), (9.55, 106.30)], [(10.90, 105.18), (10.55, 105.45), (10.32, 105.78), (10.28, 106.02), (10.32, 106.36), (10.20, 106.75)]],
    relief=[([(12.9, 108.4), (12.4, 108.5), (12.0, 108.5), (11.6, 108.0)], .95, .42), ([(13.0, 107.8), (12.4, 107.4)], .55, .55)])
