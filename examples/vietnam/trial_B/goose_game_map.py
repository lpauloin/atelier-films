"""goose_game_map.py: the data of the game of the goose (stages of the trip, real coordinates) and the painting of the board. python goose_game_map.py -> work/painted_poster/board_*.png"""

import cv2, numpy as np
from atelier import project
from atelier.themes import painted_poster as b

HCM = (10.776, 106.700)
STAGES = [
    ("HCM", HCM, []),
    ("Cái Bè", (10.336, 106.033), [(10.46, 106.60), (10.20, 106.36)]),
    ("Cái Răng", (10.003, 105.745), [(10.10, 106.02)]),
    ("Cần Thơ", (10.034, 105.55), [(9.90, 105.62)]),
    ("Sa Đéc", (10.292, 105.757), [(10.20, 105.54)]),
    ("HCM", HCM, [(10.58, 105.80), (10.80, 106.20)]),
    ("Đam B'ri", (11.640, 107.745), [(10.92, 107.16), (11.40, 107.28)]),
    ("Đà Lạt", (11.940, 108.440), [(11.50, 108.15)]),
    ("Hồ Lắk", (12.410, 108.180), [(12.24, 108.52)]),
    ("Buôn Ma Thuột", (12.667, 108.038), [(12.52, 107.98)]),
    ("HCM", HCM, [(12.62, 107.45), (12.10, 106.95), (11.40, 106.62)]),
    ("Côn Đảo", (8.690, 106.605), [(10.35, 107.18), (9.55, 107.42), (8.90, 107.10)]),
    ("HCM", HCM, [(8.95, 106.12), (9.55, 106.42), (10.20, 106.86)]),
]


def cascade(z, x, y, r):
    for i, dx in enumerate((-26, -9, 8, 25)):
        cv2.line(z, (x + dx, y - 34), (x + dx + 3, y + 30), (214, 196, 150) if i % 2 else (250, 246, 236), 15, cv2.LINE_AA)
    cv2.line(z, (x - 46, y - 38), (x + 46, y - 38), b.GREEN, 16, cv2.LINE_AA)
    cv2.ellipse(z, (x, y + 36), (46, 13), 0, 0, 360, b.TURQ, -1, cv2.LINE_AA)


def coffee(z, x, y, r):
    cv2.ellipse(z, (x, y + 38), (48, 12), 0, 0, 360, b.RED, -1, cv2.LINE_AA)
    cv2.ellipse(z, (x + 34, y + 4), (17, 15), 0, 0, 360, b.RED, 8, cv2.LINE_AA)
    cv2.fillPoly(z, [np.int32([[x - 34, y - 16], [x + 34, y - 16], [x + 24, y + 34], [x - 24, y + 34]])], b.RED, cv2.LINE_AA)
    cv2.ellipse(z, (x, y - 16), (34, 10), 0, 0, 360, b.NIGHT, -1, cv2.LINE_AA)
    for d in (-12, 10):
        cv2.polylines(z, [np.int32([[x + d + 5 * np.sin(k / 2.2), y - 26 - k * 3] for k in range(10)])], False, b.BROWN, 5, cv2.LINE_AA)


STATIONS = {
    0: ("TP. Hồ Chí Minh", "", 0, (-330, -156), 84),
    1: ("Cái Bè", "", 1, (62, 160), 58),
    2: ("Cái Răng", "", None, (-170, 132), 44),
    3: ("Cần Thơ", "", 7, (-250, 30), 62),
    4: ("Sa Đéc", "", 6, (-210, -34), 54),
    6: ("Đam B'ri", "", cascade, (-40, -112), 62),
    7: ("Đà Lạt", "", 5, (225, 20), 66),
    8: ("Hồ Lắk", "", 4, (215, 0), 62),
    9: ("Buôn Ma Thuột", "", coffee, (170, -104), 60),
    11: ("Côn Đảo", "", 8, (310, 40), 66),
}
# the five games: name -> (music, duration in beats, starting square, moves [(beat, square, squares per hop, beats per hop)], die (beat, value, (x, y) on the board), celebration)
GAMES = {
    "p1": ("VN5a", 15, 0, [(4.5, 10, 1, 0.75)], (0, 5, (2480, 1080)), 13.2),
    "p2": ("VN3a", 15, 10, [(4, 25, 1, 0.5)], (0, 6, (2480, 1080)), 13),
    "p3": ("VN6b", 11, 25, [(4, 30, 1, 0.75)], (0, 5, (2480, 1080)), 9),
    "p4": ("VN2b", 13, 30, [(4, 52, 3, 0.75)], (0, 4, (2480, 1080)), 11.2),
    "p5": ("VN2b", 10, 52, [(2, 62, 2, 1)], (-1.6, 2, (2480, 1080)), 8.2),
}


def games():
    import json

    R = json.load(open("work/rhythm.json"))
    for k, (m, d, start, moves, die, j) in GAMES.items():
        print(k, b.game(b.CACHE + "/" + k, b.CACHE + "/board", moves, d, 60 / R[m]["bpm"], die, start, joy=j), "frames")


if __name__ == "__main__":
    T = b.paint_board(
        b.CACHE + "/board",
        STAGES,
        STATIONS,
        (10.72, 107.1),
        376,
        names=[("VIỆT NAM", (12.75, 105.2), 110, b.BROWN, 0)],
        decor=[(2, (11.72, 106.15), 150, 0), (1, (9.4, 109.3), 190, 0), (2, (9.75, 107.95), 170, 0)],
        border="poster",
    )
    print(T["stations"], [round(x) for x in T["lengths"]])
    games()
