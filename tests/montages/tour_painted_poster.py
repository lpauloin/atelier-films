"""The painted_poster theme: painted poster, cinema hall, living photos and gags. The poster, the night street, the poses of
one scene and the frames of the board game are drawn stand-ins."""

from atelier import project
import _assets

_assets.image("visuals/poster.png", 1344, 756, 13)  # the painted poster
_assets.image("visuals/neons.png", 1344, 756, 14)  # the night street of the open-air cinema
POSES = _assets.poses("visuals/demo_pose{}.png", 3)[:2]  # two registered poses of one scene, as visuals: V_demo_pose1, V_demo_pose2
_assets.frame_sequence("work/painted_poster/demo_goose_img", 70, seed=6, name="{:04d}.jpg", start=0)  # frames of the game of the goose
# three friends on one photo: the keys of the piano and the framings look for faces
_assets.faces("DEMO_0012", [(0.22, 0.42, 0.07, 0.11), (0.47, 0.40, 0.07, 0.11), (0.72, 0.43, 0.07, 0.11)])

from atelier.core.montage import P, Chapter
from atelier.themes.painted_poster import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
STEP = 0.5
G = "DEMO_0012"
SKYLINE = [(0, 0.80), (0.2, 0.84), (0.21, 0.76), (0.3, 0.77), (0.4, 0.83), (0.6, 0.86), (0.8, 0.80), (1, 0.84)]
HALL = dict(screen=(0.39, 0.28, 0.65, 0.48), curtain=(0.37, 0.29, 0.67, 0.475))
CARDBOARD = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
HOLE = [(0.35, 0.3), (0.65, 0.3), (0.65, 0.7), (0.35, 0.7)]


def _intermission(o, k):
    return signboard(o, "Giờ nghỉ", "Entracte", (k - 3) * STEP, y=0.40, T=0.19, french_colour=CREAM) if k > 3 else o


def film():
    poster = Poster("poster", STEP, "Việt Nam", "mai 2024", SKYLINE, (N[0], (0.12, 0.22, 0.90, 0.90)), title=3, pops_up=6, painted=2, shift=4)
    one = [
        P(Hall(N[1], poster, STEP, black=(0, 2), opens=(2, 5), advance=(3, 8), **HALL), 16),
        P(Credits(POSES, [(0.3, 0.45, 0.3), (0.5, 0.42, 0.3), (0.7, 0.45, 0.3)], STEP, L=1200), 6, "jump", 0.5),
        *held_ticket([P(FullFrame(N[2]), 4, "brush", 0.7), P(FullFrame(N[4], z=(1.05, 1.0), pan=((0.3, 0.5), (0.7, 0.5))), 4)], "Sài Gòn", "Saigon", "10–15"),
        P(Living(POSES, STEP), 6, "clap", 0.6),
        P(Living(POSES, STEP, pattern=[0, 1, 1, 0], per=2, whole=True), 4, "crossfade", 0.5),
        P(Board(f"{CACHE}/demo_goose_img"), 4, "clap", 0.6),
        P(Standing([N[3], N[8]], STEP, 1), 6),
        P(Duel(G, STEP, (0, 0.46, 0.45), (0.45, 1.0, 0.45), end=5), 8),
    ]
    two = [
        P(Seesaw([N[5], N[6], N[7]], STEP, fall=6.5), 8),
        P(
            Piano([[N[0], N[1]], [N[2], G], [N[4], N[5]], [N[6], N[7]], [N[9], N[10]], [N[11], N[0]]], STEP, [(0, 0), (1, 2), (2, 4), (3, 1), (4, 3), (5, 5)]),
            8,
        ),
        P(Hall(N[1], FullFrame(N[9]), STEP, black=(3, 6), opens=(2, 5), advance=(0, 4), direction=-1, on_top=_intermission, **HALL), 8),
        *held_ticket([P(Scope(N[10], STEP, (0.5, 0.5)), 6, "clap", 0.6)], "Thác", "la cascade", "20", corner="tl"),
        P(Convoy([N[5], N[6], N[7], N[9]], STEP, trials=2, every=1), 8),
        P(Shaking(FullFrame(N[11]), STEP, (1, 3)), 4),
        P(PointLock(POSES, [((0.3, 0.4), (0.3, 0.7)), ((0.5, 0.45), (0.5, 0.75))], STEP, per=2, strokes=True), 6),
        P(FixedFrame(POSES, STEP, [[(CARDBOARD, 255)]] * 2, CARDBOARD, HOLE, per=2), 6),
        P(CinemaWall(Living(POSES, STEP), STEP, advance=(2, 5)), 8),
    ]
    return [Chapter("painted_poster", "DEMO", 0, one, end=0.5), Chapter("painted_poster 2", "DEMO", 0, two, end=1.0)]
