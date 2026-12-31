"""The lacquer_silk theme: silk, lacquer and lanterns. Its decor images (lacquer panel, sheet of motifs, bamboos) are drawn
stand-ins. The embroidered map, which needs the real coastline, has its own tour: tour_lacquer_silk_map."""

from atelier import project
import _assets

_assets.image("visuals/lacquer.png", 1344, 756, 11)  # the painting under the lacquer
_assets.sheet("visuals/motifs.png")  # nine motifs on white, three per row
_assets.stalks("visuals/bamboo.png", [0.080, 0.215, 0.363, 0.500, 0.643, 0.785, 0.93])  # the stalks lacquer_silk.STALKS points at
_assets.frame_sequence("visuals/demo_paddy", 70, seed=5)

from atelier.core.montage import P, Chapter
from atelier.themes.lacquer_silk import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
STEP = 0.5


def film():
    one = [
        P(Lacquer("lacquer", "Việt Nam", "tháng 5 · mai"), 8),
        *place("Sài Gòn", "Saigon · 10 mai", [P(View(N[0]), 4, "sanded", 0.7), P(View(N[1], pan=(0.3, 0.7)), 4)]),
        P(View(N[3], tilt=(0.62, 0.38), z=(1.02, 1.02)), 4, "blind", 0.7),
        P(BambooGrove(N[4]), 6, "bamboo", 0.7),
        P(KeoQuan(N[5:9], step=STEP, every=2, anchors={N[5]: (0.5, 0.5)}), 8, "nacre", 0.9),
    ]
    two = [
        P(Reflection(N[9]), 6),
        P(FoldingScreen([N[3], N[8], N[3]]), 6, "sew", 0.7),
        P(Silk([N[8], N[3]]), 6, "crossfade", 0.6),
        P(Silk([N[3], N[8], N[3]], duration=1.5, direction=-1), 4, "crossfade", 0.6),
        P(LacquerBox(N[4:8], step=STEP), 8, "crossfade", 0.6),
        P(Sequence("demo_paddy"), 4, "crossfade", 0.6),
        P(Sequence("demo_paddy", speed=0.5, start=10), 4, "crossfade", 0.6),
        P(End(N[10], crossfade=1.5), 4, "crossfade", 0.6),
        P(Black(), 1),
    ]
    return [Chapter("lacquer_silk", "DEMO", 0, one, end=0.5), Chapter("lacquer_silk 2", "DEMO", 0, two, end=1.0)]
