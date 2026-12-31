"""The popup_paper theme: the pop-up book. Its two-dimensional views and paper transitions; the 3D scenes are replaced by drawn frames."""

from atelier import project
import _assets

_assets.frame_sequence("visuals/demo_book", 70, seed=7, name="{:04d}.jpg", start=0)  # a scene rendered by Blender, numbered from 0000
_assets.image("visuals/herbarium.png", 1344, 756, 15)  # the page of rice paper
_assets.image("visuals/demo_round.png", 512, 512, 16)  # the round image blended in the middle of the kaleidoscope

from atelier.core.montage import P, Chapter
from atelier.themes.popup_paper import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    arrival = Print(N[1], (1.003, 1.05))
    shots = [
        P(Sequence("demo_book"), 4),
        P(Sequence("demo_book", arrival), 6, "crossfade", 0.6),
        P(arrival, 4),
        P(Print(N[2], z=(1.055, 1.003), d=(0.03, 0), place=("Chợ nổi", "le marché flottant, 17 mai"), corner="tl"), 4, "fold", 0.7),
        P(Print(N[4], c=(0.45, 0.5), place=("Đà Lạt", "la ville, 20 mai"), corner="br"), 4, "hole", 0.8),
        P(Herbarium([N[3]]), 4, "pull_tab", 0.8),
        P(Herbarium([N[8], N[3], N[5]], wave=0.012, direction=-1), 8, "crossfade", 0.6),
        P(Waving(N[6], 0.02, protect=[(0.4, 0.3, 0.2, 0.3)], place=("Biệt thự", "la maison folle"), corner="tr"), 4, "crossfade", 0.6),
        P(Kaleido(N[7], N[9], "V_demo_round"), 10, "crossfade", 0.6),
        P(Kaleido(N[9], N[10], smallest=0.5), 6),
    ]
    return [Chapter("popup_paper", "DEMO", 0, shots, end=1.0)]
