"""The bright theme, second part: the views that need more than photos (panorama, faces, computed frames, video)."""

from atelier import project
import _assets

_assets.panorama("visuals/demo_pano.jpg")
_assets.frame_sequence("visuals/demo_seq", 70)
_assets.video("DEMO_0002", 0, 2)
_assets.faces("DEMO_0012", [(0.20, 0.42, 0.08, 0.12), (0.48, 0.38, 0.08, 0.12), (0.74, 0.44, 0.08, 0.12)])

from atelier.core.montage import P, Chapter
from atelier.themes.bright import *


def film():
    shots = [
        P(Pano("demo_pano.jpg", place="La crête"), 6),
        P(FollowSpot("DEMO_0012", said=["Les trois amis"]), 8, "crossfade", 0.6),
        P(FollowSpot("DEMO_0012", excluded=(1,), place="Sans celui du milieu", top=True), 6, "luma", 0.6),
        P(Sequence("demo_seq", place="La scène"), 4, "flash", 0.4),
        P(Film("DEMO_0002", 0, 2, said=["Un extrait", "sur deux lignes"]), 4, "crossfade", 0.6),
        P(Pano("demo_pano.jpg", x=(1.0, 0.3)), 4, "iris", 0.6),
    ]
    return [Chapter("tropique 2", "DEMO", 0, shots, end=1.0)]
