"""The carved_stone theme: everything is carved, engraved and lit in the rock.

carved_stone, rock_windows and illuminated keep their enhanced photos in the same folder (work/improve), and the tours run side by side: each
tour enhances its own photos only (here 1, 2 and 3), so that none reads what another one wrote. Its other photos
are declared RAW (the gentle grading only, nothing kept on disk).
"""

from atelier import project
import _assets

_assets.frame_sequence("visuals/demo_gallery", 70, seed=2)
_assets.panorama("visuals/demo_wide.png", seed=4)

from atelier.core.montage import P, Chapter
from atelier.themes.carved_stone import *

N = [f"DEMO_{i:04d}" for i in range(1, 7)]
RAW.update(N[3:])


def film():
    one = [
        P(Engraved("KAYA", N[1], fr="la roche"), 8),
        P(View(N[0], tr="Göreme", fr="le village"), 4, "millstone", 1.0),
        P(Crossing(N[2], N[4], tr="Mağara", fr="la grotte"), 6, "crossfade", 0.6),
        P(View(N[4], fr="de l'autre côté", z=(1.0, 1.05)), 4),
        P(Lamp(N[5], path=((0.2, 0.6), (0.5, 0.4), (0.8, 0.6)), tr="Yeraltı", fr="sous terre"), 6, "crossfade", 0.6),
        P(Mullions([N[0], N[1]], tr="Pencere", fr="les fenêtres"), 6, "millstone", 1.0),
        P(Mullions([N[3], N[2], N[5]], grid="3l", zooms={N[2]: 1.2}, anchors={N[5]: (0.5, 0.5)}), 6, "crossfade", 0.6),
    ]
    two = [
        P(Shadows(N[2], rock_wall=N[4], step=0.5, tr="Gölge", fr="les ombres"), 8),
        P(Shadows(N[0], rock_wall=N[4], shadow=0, turn=3.0, side=-1), 4, "crossfade", 0.6),
        P(CarvedMap(), 8, "millstone", 1.0),
        P(CarvedMap(stages=(3, 6), views=((0, 38.5, 34.8, 1.5), (1, 38.62, 34.86, 3.0))), 6, "crossfade", 0.6),
        P(Gallery("demo_gallery", tr="Güvercinlik", fr="le pigeonnier"), 4, "flash", 0.4),
        P(Pano("V_demo_wide", fr="la vallée"), 6, "crossfade", 0.6),
    ]
    return [Chapter("carved_stone", "DEMO", 0, one, end=0.5), Chapter("carved_stone 2", "DEMO", 0, two, end=1.0)]
