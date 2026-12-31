"""pages_4k.py [--images i,j] [names]: pages of the book at 3840 x 2160 in visuels/<name>_4k; resumes where the render stopped. Photo textures doubled in size for sharpness."""
import sys; sys.path[:0] = ["../atelier", "../atelier/styles", "."]
from atelier import project
from atelier.themes import popup_paper as V
_t = V.tex_tirage; V.tex_tirage = lambda v, L=3840: _t(v, 3840 if L == 3840 else 2560)
import scenes
a = sys.argv[1:]; im = [int(x) for x in a[a.index("--images") + 1].split(",")] if "--images" in a else None
SPP = int(a[a.index("--spp") + 1]) if "--spp" in a else 32
noms = [x for x in a if x in scenes.ORDRE] or scenes.ORDRE; o = scenes.preparer(noms)
V.rendre({n + "_4k": o[n] for n in noms}, [n + "_4k" for n in noms], 3840, 2160, SPP, im, tranche=20)
