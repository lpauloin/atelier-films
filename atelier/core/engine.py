"""The engine: every frame of the film is a pure function of time.

A view is an object that has `image(t, d, W, H, dessous=None)`: `t` seconds after it enters, for a shot that lasts
`d` seconds, it returns a BGR frame of `W` x `H`. Nothing is kept from one frame to the next: any instant can be
computed on its own, hence in parallel, small for the preview as well as in 4K.

This module is the front door: montages and themes import everything from here (`from atelier.core.engine import *`,
`engine.Photo`, or the French `import moteur`). The code itself is sorted by what it does:

    photo_views    Photo (in layers: the cut-out subject stands out from the background), Slide, Dolly, Pano
    screen_views   Black, Split (split screen), Burst
    video_views    Video, Clip
    depth_views    Visual, Diorama
    relief_view    ReliefMap
    typeset        font, glyph, write_text (letter by letter), text_width, label, pin
    lighting       glow, dust, find_sun, bloom, rays
    finishing      finish (the finish of every frame)
    blends         overlay; transition(A, B, e, genre) with "fondu" (dissolve), "glisse" (whip pan sideways), "monte"
                   (whip pan upwards), "zoom", "soleil" (sun flare); any other name, "coupe" included, is a cut
    tweens         smooth, ease_out
    view_keys      class_key
    settings       what a theme plugs in, below

What a theme can plug in, for the whole process:
    POLICES["name"] = (file, index in the file, weight or None)    one more font
    EXTRA["genre"] = function(A, B, e) -> frame                    one more transition
    BANDES = 2.35                                                  wide format, black bars
    FINIR = function(frame, t) -> frame                            a finish of its own
    CINE = True, RATIO = 2.39                                      the cinema finish and its ratio
These hooks, with FPS and D (the folder of the film), live in `settings`, where the code that draws reads them.
`engine.BANDES = 2.35` assigns `settings.BANDES`, and `engine.BANDES` reads it: this module forwards the eight
names of `settings.HOOKS`, so a theme keeps writing to the engine. `from engine import BANDES` copies the value
of that moment, as it always did.

Names kept from the French original, because hundreds of montages and every theme rely on them:
- the methods of a view: `image` (its frame at time t), `base` (prepare its files, called before rendering), `prep`
  and `dossier` (a video: extract its frames; the folder they go to), `lier` (be told the neighboring shots),
  `fenetres` (Slide: its first and last windows);
- parameters and attributes: `n` (name of the photo), `cadre` (crop), `sens` (direction: "avant" forward, "arriere"
  backward, "gauche" left, "droite" right, "haut" up, "bas" down), `force` (strength), `prof` (depth), `ancre`
  (anchor), `dessous` (a callback that draws under the subject), `texte` (text), `taille` (size), `nom` (font name),
  `coul` (color, BGR), `sortie` and `reste` (time left), `inter` (letter spacing), `pas` (step), `ombre` (shadow),
  `cote` (side: "g" left, "d" right), `seuil` (threshold), `rayon` (radius), `debut`, `duree`, `vitesse` (start,
  duration, speed), `fond` (background), `cases` (panels), `vues` (views), `temps` (times), `sous` (subtitle);
- the hooks POLICES (fonts), EXTRA, BANDES (bars), FINIR (finish), and CINE, RATIO, FPS, D (the folder of the film);
- the names of the transitions, which are data written in the montages.
The former French names of classes and functions still work (Glisse is Slide, ecrire is write_text...): each alias is
written right below its definition. `nom_cle` on a renamed class is its former name: see `class_key`.

Guide: docs/montage.md.
"""

# Everything imported here is handed on to the montages and themes that do `from moteur import *`: the standard
# modules (cv2, np, math, os...) as much as the views. Only the names starting with an underscore are not.
from atelier import project  # noqa: F401  (imported first: it sets the film of this process)
import cv2, numpy as np, functools, math, subprocess, os  # noqa: F401
import sys as _sys
import types as _types
from PIL import Image, ImageDraw, ImageFont  # noqa: F401
from atelier.core import layers
from atelier.core import settings as _settings
from atelier.core.tweens import smooth, lisse, ease_out, sort, _ease_in_out, _va  # noqa: F401
from atelier.core.view_keys import class_key  # noqa: F401
from atelier.core.typeset import font, police, glyph, lettre, write_text, ecrire, text_width, largeur, label, etiquette, pin, pastille, _pin_art  # noqa: F401
from atelier.core.lighting import dust, poussiere, glow, lumiere, find_sun, soleil_de, bloom, eclat, rays, rayons, _dust_seeds  # noqa: F401
from atelier.core.finishing import finish, finir, _vignette, _grain_frames  # noqa: F401
from atelier.core.blends import overlay, fondre, motion_blur, flou_dir, zoomed, zoomer, transition  # noqa: F401
from atelier.core.photo_views import Photo, Slide, Glisse, Dolly, Travelling, Pano, _layers, _couches, _subject_box, _photo_size, _pano  # noqa: F401
from atelier.core.screen_views import Black, Noir, Split, Ecran, Burst, Rafale  # noqa: F401
from atelier.core.video_views import Video, Clip, _video_lut  # noqa: F401
from atelier.core.depth_views import Visual, Visuel, Diorama, _visual, _diorama, _track_frame, _track_meta  # noqa: F401
from atelier.core.relief_view import ReliefMap, CarteRelief, _map_frame, _map_meta  # noqa: F401

couches = layers  # French name: montages and styles that do `from moteur import *` use it

cv2.setNumThreads(2)


class _Engine(_types.ModuleType):
    """This module, with the hooks forwarded to `settings`: `engine.BANDES` reads and assigns `settings.BANDES`."""

    def __dir__(self):
        return sorted({*super().__dir__(), *_settings.HOOKS})


def _forwarded(name):
    """A module attribute that is the variable `name` of `settings`, for reading as for assigning."""

    def read(module):
        return getattr(_settings, name)

    def assign(module, value):
        setattr(_settings, name, value)

    return property(read, assign, doc=f"`settings.{name}`, read and assigned through the engine")


for _name in _settings.HOOKS:
    setattr(_Engine, _name, _forwarded(_name))
_sys.modules[__name__].__class__ = _Engine

# `from engine import *` hands on every public name, the hooks included (with their value of that moment)
__all__ = sorted({name for name in globals() if not name.startswith("_")} | set(_settings.HOOKS))
