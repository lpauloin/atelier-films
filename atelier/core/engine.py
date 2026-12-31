"""The engine: every frame of the film is a pure function of time.

A view is an object that has `image(t, d, W, H, under=None)`: `t` seconds after it enters, for a shot that lasts
`d` seconds, it returns a BGR frame of `W` x `H`. Nothing is kept from one frame to the next: any instant can be
computed on its own, hence in parallel, small for the preview as well as in 4K.

This module is the front door: montages and themes import everything from here (`from atelier.core.engine import *`,
`engine.Photo`). The code itself is sorted by what it does:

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
    FONTS["name"] = (file, index in the file, weight or None)      one more font
    EXTRA["kind"] = function(A, B, e) -> frame                     one more transition
    BANDS = 2.35                                                   wide format, black bars
    FINISH = function(frame, t) -> frame                           a finish of its own
    CINE = True, RATIO = 2.39                                      the cinema finish and its ratio
These hooks, with FPS and D (the folder of the film), live in `settings`, where the code that draws reads them.
`engine.BANDS = 2.35` assigns `settings.BANDS`, and `engine.BANDS` reads it: this module forwards the eight
names of `settings.HOOKS`, so a theme keeps writing to the engine. `from engine import BANDS` copies the value
of that moment, as it always did.

Names hundreds of montages and every theme rely on:
- the methods of a view: `image` (its frame at time t), `base` (prepare its files, called before rendering), `prep`
  and `folder` (a video: extract its frames; the folder they go to), `link_shots` (be told the neighboring shots),
  `windows` (Slide: its first and last windows);
- parameters and attributes: `n` (name of the photo), `frame` (crop), `direction` ("forward", "backward",
  "left", "right", "up", "down"), `strength` (strength), `depth` (depth), `anchor`
  (anchor), `under` (a callback that draws under the subject), `text` (text), `size` (size), `name` (font name),
  `colour` (color, BGR), `out` and `remaining` (time left), `spacing` (letter spacing), `step` (step), `shadow` (shadow),
  `side` (side: "g" left, "d" right), `threshold` (threshold), `radius` (radius), `start`, `duration`, `speed` (start,
  duration, speed), `background` (background), `panels` (panels), `views` (views), `beats` (times), `subtitle` (subtitle);
- the hooks FONTS (fonts), EXTRA, BANDS (bars), FINISH (finish), and CINE, RATIO, FPS, D (the folder of the film);
- the names of the transitions, which are data written in the montages.

Guide: docs/montage.md.
"""

# Everything imported here is handed on to the montages and themes that do `from engine import *`: the standard
# modules (cv2, np, math, os...) as much as the views. Only the names starting with an underscore are not.
from atelier import project  # noqa: F401  (imported first: it sets the film of this process)
import cv2, numpy as np, functools, math, subprocess, os  # noqa: F401
import sys as _sys
import types as _types
from PIL import Image, ImageDraw, ImageFont  # noqa: F401
from atelier.core import layers  # noqa: F401  (handed on to the themes that star-import the engine)
from atelier.core import settings as _settings
from atelier.core.tweens import smooth, ease_out, _ease_in_out  # noqa: F401
from atelier.core.view_keys import class_key  # noqa: F401
from atelier.core.typeset import font, glyph, write_text, text_width, label, pin, _pin_art  # noqa: F401
from atelier.core.lighting import dust, glow, find_sun, bloom, rays, _dust_seeds  # noqa: F401
from atelier.core.finishing import finish, _vignette, _grain_frames  # noqa: F401
from atelier.core.blends import overlay, motion_blur, zoomed, transition  # noqa: F401
from atelier.core.photo_views import Photo, Slide, Dolly, Pano, _layers, _subject_box, _photo_size, _pano  # noqa: F401
from atelier.core.screen_views import Black, Split, Burst  # noqa: F401
from atelier.core.video_views import Video, Clip, _video_lut  # noqa: F401
from atelier.core.depth_views import Visual, Diorama, _visual, _diorama, _track_frame, _track_meta  # noqa: F401
from atelier.core.relief_view import ReliefMap, _map_frame, _map_meta  # noqa: F401


cv2.setNumThreads(2)


class _Engine(_types.ModuleType):
    """This module, with the hooks forwarded to `settings`: `engine.BANDS` reads and assigns `settings.BANDS`."""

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
