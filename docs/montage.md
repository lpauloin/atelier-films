# Writing a montage

The montage of a film is a Python module in its folder, `story.py` by default. It defines a `film()` function
that returns the list of chapters. The whole film is there: the order of the shots, their length, their
transitions, the text. Proofread it with `atelier sheet` (one frame per shot) and `atelier preview`.

A folder may hold several montages (`trial_a.py`, `journey.py`…): `atelier --montage journey preview`.

## Shots and chapters

```python
from atelier.core.montage import P, Chapter

P(view, beats, tr="cut", dt=0.42, name=None, side="l", text=None, over=None, halo=None, specks=0.0, sound=None)
Chapter(name, music, m0, shots, end=1.2, entry=0.05, gain=0.0, crossfade=0.0)
```

| Argument | Meaning |
|---|---|
| `view` | the view: what is on screen, an object with `image(t, d, W, H, under)` |
| `beats` | length of the shot in **beats of the music**. At 120 beats per minute, 8 beats = 4 seconds |
| `tr`, `dt` | transition into the shot, and its length in seconds |
| `name`, `side` | a discreet label at the bottom, left (`"l"`) or right (`"r"`) |
| `text(o, t, remaining)` | drawing slipped *behind* the cut-out subject (a title behind an animal) |
| `over(o, t, remaining)` | drawing laid over everything (a place name); `o` is the frame, `t` the seconds since the shot began |
| `halo`, `specks` | light added to the shot (the arguments of `engine.glow`) and dust in the air (its strength) |
| `sound` | `(sound file, start in s, gain in dB)` played under the shot |
| `music` | name of a file in `music/`, without `.wav` |
| `m0` | bar of the track where the chapter starts (0 = the beginning) |
| `end`, `entry` | sound fade-out and fade-in, in seconds; `gain` in dB |
| `crossfade` | seconds of true crossfade with the track of the previous chapter |

To set a shot length in seconds rather than beats: `beats = round(seconds / beat)` where
`beat = 60 / R[track]["bpm"]` (`from atelier.core.montage import R`).

Rules of thumb from the films made: a photo is looked at for 3 to 3.5 seconds, 4 at most for a group; below
2 seconds the film gets nervous, above 5 it falls asleep.

## Naming a photo

A photo of `originals/` is named by its file, with or without extension: `"IMG_0420"` or `"IMG_0420.jpg"`.
A visual you made, `visuals/x.png`, is named `"V_x"`: it is not colour graded.

## Engine views (`atelier.core.engine`)

| View | What you see |
|---|---|
| `Photo(n, frame, direction, strength)` | layered photo: if a mask exists (`work/masks/n.png`), the subject comes off the background. `direction`: `"forward"`, `"back"`, `"left"`, `"right"`, `"up"`, `"down"` |
| `Slide(n, direction, strength, cy, cx)` | the 16:9 window travels over the whole photo, or pushes in and pulls out |
| `Dolly(n, frame, direction, strength, horizon)` | camera on a rail: the distance almost still, the ground sliding in perspective |
| `Pano(n, direction, x0, x1)` | a real panorama travelled across its width |
| `Split(panels)` | split screen; `panels = [(view, x, y, w, h, entry in s, side it comes from)]`, as fractions of the screen; side: `"l"` left, `"r"` right, `"t"` top, `"b"` bottom, `""` none |
| `Burst(views, beats)` | a series of images cut on the beats; `beats` = the instant of each change, in seconds |
| `Video(n, start, duration, speed)` | a video excerpt |
| `Clip(p)` | a video passage prepared (stabilized, cut out) by `atelier.video.clips` |
| `Visual(n, horizon, direction, strength)` | an illustration with depth (`visuals/<n>_4k.jpg`): the foreground moves faster than the horizon |
| `Diorama(h, decor)` | a photo in true layers: a scale model in front, a painted backdrop behind it |
| `Black(c)` | a plain screen |
| `ReliefMap(folder, i0, i1, names)` | a relief map computed in Blender, with a crisp overlay of names |

Each theme adds its own: see [themes.md](themes.md).

## Transitions

In the engine: `"cut"`, `"crossfade"`, `"slide"`, `"slide-"` (whip pan one way or the other), `"rise"`, `"rise-"`
(whip tilt), `"zoom"`, `"sun"` (sun flare). A theme adds more with `engine.EXTRA["name"] = function(A, B, e)`:
`luma`, `shattering`, `wing`, `black` (`dark_epic`), `iris`, `bands`, `shutters`, `laid_print`, `flash`, `leaves`
(`bright`), `cloud`, `prayer_wheel` (`bare`)…

A transition can also be a callable object that uses the content of both photos (`atelier.core.transitions`):

```python
from atelier.core.transitions import Through, Neighbor

P(FullFrame("IMG_2"), 7, Through(), 1.8)  # fly through the photo we leave, along its depth
P(FullFrame("IMG_3"), 7, Neighbor("right", "valley"), 1.8)  # pull back: the next photo stands beside it
```

`Through` needs a depth map of the photo it leaves, computed once by `atelier tool transitions NAME…`;
`Neighbor` stands the two photos in the landscape `visuals/backdrops/valley.jpg`.

A transition can also be aimed at a point of the two photos, for one cut: the camera rushes to a face and comes out on
the next one, the next photo opens from the sun of this one, the water rises. `wipes.bind` makes it from any function
of `atelier.wipes` and the settings of that cut (the `ember` theme names the common ones `push`, `whip`, `light`…):

```python
from atelier import wipes
from atelier.wipes import camera_moves, openings, water

P(View("IMG_4"), 6, wipes.bind(camera_moves.push_in, 0.27, 0.56, 0.5, 0.45), 0.7)  # from (0.27, 0.56) of IMG_3 to (0.5, 0.45) of IMG_4
P(View("IMG_5"), 6, wipes.bind(camera_moves.whip_along, 180.0), 0.5)               # whip pan to the left
P(View("IMG_6"), 6, wipes.bind(openings.from_light, 0.36, 0.4), 0.9)               # opens from the sun of IMG_5
P(View("IMG_7"), 6, wipes.bind(water.waterline, timed=True), 1.5)                  # the water rises and withdraws
P(View("IMG_7", "back"), 6, camera_moves.reframe, 1.0)                             # the same photo, framed differently: a glide
```

Points are fractions of the frame, as the shots show them at the cut: read them on `atelier sheet`.

Three or four different transitions are enough for a film; beyond that it "jumps all over the place".

## Text

```python
from atelier.core.engine import Photo, write_text


def place(name):
    def over(o, t, remaining):
        write_text(o, name, 0.06, 0.90, 0.05, "big", t=t, out=remaining, centre=False)
        return o

    return over


P(Photo("IMG_0420"), 8, over=place("REINE"))
```

`write_text(frame, text, x, y, size, name, colour, t, out)`: positions and size as fractions of the screen,
letters come in one by one. Fonts (`name`): `big`, `demi`, `thin`, `rounded`, `lum`, `deco`, `bask`, `ital`,
`rune`; a theme adds one with `engine.FONTS["name"] = (file, index, weight)`.

Rule: **every size in pixels depends on `W` or `H`**. A text placed "40 pixels from the edge" is right in the
preview and glued to the edge in 4K.

## Writing your own view

```python
from atelier.core import photos


class Polaroid:
    def __init__(s, n):
        s.n = n

    def image(s, t, d, W, H, under=None):  # t: seconds since the shot began; d: shot length
        a = photos.photo(s.n, W)  # the graded photo, long side W
        return photos.view(a, W, H, *photos.center(s.n), 1 + 0.05 * t / d)
```

Only `image` is required; it must give the same frame for the same arguments, since any frame may be computed
alone, in any process. Useful tools in `atelier.core.photos`: `photo` (read and grade), `subject`, `center`, `framing` (largest zoom
that crops no face), `view` (fill the frame), `paste`, `mask`, `cutout`.

## Laying the final music over a finished cut

A film is cut on working tracks. When the final ones arrive, `atelier.audio.score.lay(chapters, table)` cuts the film
into new chapters by a table, each row giving the shot where a track starts, the track, its entry bar, its gain, its
crossfade and its fade-out. Every shot keeps its length in seconds, rounded to the beats of its new track.

## A drawing over the whole film

`engine.OVERLAY = function(frame, shots, duration, t, W, H)` draws over every finished frame, after the transitions and the
fades: what must stay still while the shots change under it. `maps/thread_marker.py` uses it for the corner marker of
a journey.

## A cartoon gag

`atelier.compose.gouache` is a small cartoon studio: outlines painted in gouache and ink on a canvas with a camera and
layers, a line that trembles twelve times per second, limbs and tails. A view of your montage calls it from its
`image(t, d, W, H, under)` and returns `canvas.finish()`.

## What a theme sets on the engine

- `engine.BANDS = 2.35`: wide format, black bars;
- `engine.FINISH = function(frame, t)`: finishing applied to every frame (grain, vignette…);
- `photos.IMPROVE = function(image, name)`: photo grading; `from atelier.image import grade` plugs in the
  automatic grade (white balance, contrast, shadows, sharpness).

These settings apply to the whole process: **one film, one main theme**.
