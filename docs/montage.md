# Writing a montage

The montage of a film is a Python module in its folder, `story.py` by default (`histoire.py` is still read).
It defines a `film()` function that returns the list of chapters. The whole film is there: the order of the
shots, their length, their transitions, the text. Proofread it with `atelier sheet` (one frame per shot) and
`atelier preview`.

A folder may hold several montages (`trial_a.py`, `journey.py`…): `atelier --montage journey preview`.

## Shots and chapters

```python
from atelier.core.montage import P, Chapter

P(vue, temps, tr="coupe", dt=0.42, nom=None, cote="g", texte=None, dessus=None, halo=None, grains=0.0, bruit=None)
Chapter(nom, musique, m0, plans, fin=1.2, entree=0.05, gain=0.0, croise=0.0)
```

Argument names are the original French ones; they are part of the montage language and are kept stable.

| Argument | Meaning |
|---|---|
| `vue` | the view: what is on screen, an object with `image(t, d, W, H, dessous)` |
| `temps` | length of the shot in **beats of the music**. At 120 beats per minute, 8 beats = 4 seconds |
| `tr`, `dt` | transition into the shot, and its length in seconds |
| `nom`, `cote` | a discreet label at the bottom, left (`"g"`) or right (`"d"`) |
| `texte(o, t, left)` | drawing slipped *behind* the cut-out subject (a title behind an animal) |
| `dessus(o, t, left)` | drawing laid over everything (a place name) |
| `bruit` | `(sound file, start in s, gain in dB)` played under the shot |
| `musique` | name of a file in `musique/`, without `.wav` |
| `m0` | bar of the track where the chapter starts (0 = the beginning) |
| `fin`, `entree` | sound fade-out and fade-in, in seconds; `gain` in dB |
| `croise` | seconds of true crossfade with the track of the previous chapter |

To set a shot length in seconds rather than beats: `temps = round(seconds / beat)` where
`beat = 60 / R[track]["bpm"]` (`from atelier.core.montage import R`).

Rules of thumb from the films made: a photo is looked at for 3 to 3.5 seconds, 4 at most for a group; below
2 seconds the film gets nervous, above 5 it falls asleep.

## Naming a photo

A photo of `originaux/` is named by its file, with or without extension: `"IMG_0420"` or `"IMG_0420.jpg"`.
A visual you made, `visuels/x.png`, is named `"V_x"`: it is not colour graded.

## Engine views (`atelier.core.engine`)

| View | What you see |
|---|---|
| `Photo(n, cadre, sens, force)` | layered photo: if a mask exists (`work/masques/n.png`), the subject comes off the background. `sens` (direction): avant, arriere, gauche, droite, haut, bas |
| `Slide(n, sens, force, cy, cx)` | the 16:9 window travels over the whole photo, or pushes in and pulls out |
| `Dolly(n, sens, horizon)` | camera on a rail: the distance almost still, the ground sliding in perspective |
| `Pano(n, sens, x0, x1)` | a real panorama travelled across its width |
| `Split(cases)` | split screen; `cases = [(view, x, y, w, h, entry in s, entry direction)]`, as fractions of the screen |
| `Burst(views, instants)` | a series of images cut on the beats |
| `Video(n, debut, duree, vitesse)` | a video excerpt |
| `Clip(p)` | a video passage prepared (stabilized, cut out) by `atelier tool clips` |
| `Visual(n, horizon)` | an illustration with depth: the foreground moves faster than the horizon |
| `Black(colour)` | a plain screen |
| `ReliefMap(folder, i0, i1, names)` | a relief map computed in Blender, with a crisp overlay of names |

Each style adds its own: see [themes.md](themes.md).

## Transitions

In the engine: `"coupe"` (cut), `"fondu"` (crossfade), `"glisse"`, `"glisse-"` (whip pan left/right), `"monte"`,
`"monte-"` (whip tilt), `"zoom"`, `"soleil"` (sun flare). A style adds more with
`engine.EXTRA["name"] = function(A, B, e)`: `luma`, `brise`, `aile`, `noir` (saga), `iris`, `bandes`, `volets`,
`pose`, `flash`, `feuilles` (tropique), `nuage`, `moulin` (annapurna)…

A transition can also be a callable object that uses the content of both photos (`atelier.core.transitions`):

```python
from atelier.core.transitions import Through, Neighbor

P(Vue("IMG_2"), 7, Through(), 1.8)                 # fly through the photo along its depth
P(Vue("IMG_3"), 7, Neighbor("droite", "fond"), 1.8)   # pull back: the next photo stands beside it
```

Three or four different transitions are enough for a film; beyond that it "jumps all over the place".

## Text

```python
from atelier.core.engine import write_text

def place(name):
    def over(o, t, left):
        write_text(o, name, 0.06, 0.90, 0.05, "gros", t=t, sortie=left, centre=False)
        return o
    return over

P(Photo("IMG_0420"), 8, dessus=place("REINE"))
```

`write_text(frame, text, x, y, size, font, coul, t, sortie)`: positions and size as fractions of the screen,
letters come in one by one. Fonts: `gros`, `demi`, `fin`, `rond`, `lum`, `deco`, `bask`, `ital`, `rune`; a style
adds one with `engine.POLICES["name"] = (file, index, weight)`.

Rule: **every size in pixels depends on `W` or `H`**. A text placed "40 pixels from the edge" is right in the
preview and glued to the edge in 4K.

## Writing your own view

```python
class Polaroid:
    def __init__(s, n): s.n = n
    def base(s, W, H): return None                      # optional preparation, called before rendering
    def image(s, t, d, W, H, dessous=None):             # t: seconds since the shot began; d: shot length
        a = photos.photo(s.n, W)                        # the graded photo, long side W
        return photos.view(a, W, H, *photos.center(s.n), 1 + 0.05 * t / d)
```

Useful tools in `atelier.core.photos`: `photo` (read and grade), `subject`, `center`, `framing` (largest zoom
that crops no face), `view` (fill the frame), `paste`, `mask`, `cutout`.

## What a style sets on the engine

- `engine.BANDES = 2.35`: wide format, black bars;
- `engine.FINIR = function(frame, t)`: finishing applied to every frame (grain, vignette…);
- `photos.MIEUX = function(image, name)`: photo grading; `import atelier.image.grade` plugs in the automatic
  grade (white balance, contrast, shadows, sharpness).

These settings apply to the whole process: **one film, one main style**.
