"""Captions written over a shot, letter by letter, with the engine's fonts: they come in after the shot starts and leave before it ends.

place(name, alt…)                  to pass as `over=`: a place name and a figure after it, sharp letters with a soft shadow
writer(name, spacing, colour, step…)  a look's own `write_text`: the same call with the look's font, ink, spacing and pace as defaults
drop_cap(write, o, s…)            a word whose first letter is larger and in another colour
corner_name(o, s, t, re…)         a place name in small spaced capitals in a corner
spoken(o, lines, t, re…)          the voice of the film: centred lines that come one after the other
two_languages(o, a, b, t, re…)    a name in capitals and its translation below, flush left
"""

from atelier.core.engine import write_text, text_width, smooth
from atelier.text import glyphs


def place(name, alt=None, font=glyphs.DIN, colour=(255, 255, 255), side="l", accent=(96, 208, 255), y=0.82, sizes=(0.085, 0.075)):
    """A place name and, after it, a figure (its altitude, a date…) in the `accent` colour, at the bottom of the frame.

    side     "l": from the left margin; "r": ending at the right margin
    sizes    size of the text (fraction of the height) in the default font and in any other
    """

    def f(o, t, remaining):
        o = o if o.flags.writeable else o.copy()
        a = smooth((t - 0.35) / 0.5) * smooth(remaining / 0.35)
        T = sizes[0] if font == glyphs.DIN else sizes[1]
        px = glyphs.size(T, o.shape[0])
        w0 = sum(glyphs.word_mask(x, font, px).shape[1] for x in (name, alt) if x) / o.shape[1] + 0.012
        x0 = 0.05 if side == "l" else 0.95 - w0
        o = glyphs.shadowed(o, name, x0, y, T, colour, a, "l", font)
        if alt:
            w = glyphs.word_mask(name, font, px).shape[1] / o.shape[1]
            o = glyphs.shadowed(o, alt, x0 + w + 0.012, y, T, accent, a, "l", font)
        return o

    return f


def writer(name, spacing, colour, step, shadow=None, centred=None):
    """The `write_text` of a look: -> word(o, s, x, y, T, name, t, remaining, spacing, colour, step, centre, shadow) with the look's defaults.

    name = font, spacing = letter spacing, colour = ink (BGR), step = seconds between two letters; shadow = shadow under the letters
    (None: the engine's default); centred forces `centre` whatever the call says (None: the call decides, flush left by default).
    """

    def word(o, s, x, y, T, name=name, t=9.0, remaining=9.0, spacing=spacing, colour=colour, step=step, centre=False, shadow=shadow):
        extra = {} if shadow is None else {"shadow": shadow}
        return write_text(
            o, s, x, y, T, name, colour=colour, t=t, out=remaining, spacing=spacing, centre=centre if centred is None else centred, step=step, **extra
        )

    return word


def drop_cap(write, o, s, x, y, T, t, remaining, name, k=1.55, colour=(0, 0, 255), lag=0.12, gap=0.004):
    """The word `s` whose first letter is k times larger and in `colour`; `write` = the look's writer; the rest starts `lag` seconds later."""
    o = write(o, s[0], x, y, T * k, name, t, remaining, colour=colour)
    l = text_width(s[0], name, T * k) * o.shape[0] / o.shape[1]
    return write(o, s[1:], x + l + gap, y, T, name, t - lag, remaining)


def corner_name(o, s, t, re, x=0.045, y=0.925, T=0.040, name="rounded", spacing=0.12, step=0.02, shadow=0.6, delay=0.4, early=0.1):
    """A place name in capitals at (x, y), flush left; it starts `delay` seconds into the shot and leaves `early` seconds before its end."""
    return write_text(o, s.upper(), x, y, T, name, t=t - delay, out=re - early, spacing=spacing, centre=False, step=step, shadow=shadow)


def spoken(
    o, lines, t, re, y=0.915, T=0.074, name="demi", colour=(255, 255, 255), delay=0.6, stagger=1.1, leading=1.2, spacing=0.03, step=0.02, shadow=0.62, top=None
):
    """The voice of the film: centred lines, one after the other (`stagger` seconds apart, the first after `delay`).

    y = height of the LAST line (the others stack above, `leading` * T apart); top = height of the FIRST line instead
    (the others below). The lines leave together 0.15 s before the end of the shot.
    """
    for i, l in enumerate(lines):
        yy = (top + i * T * leading) if top is not None else (y - (len(lines) - 1 - i) * T * leading)
        o = write_text(o, l, 0.5, yy, T, name, colour=colour, t=t - delay - i * stagger, out=re - 0.15, spacing=spacing, centre=True, step=step, shadow=shadow)
    return o


def two_languages(o, a, b, t, re, y=0.875, upper=str.upper, fonts=("lum", "ital"), colour=(255, 255, 255), shadow=0.85):
    """A place name at the bottom left: `a` in capitals (made by `upper`), its translation `b` below in the second font."""
    if a:
        o = write_text(o, upper(a), 0.045, y, 0.056, fonts[0], colour=colour, t=t - 0.15, out=re - 0.1, spacing=0.10, centre=False, step=0.008, shadow=shadow)
    if b:
        o = write_text(o, b, 0.047, y + 0.062, 0.052, fonts[1], colour=colour, t=t - 0.3, out=re - 0.1, centre=False, step=0.006, shadow=shadow)
    return o
