"""Captions written over a shot, letter by letter, with the engine's fonts: they come in after the shot starts and leave before it ends.

place(nom, alt…)                  to pass as `dessus=`: a place name and a figure after it, sharp letters with a soft shadow
writer(nom, inter, coul, pas…)    a look's own `write_text`: the same call with the look's font, ink, spacing and pace as defaults
drop_cap(write, o, s…)            a word whose first letter is larger and in another colour
corner_name(o, s, t, re…)         a place name in small spaced capitals in a corner
spoken(o, lines, t, re…)          the voice of the film: centred lines that come one after the other
two_languages(o, a, b, t, re…)    a name in capitals and its translation below, flush left
"""

from atelier.core.engine import write_text, text_width, smooth
from atelier.text import glyphs


def place(nom, alt=None, pol=glyphs.DIN, coul=(255, 255, 255), cote="g", accent=(96, 208, 255), y=0.82, sizes=(0.085, 0.075)):
    """A place name and, after it, a figure (its altitude, a date…) in the `accent` colour, at the bottom of the frame.

    cote     "g": from the left margin; "d": ending at the right margin
    sizes    size of the text (fraction of the height) in the default font and in any other
    """

    def f(o, t, reste):
        o = o if o.flags.writeable else o.copy()
        a = smooth((t - 0.35) / 0.5) * smooth(reste / 0.35)
        T = sizes[0] if pol == glyphs.DIN else sizes[1]
        px = glyphs.size(T, o.shape[0])
        w0 = sum(glyphs.word_mask(x, pol, px).shape[1] for x in (nom, alt) if x) / o.shape[1] + 0.012
        x0 = 0.05 if cote == "g" else 0.95 - w0
        o = glyphs.shadowed(o, nom, x0, y, T, coul, a, "g", pol)
        if alt:
            w = glyphs.word_mask(nom, pol, px).shape[1] / o.shape[1]
            o = glyphs.shadowed(o, alt, x0 + w + 0.012, y, T, accent, a, "g", pol)
        return o

    return f


def writer(nom, inter, coul, pas, ombre=None, centred=None):
    """The `write_text` of a look: -> mot(o, s, x, y, T, nom, t, reste, inter, coul, pas, centre, ombre) with the look's defaults.

    nom = font, inter = letter spacing, coul = ink (BGR), pas = seconds between two letters; ombre = shadow under the letters
    (None: the engine's default); centred forces `centre` whatever the call says (None: the call decides, flush left by default).
    """

    def mot(o, s, x, y, T, nom=nom, t=9.0, reste=9.0, inter=inter, coul=coul, pas=pas, centre=False, ombre=ombre):
        extra = {} if ombre is None else {"ombre": ombre}
        return write_text(o, s, x, y, T, nom, coul=coul, t=t, sortie=reste, inter=inter, centre=centre if centred is None else centred, pas=pas, **extra)

    return mot


def drop_cap(write, o, s, x, y, T, t, reste, nom, k=1.55, coul=(0, 0, 255), lag=0.12, gap=0.004):
    """The word `s` whose first letter is k times larger and in `coul`; `write` = the look's writer; the rest starts `lag` seconds later."""
    o = write(o, s[0], x, y, T * k, nom, t, reste, coul=coul)
    l = text_width(s[0], nom, T * k) * o.shape[0] / o.shape[1]
    return write(o, s[1:], x + l + gap, y, T, nom, t - lag, reste)


def corner_name(o, s, t, re, x=0.045, y=0.925, T=0.040, nom="rond", inter=0.12, pas=0.02, ombre=0.6, delay=0.4, early=0.1):
    """A place name in capitals at (x, y), flush left; it starts `delay` seconds into the shot and leaves `early` seconds before its end."""
    return write_text(o, s.upper(), x, y, T, nom, t=t - delay, sortie=re - early, inter=inter, centre=False, pas=pas, ombre=ombre)


def spoken(
    o, lignes, t, re, y=0.915, T=0.074, nom="demi", coul=(255, 255, 255), delay=0.6, stagger=1.1, leading=1.2, inter=0.03, pas=0.02, ombre=0.62, top=None
):
    """The voice of the film: centred lines, one after the other (`stagger` seconds apart, the first after `delay`).

    y = height of the LAST line (the others stack above, `leading` * T apart); top = height of the FIRST line instead
    (the others below). The lines leave together 0.15 s before the end of the shot.
    """
    for i, l in enumerate(lignes):
        yy = (top + i * T * leading) if top is not None else (y - (len(lignes) - 1 - i) * T * leading)
        o = write_text(o, l, 0.5, yy, T, nom, coul=coul, t=t - delay - i * stagger, sortie=re - 0.15, inter=inter, centre=True, pas=pas, ombre=ombre)
    return o


def two_languages(o, a, b, t, re, y=0.875, upper=str.upper, fonts=("lum", "ital"), coul=(255, 255, 255), ombre=0.85):
    """A place name at the bottom left: `a` in capitals (made by `upper`), its translation `b` below in the second font."""
    if a:
        o = write_text(o, upper(a), 0.045, y, 0.056, fonts[0], coul=coul, t=t - 0.15, sortie=re - 0.1, inter=0.10, centre=False, pas=0.008, ombre=ombre)
    if b:
        o = write_text(o, b, 0.047, y + 0.062, 0.052, fonts[1], coul=coul, t=t - 0.3, sortie=re - 0.1, centre=False, pas=0.006, ombre=ombre)
    return o
