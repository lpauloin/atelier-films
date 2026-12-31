"""A collage: cut-out subjects pasted as stickers on a plain ground, popping up one after the other on the beats."""

from atelier.compose import stickers


class StickerCollage:
    """Cut-out subjects that pop up as stickers, one per beat, on the ground of the look; an optional title.

    coul = colour of the ground; sujets = [(photo, cx, cy, height, angle)], positions and height as fractions of the
    frame; titre = text or None; k, tpos are for the look (which frieze, where the title goes); pas = seconds between
    two stickers. The look writes `ground(W, H) -> o`, `sticker_of(n)`, `title(o, t) -> o` (called from 0.15 s on) and
    `finish(o)`.
    """

    first, grow = 0.1, 0.28  # second the first sticker appears; seconds it takes to grow
    sway, calm = (2.5, 9), 0.9  # degrees and speed of the swaying; seconds it lasts
    shadow = 0.4

    def __init__(s, coul, sujets, titre=None, k=1, pas=0.4, tpos=(0.5, 0.13, 0.10)):
        s.coul, s.sujets, s.titre, s.k, s.pas, s.tpos = coul, sujets, titre, k, pas, tpos

    def ground(s, W, H):
        raise NotImplementedError

    def sticker_of(s, n):
        raise NotImplementedError

    def title(s, o, t):
        return o

    def finish(s, o):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        o = s.ground(W, H)
        for i, (n, cx, cy, hh, an) in enumerate(s.sujets):
            o = stickers.pop_sticker(
                o, lambda n=n: s.sticker_of(n), cx, cy, hh, an, t, s.first, s.pas * i, s.grow, (s.sway[0], s.sway[1], i * 2), s.calm, s.shadow
            )
        if s.titre and t > 0.15:
            o = s.title(o, t)
        return s.finish(o)
