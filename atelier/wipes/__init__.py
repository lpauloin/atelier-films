"""Transitions that do not depend on a look, one module per family; a theme registers the ones it offers in `engine.EXTRA`.

Every transition is a function (A, B, e, …) -> frame: A and B are the two images (uint8, same size), e goes from 0 to 1.
What makes the look (colours, a frieze, a tile, a sheet of paper, a sprite) comes in as keyword arguments or callbacks,
so that a theme binds its own art: `def kilim_tr(A, B, e): return band_sweep.carpet_roll(A, B, e, my_kilim)`.

    through       dissolve; fades through a colour, a page, black
    accents       cuts with an accent: white flash, burst of colour, image that settles
    luma_wipe     the new image arrives by its light
    openings      an opening grows: ringed iris, eye, arch, paper flower, a light that spreads, a window or a lens the camera enters
    band_sweep    a band crosses and leaves the new image: frieze, cloth, carpet roll, flat colours, brushstrokes
    crossing      something passes in front of the lens: wing, leaves, rolling stone, cord, towed load, grove, needles
    marbling      a sheet of marbled paper passes across
    mist, drum    a bank of fog; a cylinder with metal hoops
    smoke         a cloud comes towards the camera, takes the screen and opens on the next image: steam, gas, ash, dust
    shatter       pieces that fall, shards of mother-of-pearl that flip
    mosaic_flip   a grid of pieces that turn: wall tiles, studded bricks
    blinds        strips: shutters, pivoting slats, woven ribbons
    page_moves    paper: page turn, folding screen, pull tab, crack, sheet drop, laid print, ink stain
    stage         curtain, clapperboard, film slipping in the gate
    camera_moves  whip pans, zoom through, spin, sun glare, rush to a point, landmarks brought together, glide between two framings
    water         the water rises, drowns the image and withdraws on the next one
    fire          the paper burns from the bottom; the image goes out like an ember and the next one lights up

A shot takes a transition by name (a key of `engine.EXTRA`) or as a callable `tr(a, b, A, B, t, e, W, H)` called with
the two shots, their frames, the time and the progress. `bind` makes such a callable from a function of this package
and the settings of ONE cut, which is how a montage aims a transition at a point of its photos:

    P(view, beats, wipes.bind(camera_moves.push_in, 0.5, 0.4, 0.5, 0.45), 0.7)      rush to (0.5, 0.4) of the photo before
    P(view, beats, wipes.bind(water.waterline, timed=True), 1.5)                   the function also receives t=seconds
    P(view, beats, wipes.bind(openings.from_light, 0.6, 0.55, after=fire_colours.tint))     the frame goes through `after`
"""


def bind(wipe, *args, timed=False, after=None, **settings):
    """A transition for one shot, from `wipe(A, B, e, *args, **settings)`; timed: `t=` is passed too; after: a function applied to the frame."""

    def tr(a, b, A, B, t, e, W, H):
        o = wipe(A, B, e, *args, t=t, **settings) if timed else wipe(A, B, e, *args, **settings)
        return after(o) if after else o

    return tr
