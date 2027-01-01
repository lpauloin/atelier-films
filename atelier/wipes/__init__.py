"""Transitions that do not depend on a look, one module per family; a theme registers the ones it offers in `engine.EXTRA`.

Every transition is a function (A, B, e, …) -> frame: A and B are the two images (uint8, same size), e goes from 0 to 1.
What makes the look (colours, a frieze, a tile, a sheet of paper, a sprite) comes in as keyword arguments or callbacks,
so that a theme binds its own art: `def kilim_tr(A, B, e): return band_sweep.carpet_roll(A, B, e, my_kilim)`.

    through       dissolve; fades through a colour, a page, black
    accents       cuts with an accent: white flash, burst of colour, image that settles
    luma_wipe     the new image arrives by its light
    openings      an opening grows in the middle: ringed iris, eye, arch, flower cut in paper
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
    camera_moves  whip pan, zoom through, spin, sun glare
"""
