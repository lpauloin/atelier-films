"""A full-screen wall of photos: the panels of a layout are revealed one after the other, each framed on its subject."""

from atelier.core import engine

# layouts: a list of panels (x, y, width, height as fractions of the screen, direction of the move, side it arrives from)
LAYOUTS = {
    "3v": [(0, 0, 1 / 3, 1, "up", "h"), (1 / 3, 0, 1 / 3, 1, "down", "b"), (2 / 3, 0, 1 / 3, 1, "up", "h")],
    "2v": [(0, 0, 0.5, 1, "forward", "g"), (0.5, 0, 0.5, 1, "forward", "d")],
    "h+v": [(0, 0, 0.64, 1, "forward", "g"), (0.64, 0, 0.36, 1, "up", "b")],
    "v+h": [(0, 0, 0.36, 1, "up", "h"), (0.36, 0, 0.64, 1, "forward", "d")],
    "4": [(0, 0, 0.5, 0.5, "forward", "g"), (0.5, 0, 0.5, 0.5, "forward", "h"), (0, 0.5, 0.5, 0.5, "forward", "b"), (0.5, 0.5, 0.5, 0.5, "forward", "d")],
    "1+2": [(0, 0, 0.6, 1, "forward", "g"), (0.6, 0, 0.4, 0.5, "forward", "h"), (0.6, 0.5, 0.4, 0.5, "forward", "b")],
    "v+2": [(0, 0, 0.38, 1, "up", "h"), (0.38, 0, 0.62, 0.5, "forward", "d"), (0.38, 0.5, 0.62, 0.5, "forward", "d")],
    "4v": [(i / 4, 0, 1 / 4, 1, "up" if i % 2 else "down", "hb"[i % 2]) for i in range(4)],
}


def revealed_wall(specs, step, background, j, anchor, has_subject, file_of=str):
    """A split screen (`engine.Split`) of slides revealed one after the other, `step` seconds apart.

    specs         [(photo, x, y, w, h, direction of the tracking move, side it arrives from)], see LAYOUTS
    fond, j       colour and width of the joints (fraction of the width)
    anchor(n, R)  -> (cx, cy) that keeps the subject of photo n in a panel of aspect ratio R
    has_subject(n)  True when the photo has a known subject: its slide then moves forward, towards it, instead of
                  in the direction of the layout
    file_of(n)    the name the slide reads the photo under
    """
    c = []
    for i, (n, x, y, w, h, se, co) in enumerate(specs):
        cx, cy = anchor(n, w * 16 / (h * 9))
        c.append((engine.Slide(file_of(n), "forward" if has_subject(n) else se, 0.4, cy=cy, cx=cx), x, y, w, h, i * step, co))
    return engine.Split(c, background, j)
