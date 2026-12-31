"""Cut-out map of a journey: an island of cut paper on a plain sea, the legs already travelled as dashes, today's leg being drawn.

The land is a picture with transparency kept in the film (a paper cut-out, drawn or generated); the stops are given
in the pixels of that picture. A vehicle rides at the tip of today's leg; the name of the stop just left stays on a
plate until the vehicle is half-way, the name of the stop reached pops up at the end.

The journey is a JSON file (the sample `examples/maps/island_loop.json` is the loop of the Madagascar film):

    {"island": "visuals/made/madagascar.png",   picture of the land, in the film folder
     "height": 2160,                              height of the frame for which zoom 1 shows the picture at its own size
     "centre": [640, 1150],                       point of the picture shown in the middle of the frame
     "vehicle": "pair_zebu_taxi_1",              the drawing that rides (the theme says how it is read)
     "places": {"TANA": [840, 1087], …}, "route": ["TANA", "ITASY", …]}

Shared map code used: `projection.View` (picture -> screen), `markers.dot` (stops). The dashes are its own: their
period is a whole fraction of each leg, not a length along the route.

A theme subclasses `CutoutRoute` and gives the look: colours, the font of the plates, the strip at the bottom of the
frame, how the vehicle is drawn and pasted, the finish.
"""

import functools
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atelier import paths, project
from atelier.compose import paste
from atelier.core.engine import smooth, ease_out
from atelier.maps import markers
from atelier.maps.projection import View

SAMPLE = paths.ROOT + "/examples/maps/island_loop.json"
DIN = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"


@functools.lru_cache(8)
def journey(file=SAMPLE):
    """The journey of a JSON file: island, height, centre, vehicle, places {name: (x, y)} and route [names]."""
    d = json.load(open(file, encoding="utf-8"))
    d["places"] = {n: tuple(p) for n, p in d["places"].items()}
    d["centre"] = tuple(d["centre"])
    return d


def din(T):
    """The condensed capitals of the plates, T pixels high."""
    return ImageFont.truetype(DIN, int(T))


@functools.lru_cache(4)
def island(picture, W, H, S, cx, cy, colour, shadow=0.35):
    """The land `picture` (a file with transparency) on a sea of colour `colour`, W x H: its point (cx, cy) in the middle, enlarged S times.

    The land casts a hard shadow towards the bottom right, as cut paper does. The result is kept: copy it before drawing.
    """
    a = cv2.imread(picture, -1)
    r = cv2.warpAffine(a, View((cx, cy), S, W, H).matrix(), (W, H), flags=cv2.INTER_AREA if S < 1 else cv2.INTER_CUBIC)
    al = r[..., 3:].astype(np.float32) / 255
    o = np.zeros((H, W, 3), np.float32)
    o[:] = colour
    d = int(H * 0.012)
    om = np.roll(al, (d, d), (0, 1))
    o *= 1 - shadow * om
    return (o * (1 - al) + r[..., :3] * al).astype(np.uint8)


def plate(o, txt, x, y, T, colour, e=1.0, font=din, edge=(228, 240, 246), shadow=(30, 24, 22), ink=(228, 240, 246)):
    """A name plate centred above the point (x, y) in pixels, letters T pixels high; it stays inside the frame. -> o

    colour = colour of the plate, edge, shadow, ink = of its rim, its shadow, its letters (BGR); e = how far it has grown
    (0 -> 1; the name is written once it is almost whole).
    """
    H, W = o.shape[:2]
    f = font(T)
    tw = int(f.getlength(txt))
    bw, bh = int((tw + T * 1.2) * e), int(T * 1.45 * e)
    if bw < 8:
        return o
    x0 = int(min(max(x - bw / 2, W * 0.03), W * 0.97 - bw))
    y0 = int(max(H * 0.04, y - bh - T * 0.9))
    g = max(2, int(T * 0.07))
    cv2.rectangle(o, (x0 + g * 2, y0 + g * 2), (x0 + bw + g * 2, y0 + bh + g * 2), shadow, -1)
    cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), colour, -1)
    cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), edge, g)
    if e > 0.9:
        im = Image.fromarray(np.ascontiguousarray(o[y0 : y0 + bh, x0 : x0 + bw, ::-1]))
        ImageDraw.Draw(im).text((bw // 2, bh // 2 + int(T * 0.06)), txt, tuple(ink[::-1]), font=f, anchor="mm")
        o[y0 : y0 + bh, x0 : x0 + bw] = np.array(im)[..., ::-1]
    return o


def leg_dashes(o, a, b, f, g, colour):
    """Draw the leg from a to b (pixels) as dashes of width g, up to the fraction f of the leg: a whole number of dashes per leg."""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(1, int(L / (g * 3.2)))
    for j in range(n):
        u0, u1 = j / n, (j + 0.55) / n
        if u0 >= f:
            break
        u1 = min(u1, f)
        cv2.line(
            o,
            (int(a[0] + (b[0] - a[0]) * u0), int(a[1] + (b[1] - a[1]) * u0)),
            (int(a[0] + (b[0] - a[0]) * u1), int(a[1] + (b[1] - a[1]) * u1)),
            colour,
            g,
            cv2.LINE_AA,
        )


class CutoutRoute:
    """Map of the journey: the route already travelled as dashes, today's leg is drawn and the vehicle moves to the stop `towards`, whose name pops up.

    towards = name of the stop reached (its last occurrence in the route); colour = colour of the sea; vehicle = the
    drawing that rides; k = which strip runs along the bottom; zoom = enlargement of the land.
    """

    journey = None  # the journey shown: a dict as `journey()` returns; None = the sample
    sea = (170, 170, 30)  # BGR
    line = (228, 240, 246)  # dashes, stops and the edge of the plates
    dark = (30, 24, 22)  # around the stops, under the plates
    reached = (40, 190, 250)  # the stop of the day
    plate_left = (110, 45, 38)
    plate_reached = (46, 87, 226)
    font = staticmethod(din)
    strip_height = 0.075  # of the strip at the bottom, fraction of the height; 0 = none

    def __init__(s, towards, colour=None, vehicle=None, k=2, zoom=2.5):
        _, route = s.stops()
        s.i = max(i for i, n in enumerate(route) if n == towards)
        s.colour = s.sea if colour is None else colour
        s.veh = s.trip()["vehicle"] if vehicle is None else vehicle
        s.k, s.z = k, zoom

    # ---- what a theme may change
    def trip(s):
        return s.journey or journey()

    def stops(s):
        """({place: (x, y) in the picture of the land}, [the places in the order of the journey])"""
        t = s.trip()
        return t["places"], t["route"]

    def land(s):
        """path of the picture of the land"""
        return f"{project.D}/{s.trip()['island']}"

    def strip(s, W, h):
        """the strip W x h at the bottom of the frame (an image), or None"""
        return None

    def vehicle(s, name):
        """the drawing that rides, as a sticker (premultiplied colours, alpha) for `paste.paste_sticker`"""
        raise NotImplementedError("a theme says how the vehicle of the map is drawn")

    def put(s, o, sticker, x, y, height, angle, shadow):
        return paste.paste_sticker(o, sticker, x, y, height, angle, shadow)

    def appear(s, u):
        """how far the plate of the stop reached has grown at progress u"""
        return ease_out(min(1.0, max(0.0, u)), 3)

    def finish(s, o):
        return o

    def base(s, W, H):
        return None

    # ---- the frame
    def image(s, t, d, W, H, under=None):
        trip = s.trip()
        places, route = s.stops()
        view = View(trip["centre"], s.z * H / trip["height"], W, H)
        o = island(s.land(), W, H, view.zoom, *view.centre, tuple(s.colour)).copy()
        b = int(H * s.strip_height)
        band = s.strip(W, b) if b else None
        if band is not None:
            o[H - b :] = band
            o[H - b - max(3, int(H * 0.007)) : H - b] = s.line
        P = [tuple(view(places[n])) for n in route[: s.i + 1]]
        e = smooth((t - 0.35) / max(0.6, d - 1.5))
        g = max(3, int(H * 0.008))
        for j in range(len(P) - 2):
            leg_dashes(o, P[j], P[j + 1], 1.0, g, s.line)
        leg_dashes(o, P[-2], P[-1], e, g, s.line)
        for p in P[:-1]:
            markers.dot(o, p, int(g * 1.1), s.line, int(g * 1.7), s.dark)
        if e > 0.97:
            markers.dot(o, P[-1], int(g * 1.7), s.reached, int(g * 2.4), s.dark)
        x = P[-2][0] + (P[-1][0] - P[-2][0]) * e
        y = P[-2][1] + (P[-1][1] - P[-2][1]) * e
        tq = math.floor(t * 12) / 12
        if e < 0.97:
            o = s.put(o, s.vehicle(s.veh), x / W, y / H - 0.045, 0.15, 4 * math.sin(tq * 14), 0.35)
        left = 1.0 if e < 0.5 else max(0.0, 1 - (e - 0.5) / 0.2)
        o = plate(o, route[s.i - 1], P[-2][0], P[-2][1], int(H * 0.042), s.plate_left, left, s.font, s.line, s.dark)
        if e > 0.9:
            o = plate(o, route[s.i], P[-1][0], P[-1][1], int(H * 0.062), s.plate_reached, s.appear((e - 0.9) / 0.1), s.font, s.line, s.dark)
        return s.finish(o)
