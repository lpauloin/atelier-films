"""The montage of the film. Each shot lasts a number of beats of the music; each chapter has its track.

As it is, this file edits a first draft: a title, then the best photos of the index in date order.
Rewrite it shot by shot (models in the examples/ folder of Atelier).

    atelier sheet       one frame per shot
    atelier preview     the film in 720p
"""

from atelier import project
from atelier.core import photos
from atelier.core.montage import Chapter, P, R
from atelier.themes.dark_epic import *  # default theme: dark, wide format, engraved letters. The others: atelier/themes

BEAT = [0.6]


def track(m):
    """Choose the track of the chapter and set the length of a beat."""
    BEAT[0] = 60 / R[m]["bpm"]
    return m


def full(n, beats, tr="coupe", dt=0.5, **k):
    """Full-frame photo for a number of beats; tr = coupe, fondu, luma, brise, aile, noir, zoom, glisse."""
    return P(Plein(n, pas=BEAT[0], **k), beats, tr, dt)


def hero(n, beats, tr="coupe", dt=0.5, **k):
    """Cut-out subject standing out from its background (needs work/masques/<n>.png)."""
    return P(Heros(n, pas=BEAT[0], **k), beats, tr, dt)


def video(n, start, beats, tr="coupe", dt=0.5, speed=1.0, **k):
    """Video excerpt starting at `start` seconds."""
    return P(Film(n, start, round(beats * BEAT[0] * speed + 1.2, 1), speed, **k), beats, tr, dt)


def first_draft(how_many=24):
    """The best photos (aesthetic score of the index), back in date order."""
    best = sorted((r for n, r in photos.IDX.items() if not n.startswith("V_")), key=lambda r: -r.get("beau", 0))[:how_many]
    return [r["f"].rsplit(".", 1)[0] for r in sorted(best, key=lambda r: (r.get("date") or "9", r["f"]))]


def film():
    names = first_draft()
    if not names:
        raise SystemExit("no photo in the index: put the photos in originaux/ then run `atelier index`")
    m = track(sorted(R)[0])
    tr = ["luma", "coupe", "fondu", "coupe", "brise", "coupe", "aile", "coupe"]
    shots = [P(Titre(names[0], project.NAME, "a film to write"), 12)] + [full(n, 4, tr[i % len(tr)], 0.8) for i, n in enumerate(names[1:])]
    return [Chapter("First draft", m, 0, shots, fin=2.0)]
