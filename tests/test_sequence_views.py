"""Replayed sequences beyond the plain one: joined to their neighbours, carried on, paced, stretched, locked, cut into, reversed."""

import os

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import engine
from atelier.views import sequence

W, H = 64, 36


def level(o):
    """the grey level of a flat frame, in tens"""
    return round(float(np.asarray(o).mean()) / 10)


class Flat:
    """a view whose bare frame is flat: 200 + 50 u"""

    n = "flat"

    def bare(s, u, W, H):
        return np.full((H, W, 3), 200 + 50 * u, np.uint8)


@pytest.fixture(scope="module")
def scene(film):
    """visuals/unit_seq (20 frames of level 0, 10, 20… 190), its _4k twin, and a shorter unit_short"""
    made = []
    for name, n, w in (("unit_seq", 20, 64), ("unit_seq_4k", 20, 128), ("unit_short", 8, 64), ("unit_short_4k", 5, 128)):
        d = f"{film}/visuals/{name}"
        os.makedirs(d)
        made.append(d)
        for i in range(n):
            cv2.imwrite(f"{d}/{i:04d}.jpg", np.full((w * 9 // 16, w, 3), i * 10, np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 100])
    yield "unit_seq"
    import shutil

    for d in made:
        shutil.rmtree(d)


def test_join_ends_blends_into_the_neighbours():
    a = np.full((H, W, 3), 100, np.uint8)
    assert sequence.join_ends(a, 5, 20, 4, W, H) is a
    assert level(sequence.join_ends(a, 0, 20, 4, W, H, start=Flat())) == 25, "frame 0 is the view before, at its end"
    assert level(sequence.join_ends(a, 2, 20, 4, W, H, start=Flat())) == round((100 + 250) / 20)
    assert sequence.join_ends(a, 4, 20, 4, W, H, start=Flat()) is a and sequence.join_ends(a, 15, 20, 4, W, H, end=Flat()) is a
    assert level(sequence.join_ends(a, 19, 20, 4, W, H, end=Flat())) == 20, "the last frame is the view after, at its start"
    assert level(sequence.join_ends(a, 17, 20, 4, W, H, end=Flat())) == 15


def test_joined_sequence(scene):
    class Joined(sequence.JoinedSequence):
        join = 4

        def __init__(s, name, **k):
            s.name = name
            vars(s).update(k)

        def fps(s):
            return 10

        def label(s, o, u):
            return o + 1

    at = lambda v, i: v.image(0.25 + i / 10, 9, W, H)  # noqa: E731
    assert level(at(Joined(scene), 5)) == 5 and level(at(Joined(scene), 19)) == 19
    assert level(at(Joined(scene, end=Flat()), 19)) == 20 and level(at(Joined(scene, start=Flat()), 0)) == 25
    assert level(at(Joined(scene, end=Flat(), k=40), 9)) == round((90 * 0.25 + 200 * 0.75) / 10), "the instance may give its own number of frames"
    assert int(at(Joined(scene, place="here"), 5)[0, 0, 0]) == 51, "the label of the theme is laid when there is a place name"
    with pytest.raises(FileNotFoundError):
        Joined("unit_nowhere").image(1.0, 9, W, H)


def test_joined_sequence_not_rendered_yet(scene):
    class Tolerant(sequence.JoinedSequence):
        large, missing = "required", (60, 25, 8)

        def __init__(s, name):
            s.name = name

    assert Tolerant("unit_nowhere").image(1.0, 9, W, H)[0, 0].tolist() == [60, 25, 8], "in the preview: a plain colour"
    with pytest.raises(AssertionError):
        Tolerant("unit_nowhere").image(1.0, 9, 2048, 1152)
    with pytest.raises(AssertionError):
        Tolerant("unit_short").image(1.0, 9, 2048, 1152)
    assert Tolerant(scene).image(0.25, 9, 2048, 1152).shape == (1152, 2048, 3)


def test_carried_sequence_hands_over_to_the_next_view(scene):
    class Carried(sequence.CarriedSequence):
        settle, over = 6, 4

        def __init__(s, name, end=None, place=None):
            s.name, s.end, s.place = name, end, place

        def fps(s):
            return 10

    v = Carried(scene, Flat())
    assert level(v.image(0.25 + 1.0, 6, W, H)) == 10, "before the camera stops: the sequence alone"
    assert level(v.image(0.25 + 1.6, 6, W, H)) == round((160 + 200) / 20), "halfway through the hand-over"
    assert level(v.image(0.25 + 1.9, 6, W, H)) == 20 and level(v.image(5.75, 6, W, H)) == 25, "then the view carries on alone, to its end"
    assert level(Carried(scene).image(5.0, 6, W, H)) == 19


def test_paced_sequence(scene):
    assert level(sequence.PacedSequence(scene).image(0.25, 9, W, H)) == 0
    engine_fps = engine.FPS
    assert level(sequence.PacedSequence(scene, 2.0, 4).image(0.25 + 3.2 / engine_fps, 9, W, H)) == 10, "from frame 4, two frames per frame"
    assert sequence.PacedSequence("unit_nowhere").image(1.0, 9, W, H)[0, 0].tolist() == [60, 60, 60]
    assert sequence.PacedSequence(scene).image(0.25, 9, 2048, 1152).shape == (1152, 2048, 3)
    with pytest.raises(AssertionError, match="5 4K frames for 8"):
        sequence.PacedSequence("unit_short").image(0.25, 9, 2048, 1152)


def test_stretched_sequence_fills_the_shot(scene):
    v = sequence.StretchedSequence(scene)
    assert v.form == "sequence unit_seq" and v.n == scene
    assert level(v.image(0.25, 4.5, W, H)) == 0 and level(v.image(4.25, 4.5, W, H)) == 19 and level(v.image(2.25, 4.5, W, H)) in (9, 10)
    part = sequence.StretchedSequence(scene, 5, 10)
    assert level(part.image(0.0, 4.5, W, H)) == 5 and level(part.image(4.4, 4.5, W, H)) == 9
    joined = sequence.StretchedSequence(scene, start=Flat(), end=Flat(), k=5)
    assert level(joined.image(0.25, 4.5, W, H)) == 25 and level(joined.image(4.25, 4.5, W, H)) == 20
    with pytest.raises(AssertionError):
        sequence.StretchedSequence("unit_nowhere").image(1.0, 4.5, W, H)


def test_locked_sequence_follows_the_source(scene):
    v = sequence.LockedSequence(scene, 10.0, 10.2)
    assert v.form == "sequence unit_seq"
    assert level(v.image(0.25, 3, W, H)) == 6 and level(v.image(0.35, 3, W, H)) == 9 and level(v.image(9.0, 3, W, H)) == 19
    assert level(sequence.LockedSequence(scene, 10.0, 9.0).image(0.25, 3, W, H)) == 0, "before the scene starts: its first frame"
    assert v.image(0.25, 3, 2048, 1152).shape == (1152, 2048, 3)


def test_cut_in_sequence(scene):
    class Clip:
        def clip_tile(s, seconds, W, H):
            return np.full((H, W, 3), 250, np.uint8)

    v = sequence.CutInSequence(scene, [(0.2, 0.8, Flat()), (0.8, 1.4, Clip())], fo=0.2)
    at = lambda u: v.image(0.25 + u, 9, W, H)  # noqa: E731
    assert level(at(0.1)) == 3, "outside the cut-ins: the sequence, 30 frames a second"
    assert level(at(0.5)) == round((200 + 50 * 0.5) / 10), "inside: the bare frame of the view, at its progress"
    assert 9 < level(at(0.3)) < 20, "coming in: a blend"
    assert level(at(0.79)) == 25 and level(at(0.81)) == 25, "two shots that touch: a straight cut, to the excerpt asked by seconds"
    assert sequence.CutInSequence("unit_nowhere", []).image(1.0, 9, W, H)[0, 0].tolist() == [60, 25, 8]


def test_reversed_sequence(scene):
    v = sequence.ReversedSequence(scene, v=1.0)
    assert level(v.image(0.25, 9, W, H)) == 19 and level(v.image(8.0, 9, W, H)) == 0
    assert level(v.image(0.6, 9, W, H)) > level(v.image(0.9, 9, W, H)), "backwards"
    assert level(sequence.ReversedSequence(scene, Flat(), k=4).image(0.25, 9, W, H)) == 25, "it leaves the view before, at its end"
    assert sequence.ReversedSequence("unit_nowhere").image(1.0, 9, W, H)[0, 0].tolist() == [60, 25, 8]
    with pytest.raises(AssertionError):
        sequence.ReversedSequence("unit_nowhere").image(1.0, 9, 2048, 1152)
