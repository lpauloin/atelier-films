"""The demo film must be the same everywhere, otherwise the reference frames are worth nothing."""

import json
import os

import numpy as np

from atelier import demo


def test_landscape_is_reproducible():
    a, box, mask = demo.landscape(2)
    b, _, _ = demo.landscape(2)
    assert a.shape == (1200, 1800, 3) and np.array_equal(a, b)
    x, y, w, h = box
    assert 0 < x < x + w < 1 and 0 < y < y + h < 1
    assert mask[int((y + h / 3) * 1200), int((x + w / 2) * 1800)] == 255, "the mask covers the subject"
    assert demo.paysage is demo.landscape and callable(demo.creer)


def test_whole_film(film):
    photos = sorted(os.listdir(film + "/originaux"))
    assert len(photos) == 12 and photos[0] == "DEMO_0001.jpg"
    records = [json.loads(line) for line in open(film + "/work/index.jsonl")]
    assert [r["f"] for r in records] == photos
    assert {"date", "beau", "visages", "att", "w", "h"} <= set(records[0])
    assert sum(r["h"] > r["w"] for r in records) == 2, "two upright photos"
    assert os.path.isfile(film + "/musique/DEMO.wav") and os.path.isfile(film + "/story.py")


def test_rhythm_found(film):
    r = json.load(open(film + "/work/rythme.json"))["DEMO"]
    assert abs(r["bpm"] - 120) < 0.5
    assert abs(r["dur"] - 40) < 0.2
    gaps = np.diff(r["temps"])
    assert abs(np.median(gaps) - 0.5) < 0.01 and gaps.max() < 0.6
    assert len(r["mesures"]) == 20
