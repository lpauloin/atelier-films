"""The parts of blender/lib that are plain numpy: the camera curve and the reading of a terrain. No Blender needed."""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/blender/lib")
import bl_camera  # noqa: E402
import bl_terrain  # noqa: E402

KEYS = [[0, 0.0, 5.0, 1.0], [10, 4.0, 5.0, 3.0], [25, 4.5, -2.0, 2.0], [40, 1.0, -2.5, 6.0], [60, 1.0, 3.0, 6.5]]


def written_out(K, t, rule, momentum=False):
    """The curve as each scene used to write it, one rule at a time."""
    K = np.array(K, float)
    x, y = K[:, 0], K[:, 1:]
    if t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    if rule == "harmonic":
        m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0)
    elif rule == "weighted":
        h = np.diff(x)[:, None]
        m[1:-1] = (d[:-1] * h[1:] + d[1:] * h[:-1]) / (h[:-1] + h[1:])
    else:
        m[1:-1] = (d[:-1] + d[1:]) / 2
        if rule == "flat":
            m[1:-1] = np.where(d[:-1] * d[1:] <= 0, 0, m[1:-1])
    if momentum == "end":
        m[-1] = d[-1]
    elif momentum:
        m[0], m[-1] = d[0], d[-1]
    i = int(np.searchsorted(x, t)) - 1
    hh = x[i + 1] - x[i]
    u = (t - x[i]) / hh
    return (2 * u**3 - 3 * u * u + 1) * y[i] + (u**3 - 2 * u * u + u) * hh * m[i] + (3 * u * u - 2 * u**3) * y[i + 1] + (u**3 - u * u) * hh * m[i + 1]


@pytest.mark.parametrize("rule", ["mean", "harmonic", "flat", "weighted"])
@pytest.mark.parametrize("momentum", [False, True, "end"])
def test_curve_is_the_rule_of_the_scenes(rule, momentum):
    for t in np.linspace(-5, 65, 281):
        assert np.array_equal(bl_camera.hermite_curve(KEYS, t, rule, momentum), written_out(KEYS, t, rule, momentum)), (rule, momentum, t)


def test_curve_passes_through_its_keys_and_stops_at_the_ends():
    for rule in ("mean", "harmonic", "flat"):
        for k in KEYS:
            assert np.allclose(bl_camera.hermite_curve(KEYS, k[0], rule), k[1:])
        assert np.array_equal(bl_camera.hermite_curve(KEYS, -100, rule), KEYS[0][1:])
        assert np.array_equal(bl_camera.hermite_curve(KEYS, 1000, rule), KEYS[-1][1:])
    assert np.array_equal(bl_camera.hermite_curve([[7, 1.0, 2.0]], 3), [1.0, 2.0]), "a single key is a constant"


def test_harmonic_and_flat_rules_do_not_overshoot_where_the_plain_one_does():
    K = [[0, 0.0], [10, 0.0], [11, 10.0], [30, 10.0]]  # a step: the plain rule swings below 0 and above 10
    plain = [float(bl_camera.hermite_curve(K, t)[0]) for t in np.linspace(0, 30, 601)]
    assert min(plain) < -0.1 and max(plain) > 10.1
    for rule in ("harmonic", "flat"):
        v = [float(bl_camera.hermite_curve(K, t, rule)[0]) for t in np.linspace(0, 30, 601)]
        assert min(v) >= -1e-9 and max(v) <= 10 + 1e-9, rule


def test_momentum_keeps_the_speed_at_both_ends():
    K = [[0, 0.0], [10, 10.0], [20, 30.0]]
    flat_start = float(bl_camera.hermite_curve(K, 0.1)[0])
    moving_start = float(bl_camera.hermite_curve(K, 0.1, momentum=True)[0])
    assert flat_start < 0.02 and abs(moving_start - 0.1) < 0.01, "slope 1 per frame on the first span"


def test_weighted_rule_and_end_momentum():
    K = [[0, 0.0], [10, 10.0], [40, 40.0]]  # the same speed on a short and on a long span: the weighted rule keeps it at the key
    around = [float(bl_camera.hermite_curve(K, t, "weighted", True)[0]) for t in (9.0, 10.0, 11.0)]
    assert np.allclose(np.diff(around), 1.0, atol=1e-6)
    end = float(bl_camera.hermite_curve(K, 39.9, "weighted", "end")[0])
    rest = float(bl_camera.hermite_curve(K, 39.9, "weighted")[0])
    assert abs(end - 39.9) < 0.01 and rest > 39.95, "with \"end\" the move arrives at full speed; without, it slows down before the last key"
    assert float(bl_camera.hermite_curve(K, 0.1, "weighted", "end")[0]) < 0.02, "and it still starts from rest"


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError, match="tangents"):
        bl_camera.hermite_curve(KEYS, 5, "smooth")


def test_read_terrain_and_height(tmp_path):
    h = np.arange(12, dtype=np.float32).reshape(3, 4) * 100  # metres, rows from north to south
    np.save(tmp_path / "elevation.npy", h)
    (tmp_path / "frame.json").write_text(json.dumps({"STEP": 500, "X0": -1000, "X1": 500, "Y0": 2000, "Y1": 3000}))
    C, g, step, x0, x1, y0, y1 = bl_terrain.read_terrain(str(tmp_path) + "/")
    assert (step, x0, x1, y0, y1) == (0.5, -1.0, 0.5, 2.0, 3.0) and C["STEP"] == 500
    assert np.allclose(g, h / 1000)
    assert bl_terrain.height_at(g, x0, y1, step, -1.0, 3.0) == pytest.approx(0.0), "north-west corner = first sample"
    assert bl_terrain.height_at(g, x0, y1, step, -0.5, 3.0) == pytest.approx(0.1), "one sample to the east"
    assert bl_terrain.height_at(g, x0, y1, step, -1.0, 2.5) == pytest.approx(0.4), "one sample to the south"
    assert bl_terrain.height_at(g, x0, y1, step, -0.75, 2.75) == pytest.approx(0.25), "bilinear in the middle of a square"
    assert bl_terrain.height_at(g, x0, y1, step, -50, 50) == pytest.approx(0.0), "clamped outside"
    assert bl_terrain.height_at(g, x0, y1, step, 50, -50) == pytest.approx(1.1, abs=1e-3), "clamped to the opposite corner"
    _, doubled, *_ = bl_terrain.read_terrain(str(tmp_path) + "/", 2.0)
    assert np.allclose(doubled, g * 2)


def test_data_root(monkeypatch):
    monkeypatch.delenv("ATELIER_DATA", raising=False)
    assert os.path.normpath(bl_terrain.data_root()) == ROOT + "/data" and bl_terrain.data_root().endswith("/")
    monkeypatch.setenv("ATELIER_DATA", "/somewhere/else")
    assert bl_terrain.data_root() == "/somewhere/else/"
