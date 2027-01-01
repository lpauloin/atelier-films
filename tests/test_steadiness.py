"""atelier steadiness: jumps, frozen frames and areas that tremble every other frame in a rendered sequence."""

import cv2
import numpy as np

from atelier.checks import steadiness


def sequence(folder, n=40, tremble=False, jump=None, frozen=None, ext="jpg"):
    """write n frames of 960 x 540: a textured ground that slides steadily; tremble: a corner flickers every other frame"""
    folder.mkdir()
    r = np.random.default_rng(1)
    ground = cv2.GaussianBlur(r.random((540, 1400)).astype(np.float32), (0, 0), 6)
    ground = (ground - ground.min()) / (ground.max() - ground.min()) * 200 + 20
    for k in range(n):
        x = 2 * (k if frozen != k else k - 1) + (150 if jump is not None and k >= jump else 0)
        a = ground[:, x : x + 960].copy()
        if tremble:
            a[380:, :150] += 14 if k % 2 else -14
        cv2.imwrite(str(folder / f"i{k + 5:04d}.{ext}"), np.clip(a, 0, 255).astype(np.uint8))
    return str(folder)


def test_a_steady_sequence_has_nothing_to_report(tmp_path, capsys):
    d = sequence(tmp_path / "steady")
    r = steadiness.check(d)
    assert r["frames"] == 40 and r["jumps"] == [] and r["frozen"] == 0 and r["trembling"] == [] and r["cells"] == 60 * 3
    assert abs(r["even"] - r["odd"]) < 0.05 * r["even"]
    assert steadiness.main([d]) == 0 and "40 frames, jumps [], frozen 0" in capsys.readouterr().out


def test_a_corner_that_flickers_every_other_frame_is_found(tmp_path, capsys):
    d = sequence(tmp_path / "tremble", tremble=True)
    r = steadiness.check(d)
    assert r["jumps"] == [] and r["trembling"], "the tremble is not a jump of the whole frame"
    assert {(i, j) for _, _, _, i, j in r["trembling"]} <= {(4, 0), (5, 0), (4, 1), (5, 1), (4, 2), (5, 2)}, "only the cells of the bottom-left corner"
    flip, strength = r["trembling"][0][:2]
    assert flip < -0.9 and strength > 5, "the deviation flips at every frame"
    assert min(k for _, _, k, _, _ in r["trembling"]) == 6, "slices are named by the numbers of their frames: the first file is i0005"
    assert steadiness.main([d]) == 1
    out = capsys.readouterr().out
    assert "trembling" in out and "row 5 column 0" in out


def test_a_jump_and_a_frozen_frame_are_found(tmp_path):
    r = steadiness.check(sequence(tmp_path / "jump", jump=20, ext="png"))
    assert [i for i, _ in r["jumps"]] == [20] and r["frozen"] == 0
    r = steadiness.check(sequence(tmp_path / "frozen", frozen=12))
    assert r["frozen"] == 1


def test_small_helpers(tmp_path, capsys):
    assert steadiness.number("/a/b/i0042.jpg") == 42 and steadiness.number("frame.png") == 0
    d = np.array([0, 1.0, 1.1, 0.9, 1.0, 1.0, 9.0, 1.0, 1.0])
    assert steadiness.jumps(d) == [(6, 9.0)]
    (tmp_path / "empty").mkdir()
    assert steadiness.check(str(tmp_path / "empty"))["frames"] == 0 and steadiness.main([str(tmp_path / "empty")]) == 1
    assert "no frame" in capsys.readouterr().out
