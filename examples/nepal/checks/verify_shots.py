import sys, traceback

sys.path[:0] = [".", "work/t"]
from shots import L

bad = 0
for i, p in enumerate(L):
    T = p.t1 - p.t0 + 0.5
    for t in (0.05, T * 0.5, T - 0.05):
        try:
            a = p.view.image(t, T, 640, 360)
            assert a is not None and a.shape[:2] == (360, 640), "size"
        except Exception as e:
            bad += 1
            print(
                i,
                type(p.view).__name__,
                getattr(p.view, "name", getattr(p.view, "n", "")),
                round(t, 2),
                repr(e)[:120],
                "|",
                traceback.extract_tb(e.__traceback__)[-1][:3],
            )
            break
print(len(L), "shots,", bad, "in error")
