import json
import numpy as np
from atelier.terrain.flight import point

for sc in ("bus1", "bus2", "pokharab", "town2b"):
    for pre in "EV":
        J = json.load(open(f"work/scenes/B{pre}_{sc}.json"))
        O = json.load(open(f"work/scenes/{pre}_{sc}.json"))["bus"]["pos"]
        Z = {}
        I = []
        a_ = []
        for i in J["images"]:
            q = J["camera"][i][1:]
            X = []
            for b in (O[i], J["bus"]["pos"][i]):
                for dx in (-0.55, 0, 0.55):
                    for dy in (-0.55, 0, 0.55):
                        for dz in (-0.05, 0.22):
                            X.append(point(q, [b[0] + dx, b[1] + dy, b[2] + dz], 1920, 1080))
            X = np.array([x for x in X if x[2] > 0])
            if not len(X):
                continue
            x0, x1, y0, y1 = X[:, 0].min() - 20, X[:, 0].max() + 20, X[:, 1].min() - 20, X[:, 1].max() + 20
            if x1 <= 0 or x0 >= 1920 or y1 <= 0 or y0 >= 1080:
                continue
            x0, x1 = max(0, x0) / 1920, min(1920, x1) / 1920
            y0, y1 = max(0, y0) / 1080, min(1080, y1) / 1080
            Z[str(i)] = [x0, x1, 1 - y1, 1 - y0]
            I.append(i)
            a_.append((x1 - x0) * (y1 - y0))
        J["zones"] = Z
        J["images"] = I
        json.dump(J, open(f"work/scenes/B{pre}_{sc}.json", "w"))
        print(pre, sc, len(I), "mean area", np.mean(a_).round(2) if a_ else 0)
