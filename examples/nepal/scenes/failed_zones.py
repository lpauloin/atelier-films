import json, cv2, numpy as np

t = 0
for p, s in (("E", "town2b"), ("E", "bus1"), ("E", "bus2"), ("E", "pokharab"), ("V", "town2b"), ("V", "bus2")):
    J = json.load(open(f"work/scenes/B{p}_{s}.json"))
    B = []
    for i in J["images"]:
        z = J["zones"][str(i)]
        x0, x1 = int(z[0] * 1920) + 4, int(z[1] * 1920) - 4
        y0, y1 = int((1 - z[3]) * 1080) + 4, int((1 - z[2]) * 1080) - 4
        f = lambda q: cv2.imread(q)[max(0, y0) : y1, max(0, x0) : x1].astype(int)
        a = f(f"work/t/before_placing/{p}_{s}/i{i:04d}.jpg")
        b = f(f"work/3d/B{p}_{s}/i{i:04d}.jpg")
        d = np.abs(a - b).mean()
        m = np.median(np.abs(a - b).mean(2))
        if m > 8 or (b.max(2) < 6).mean() > 0.08:
            B.append(i)
    print(p, s, len(B), B)
    t += len(B)
    if B:
        J["images"] = B
        json.dump(J, open(f"work/scenes/C{p}_{s}.json", "w"))
print(t)
