"""parcelles.py: prepares the 16:9 images reflected by the plots of the rice field (work/parcelles); the first one is the central plot (in 4K: it ends full frame)."""
import sys, os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/../atelier"); sys.path.insert(0, HERE + "/../atelier/styles"); os.chdir(HERE)
import cv2
from atelier import project
from atelier.core.photos import photo, view, framing
NS = "MOI_20240522_145345|" if 0 else ""
SEL = {l.split("\t")[0].replace("Vietnam-", ""): l.split("\t")[1].strip() for l in open(HERE + "/../Vietnam/work/selection.tsv") if "\t" in l}
CENTRE = "621"; OTHERS = "612 620 633 683 748 775 765 673 461 359 240 182 558 481 992".split()
if __name__ == "__main__":
    os.makedirs("work/parcelles", exist_ok=True)
    for i, n in enumerate([CENTRE] + OTHERS): g = 1 if i else 2; a = photo(SEL[n], 2400 * g); cx, cy, _ = framing(SEL[n], a.shape[1] / a.shape[0]); cv2.imwrite(f"work/parcelles/{i:02d}.jpg", view(a, 1920 * g, 1080 * g, cx, cy, 1.), [1, 94]); print(n, a.shape, SEL[n], round(cx, 2), round(cy, 2))
