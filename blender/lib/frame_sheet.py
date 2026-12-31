"""frame_sheet.py OUT COLUMNS WIDTH IMAGES...: pastes test frames side by side into one sheet.

Usage:
    python frame_sheet.py out.jpg columns width image1 image2 ...
Each image is resized to `width` pixels and labelled with the end of its path; the sheet has `columns` images per row.
"""

import sys, cv2, numpy as np, os

o, c, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
I = []
for f in sys.argv[4:]:
    a = cv2.imread(f)
    a = cv2.resize(a, (w, round(w * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.putText(a, "/".join(f.split("/")[-2:])[6:], (8, 20), 0, 0.5, (0, 0, 255), 1, 16)
    I.append(a)
while len(I) % c:
    I.append(np.zeros_like(I[0]))
cv2.imwrite(o, np.vstack([np.hstack(I[i : i + c]) for i in range(0, len(I), c)]))
