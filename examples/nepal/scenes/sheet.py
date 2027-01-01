import cv2, glob, sys, numpy as np

R = []
for s in sys.argv[2:]:
    for f in sorted(glob.glob(f"work/t/{s}/i*.jpg")):
        a = cv2.imread(f)
        cv2.putText(a, s + f[-8:-4], (8, 24), 0, 0.7, (0, 255, 255), 2)
        R.append(a)
R += [R[0] * 0] * (-len(R) % 3)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(R[i : i + 3]) for i in range(0, len(R), 3)]))
