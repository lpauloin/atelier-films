"""A burst of photos of one scene, registered on the first one so that they can be shown as a living photo.

Two ways of registering, each kept as the theme that needed it wrote it:

    register_similarity(A, files, zone)    the whole pose is moved, turned and scaled onto the first (common points,
                                           similarity transform), its light equalised; -> what was matched, and the
                                           rectangle common to all the poses
    keep_what_moved(A, files, …)           to the pixel (homography), then each pose keeps ONLY what moved: the
                                           background is that of the first pose, it cannot jitter

Both write the registered poses to `files` (the caller names them: they are its cache). Which pose is shown when:

    hold_and_fade(t, d, n, hold, crossfade)   each pose is held, then fades into the next
    pose_on_beat(t, step, per, pattern)       one pose per step of `per` beats, following `pattern`
    back_and_forth(n)                      the poses there and back: 0 1 2 3 2 1
"""

import math

import cv2
import numpy as np

from atelier.compose.easing import smootherstep


def _grey(a):
    return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)


def register_similarity(A, files, zone=None):
    """Register the images A[1:] onto A[0] and write them all to `files` (JPEG, quality 96); -> (infos, R).

    zone     (x0, y0, x1, y1) as fractions of the first image: where to look for the common points
    infos    per pose: (matches, matches kept, scale found)
    R        [x0, y0, x1, y1], fractions: the largest rectangle that every registered pose covers
    """
    h, w = A[0].shape[:2]
    sf = cv2.SIFT_create(7000)
    m0 = np.full((h, w), 255, np.uint8)
    if zone:
        m0[:] = 0
        x, y, X, Y = zone
        m0[int(y * h) : int(Y * h), int(x * w) : int(X * w)] = 255
    k0, d0 = sf.detectAndCompute(_grey(A[0]), m0)
    cv2.imwrite(files[0], A[0], [cv2.IMWRITE_JPEG_QUALITY, 96])
    f0 = A[0].astype(np.float32)
    common = np.full((h, w), 255, np.uint8)
    inf = []
    for f, a in zip(files[1:], A[1:]):
        k1, d1 = sf.detectAndCompute(_grey(a), None)
        m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d0, k=2) if x.distance < 0.74 * y.distance]
        p = np.float32([k1[x.queryIdx].pt for x in m])
        q = np.float32([k0[x.trainIdx].pt for x in m])
        M, ok = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=3.5, maxIters=9000)
        inf.append((len(m), int(ok.sum()), round(float(np.hypot(M[0, 0], M[0, 1])), 3)))
        r = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        va = cv2.warpAffine(np.full(a.shape[:2], 255, np.uint8), M, (w, h))
        common = cv2.min(common, va)
        r = r.astype(np.float32)
        G = np.clip(np.median(f0[va > 250], 0) / np.maximum(1, np.median(r[va > 250], 0)), 0.85, 1.18)
        cv2.imwrite(f, np.clip(r * G, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 96])
    x0, y0, x1, y1 = 0, 0, w, h
    while True:  # crop the emptiest side until no border is visible any more
        c = common[y0:y1, x0:x1]
        e = [(c[0] < 250).mean(), (c[-1] < 250).mean(), (c[:, 0] < 250).mean(), (c[:, -1] < 250).mean()]
        j = int(np.argmax(e))
        if e[j] == 0:
            break
        y0 += 2 * (j == 0)
        y1 -= 2 * (j == 1)
        x0 += 2 * (j == 2)
        x1 -= 2 * (j == 3)
    return inf, [(x0 + 2) / w, (y0 + 2) / h, (x1 - 2) / w, (y1 - 2) / h]


def keep_what_moved(A, files, strong=None, threshold=20, whole=False, guard=0.0012):
    """Register the images A[1:] onto A[0] to the pixel and write them all to `files` (PNG); -> per pose (points kept, mean error in pixels).

    Each pose is registered (SIFT points + MAGSAC homography), its light evened out on the first, then only what
    moved is taken from it: everything else is the first image.
    strong    polygons (fractions) always taken from the pose
    threshold    difference (0..255) from which a pixel has moved; guard = smallest moving area kept, fraction of the image
    whole     True: the whole pose is kept, background included
    """
    h, w = A[0].shape[:2]
    sf = cv2.SIFT_create(9000)
    k0, d0 = sf.detectAndCompute(_grey(A[0]), None)
    cv2.imwrite(files[0], A[0])
    f0 = A[0].astype(np.float32)
    infos = []
    for f, a in zip(files[1:], A[1:]):
        k1, d1 = sf.detectAndCompute(_grey(a), None)
        m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d0, k=2) if x.distance < 0.72 * y.distance]
        p = np.float32([k1[x.queryIdx].pt for x in m])
        q = np.float32([k0[x.trainIdx].pt for x in m])
        M, ok = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 2.0)
        ok = ok.ravel() > 0
        infos.append((int(ok.sum()), round(float(np.hypot(*(cv2.perspectiveTransform(p[ok][:, None], M)[:, 0] - q[ok]).T).mean()), 2)))
        b = cv2.warpPerspective(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        va = cv2.erode(cv2.warpPerspective(np.full(a.shape[:2], 255, np.uint8), M, (w, h)), np.ones((9, 9), np.uint8))
        df = np.abs(cv2.GaussianBlur(b, (0, 0), 3) - cv2.GaussianBlur(f0, (0, 0), 3)).mean(2)
        c = (df < np.percentile(df[va > 0], 60)) & (va > 0)
        # the light is measured where the two images agree best; when they are identical nothing is "below" and there is nothing to even out
        g = np.median(f0[c], 0) / np.maximum(1, np.median(b[c], 0)) if c.any() else np.ones(3, np.float32)
        b = np.clip(b * np.clip(g, 0.7, 1.4), 0, 255)
        if whole:
            ma = va.astype(np.float32) / 255
        else:
            e = max(3, w // 400)
            df = np.abs(cv2.GaussianBlur(b, (0, 0), e * 0.7) - cv2.GaussianBlur(f0, (0, 0), e * 0.7)).max(2)
            x = ((df > threshold) & (va > 0)).astype(np.uint8)
            x = cv2.morphologyEx(x, cv2.MORPH_OPEN, np.ones((e, e), np.uint8))
            x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, cv2.getStructuringElement(2, (e * 9, e * 9)))
            nb, lab, st, _ = cv2.connectedComponentsWithStats(x, 8)
            valid = st[:, 4] > guard * w * h
            valid[0] = False
            x = valid[lab].astype(np.uint8)
            cn, _ = cv2.findContours(x, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            x = cv2.drawContours(np.zeros_like(x), cn, -1, 1, -1)
            for po in strong or ():
                cv2.fillPoly(x, [np.int32(np.array(po) * [w, h])], 1)
            x = cv2.dilate(x, cv2.getStructuringElement(2, (e * 5, e * 5)))
            q = max(1, w // 480)
            free_area = cv2.resize(((x == 0) & (va > 0)).astype(np.float32), (w // q, h // q), interpolation=cv2.INTER_AREA)[..., None]
            fl = lambda z: (
                cv2.GaussianBlur(cv2.resize(z, (w // q, h // q), interpolation=cv2.INTER_AREA) * free_area, (0, 0), 22).reshape(h // q, w // q, 3) + 1e-3
            )  # noqa: E731
            g = cv2.resize(np.clip(fl(f0).sum(2) / fl(b).sum(2), 0.8, 1.25).astype(np.float32), (w, h))
            r = np.exp(-((cv2.distanceTransform(x, cv2.DIST_L2, 5) / (w * 0.022)) ** 2))
            # mist, a cloud: the light of the pose follows that of the background all around, otherwise the seam shows;
            # near the edge only, the people keep their real light
            b = np.clip(b * (1 + (g - 1) * r)[..., None], 0, 255)
            ma = cv2.GaussianBlur(x.astype(np.float32), (0, 0), e * 1.1) * (va / 255.0)
        cv2.imwrite(f, np.clip(f0 * (1 - ma[..., None]) + b * ma[..., None], 0, 255).astype(np.uint8))
    return infos


def hold_and_fade(t, d, n, hold=None, crossfade=0.55):
    """Which of n poses is shown t seconds into a burst of d seconds; -> (index, weight of the next pose, 0..1).

    hold = seconds per pose (d / n when not given); the last `crossfade` seconds of a pose fade into the next one.
    """
    T = hold or d / n
    i = min(n - 1, int(max(0, t) / T))
    r = t - i * T
    return i, (smootherstep((r - T + crossfade) / crossfade) if i < n - 1 else 0.0)


def back_and_forth(n):
    """The order of n poses shown there and back, ready to loop: 0, 1 … n-1, n-2 … 1."""
    return list(range(n)) + list(range(n - 2, 0, -1))


def pose_on_beat(t, step, per, pattern, lead=0.25):
    """The pose shown t seconds into the shot: `pattern` is walked through, one step every `per` beats of `step` seconds (the first beat falls at `lead`)."""
    return pattern[int(max(0, math.floor((t - lead + 0.02) / step / per))) % len(pattern)]
