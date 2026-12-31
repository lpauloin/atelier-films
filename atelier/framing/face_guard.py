"""The face guard: does a framing cut a face? One test, one registry of alerts, one profile of margins per style.

A photo is reframed everywhere (zoom, pan, split screen, round portraits). The index knows where the faces are
(`photos.IDX[n]["visages"]`: boxes x, y, w, h as fractions of the photo). A face is CUT by a window when its box,
enlarged by the hair and the chin, is neither whole inside the window nor out of it.

    Profile(left, top, right, bottom, …)   how far the box of a face is enlarged, and how strict the test is
    faces(n, profile)                      [(box of the index, enlarged box)] of the faces large enough to count
    cut_faces(n, window, profile)          those that the window (x0, y0, x1, y1), in fractions of the photo, cuts
    registry(name)                         the set where a style records its alerts; ALERTS holds them all
    all_alerts()                           every alert recorded in this process

The films were proofread with the margins of their own style: a profile is part of a style and must not be
"harmonised" (a wider margin raises alerts on a film that was accepted, a narrower one hides a cut forehead).
"""

from dataclasses import dataclass

from atelier.core.photos import IDX

ALERTS = {}  # name of a style -> its set of alerts (strings or tuples, as the style writes them)


def registry(name):
    """The set of alerts of the style `name`, created the first time; a style binds its ALERTES to it."""
    return ALERTS.setdefault(name, set())


def all_alerts():
    """Every alert recorded in this process, whatever the style, as a set."""
    return set().union(*ALERTS.values()) if ALERTS else set()


@dataclass(frozen=True)
class Profile:
    """How a style looks at a face. The enlarged box goes from x - left * w to x + right * w and from y - top * h to y + bottom * h.

    left, top, right, bottom   multiples of the width and height of the box of the index (right = 1, bottom = 1: its own edge)
    min_area     a smaller face (fraction of the photo) is somebody in the background: not checked
    strict_area  True: the area must be above min_area; False: at least min_area
    tol          (left, top, right, bottom): how far the enlarged box may pass each edge of the window and still be whole
    outside      which box must be out of the window for the face not to count: "margins" (the enlarged one), "face" (the
                 box of the index), None (a face out of the window counts as cut: the window is expected to hold them all)
    out_tol      a box that enters the window by less than this is still out
    clamp        True: the margins stop at the edge of the photo
    top_free     the top margin is not checked when the window starts within this of the top of the photo (nothing more to show)
    """

    left: float = 0.0
    top: float = 0.0
    right: float = 1.0
    bottom: float = 1.0
    min_area: float = 0.0006
    strict_area: bool = False
    tol: tuple = (0.004, 0.004, 0.004, 0.004)
    outside: str | None = "margins"
    out_tol: float = 0.0
    clamp: bool = False
    top_free: float | None = None


def faces(n, profile):
    """[(box of the index, enlarged box (x0, y0, x1, y1))] for the faces of photo `n` that are large enough to be checked."""
    found = []
    for b in IDX.get(n, {}).get("visages") or []:
        area = b[2] * b[3]
        if not (area > profile.min_area if profile.strict_area else area >= profile.min_area):
            continue
        box = (b[0] - profile.left * b[2], b[1] - profile.top * b[3], b[0] + profile.right * b[2], b[1] + profile.bottom * b[3])
        if profile.clamp:
            box = (max(0, box[0]), max(0, box[1]), min(1, box[2]), min(1, box[3]))
        found.append((b, box))
    return found


def is_cut(b, box, f, profile):
    """True when the face `b`, enlarged to `box`, is cut by the window f = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    tl, tt, tr, tb = profile.tol
    top_ok = y0 >= f[1] - tt or (profile.top_free is not None and not f[1] > profile.top_free)
    if x0 >= f[0] - tl and x1 <= f[2] + tr and top_ok and y1 <= f[3] + tb:
        return False
    if profile.outside is None:
        return True
    ox0, oy0, ox1, oy1 = box if profile.outside == "margins" else (b[0], b[1], b[0] + b[2], b[1] + b[3])
    k = profile.out_tol
    return not (ox1 <= f[0] + k or ox0 >= f[2] - k or oy1 <= f[1] + k or oy0 >= f[3] - k)


def cut_faces(n, window, profile):
    """[(box of the index, enlarged box)] of the faces of photo `n` cut by `window` = (x0, y0, x1, y1), in fractions of the photo."""
    return [(b, box) for b, box in faces(n, profile) if is_cut(b, box, window, profile)]
