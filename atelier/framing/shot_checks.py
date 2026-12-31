"""Checks on a list of shots: runs of the same form, labels too close to a face or too brief.

They return facts, not sentences: the caller words its own alerts.
"""


def same_form_runs(L, form_of, limit=3):
    """Runs of more than `limit` consecutive shots of the same form: -> [(form, first shot of the run)], once per run."""
    R, run = [], []
    for p in L:
        f = form_of(p)
        if run and run[-1][0] == f:
            run.append((f, p))
        else:
            run = [(f, p)]
        if len(run) == limit + 1:
            R.append((f, run[0][1]))
    return R


def names_of(v):
    """The photos a view shows, from the attributes views use: n (one photo), ns (several), nr (a second one)."""
    return ([v.n] if isinstance(getattr(v, "n", None), str) else []) + list(getattr(v, "ns", [])) + ([v.nr] if hasattr(v, "nr") else [])


def label_faults(L, label_of, box_of, windows_of, faces_of, W=1280, H=720, margin=40, shortest=3.0):
    """What is wrong with the labels held over the shots L, in a W x H frame.

    label_of(shot)      None, or (label, the shots that hold it): a label is whatever the caller draws
    box_of(label)       its rectangle (x0, y0, x1, y1) in pixels
    windows_of(shot)    the windows of the photo the shot shows (x0, y0, x1, y1 in fractions of the photo) at a few moments,
                        or None when the shot cannot say
    faces_of(shot)      the faces of its photo, (x0, y0, x1, y1) in fractions of the photo
    -> [("brief", label, shots, seconds)] for a label shown less than `shortest` seconds, and [("near", label, shot)] for
    each time a face comes within `margin` pixels of the label (a shot may be reported several times).
    """
    R, seen = [], set()
    for p in L:
        e = label_of(p)
        if not e:
            continue
        label, shots = e
        if id(shots) not in seen:
            seen.add(id(shots))
            seconds = shots[-1].t1 - shots[0].t0
            if seconds < shortest:
                R.append(("brief", label, shots, seconds))
        windows = windows_of(p)
        if windows is None:
            continue
        x0, y0, x1, y1 = box_of(label)
        for f in windows:
            for a0, b0, a1, b1 in faces_of(p):
                X0, Y0, X1, Y1 = [
                    (a0 - f[0]) / (f[2] - f[0]) * W,
                    (b0 - f[1]) / (f[3] - f[1]) * H,
                    (a1 - f[0]) / (f[2] - f[0]) * W,
                    (b1 - f[1]) / (f[3] - f[1]) * H,
                ]
                if X1 > x0 - margin and X0 < x1 + margin and Y1 > y0 - margin and Y0 < y1 + margin:
                    R.append(("near", label, p))
    return R
