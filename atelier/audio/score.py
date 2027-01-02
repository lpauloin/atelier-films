"""Lay the music over a film that is already cut: a table says which piece starts at which shot, the shots keep their length.

A montage is first cut on working pieces of music: each shot lasts a number of beats of its chapter. When the final
pieces arrive (other tempos, other moods), the cut should not move. `lay` re-chapters the film by a table: each row
starts a piece at a given shot, and every shot keeps its duration in seconds, rounded to the beats of its new piece.
What rounding leaves over is carried to the next shot, so the film does not drift.

    from atelier.audio import score

    MUSIC = [  # the shot where the piece starts, the piece, its entry bar, gain (dB), cross-fade with the piece before (s), fade-out (s)
        ("opening", "THEME", 0, 1.0, 0.0, 1.2),
        ("harbour", "CALM", 8, -5.5, 3.0, 1.2),
        ("P1010272", "ROAD", 12, 0.0, 2.5, 1.2),
    ]

    def film():
        chapters = [Chapter("draft 1", "WORK1", 0, […]), Chapter("draft 2", "WORK2", 4, […])]
        return score.lay(chapters, MUSIC)

    beat(music)                      seconds between two beats of a piece (from work/rhythm.json, `atelier rhythm`)
    label(shot)                      what a row of the table names: the `name` of the view of the shot (a sequence),
                                     else its `n` (a photo)
    lay(chapters, table, label=label, beat=beat)
                                     -> the new chapters, one per row, named after the row's shot; the shots are the
                                     same objects, their `beats` rewritten

Each row is (start, piece, bar, gain, cross-fade, fade-out), or a dict with the keys "start", "music", "bar", and
optionally "gain", "crossfade", "end", "name". The rows are in the order of the film and the first one names the first
shot; a row whose shot is not found stops the film with a message. To check the result, measure: `atelier loudness`
(perceived level of each chapter) and `atelier levels` (dips at the joins) — nobody listens during a computation.
"""


def beat(music):
    """Return the seconds between two beats of `music`, as the montage counts them."""
    from atelier.core import montage

    b = montage.R[music]["beats"]
    return (b[-1] - b[0]) / (len(b) - 1)


def label(shot):
    """Return the name a table row uses for `shot`: the `name` of its view, else its `n`."""
    return getattr(shot.view, "name", None) or getattr(shot.view, "n", None)


def _row(r):
    if isinstance(r, dict):
        return r["start"], r["music"], r["bar"], r.get("gain", 0.0), r.get("crossfade", 0.0), r.get("end", 1.2), r.get("name", r["start"])
    start, music, bar, gain, crossfade, end = r
    return start, music, bar, gain, crossfade, end, start


def lay(chapters, table, label=label, beat=beat):
    """Return the film re-chaptered by `table`: see the module docstring."""
    from atelier.core.montage import Chapter

    rows = [_row(r) for r in table]
    timed = [(p, p.beats * beat(c.music)) for c in chapters for p in c.shots]
    groups, i = [], 0
    for p, d in timed:
        if i < len(rows) and label(p) == rows[i][0]:
            groups.append([])
            i += 1
        if not groups:
            raise SystemExit(f"music table: the first row starts at {rows[0][0]!r}, but the film starts with {label(p)!r}")
        groups[-1].append((p, d))
    if i < len(rows):
        raise SystemExit(f"music table: no shot named {rows[i][0]!r} after {rows[i - 1][0]!r}")
    out = []
    for (start, music, bar, gain, crossfade, end, name), group in zip(rows, groups):
        q, rest = beat(music), 0.0
        for p, d in group:
            p.beats = max(1, round((d + rest) / q))
            rest = max(-0.3, min(0.3, d + rest - p.beats * q))  # what rounding left goes to the next shot
        out.append(Chapter(name, music, bar, [p for p, _ in group], end, gain=gain, crossfade=crossfade))
    return out
