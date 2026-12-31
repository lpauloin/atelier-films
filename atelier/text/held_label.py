"""A label held over several consecutive shots (joined by cuts): the place name stays for the whole group.

`hold(plans, draw, rule)` gives every shot of the group a `dessus` that calls draw(o, elapsed, remaining), where the two
times are counted over the WHOLE group. Three looks count them in three ways that agree on paper and differ in the
last bits of a float (so a label could move by a pixel if they were swapped); each keeps its own rule:

    from_first_shot   from the start time of the shots: (t0 + t - T0, T1 - t0 - t)
    on_the_clock      from the time of the film: T = t0 + t, then (T - T0, T1 - T)
    summed_durations  from the durations of the shots before and after, and the time left that the engine gives
"""


def from_first_shot(plans, i, t, re):
    """(elapsed, remaining) over the group, t seconds into its shot i: from the start time of that shot."""
    p = plans[i]
    return p.t0 + t - plans[0].t0, plans[-1].t1 - p.t0 - t


def on_the_clock(plans, i, t, re):
    """(elapsed, remaining) over the group, t seconds into its shot i: from the time of the film."""
    T = plans[i].t0 + t
    return T - plans[0].t0, plans[-1].t1 - T


def summed_durations(plans, i, t, re):
    """(elapsed, remaining) over the group, t seconds into its shot i (re seconds before its end): durations of the other shots added."""
    return sum(q.t1 - q.t0 for q in plans[:i]) + t, re + sum(q.t1 - q.t0 for q in plans[i + 1 :])


def as_list(plans):
    """One shot or a list of shots -> a list of shots."""
    return plans if isinstance(plans, list) else [plans]


def hold(plans, draw, rule=from_first_shot, start=0.0, end=0.0, over=True):
    """Lays draw(o, elapsed, remaining) over every shot of the group `plans`; -> plans.

    rule     how the two times are counted (see the module)
    start    seconds of the group that pass before the label (subtracted from `elapsed`)
    end      seconds taken off the end (subtracted from `remaining`)
    over     True: the label is drawn over what the shot already had as `dessus`; False: it replaces it
    """
    for i, p in enumerate(plans):
        p.dessus = _layer(plans, i, draw, rule, start, end, p.dessus if over else None)
    return plans


def _layer(plans, i, draw, rule, start, end, before):
    def dessus(o, t, re):
        o = before(o, t, re) if before else o
        elapsed, remaining = rule(plans, i, t, re)
        return draw(o, elapsed - start, remaining - end)

    return dessus
