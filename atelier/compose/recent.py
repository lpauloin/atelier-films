"""A small memory of recent results, shared by the views of a film.

A view keeps nothing itself: what is slow to prepare (a graded crop, a carved wall) is asked from a `Recent`, which
keeps the last few results and forgets the oldest. A 4K render therefore fits in memory.

    Recent().get(key, make, size)   the value kept under `key`, made by make() the first time
    frozen(x)                       x made hashable (lists and dicts become tuples), to put it in a key
    SHARED                          the memory of the views whose look does not bring its own
"""


class Recent:
    """The last results, by key; `items` is the dictionary itself, oldest first."""

    def __init__(s):
        s.items = {}

    def get(s, key, make, size=10):
        """The value kept under `key` (now the most recent); otherwise make(), kept, and the oldest dropped beyond `size`."""
        M = s.items
        if key in M:
            M[key] = M.pop(key)
            return M[key]
        v = make()
        M[key] = v
        while len(M) > size:
            M.pop(next(iter(M)))
        return v


def frozen(x):
    """x as something hashable: a dict becomes its sorted items, a list or a tuple a tuple, the rest is left as it is."""
    if isinstance(x, dict):
        return tuple(sorted((k, frozen(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return tuple(frozen(v) for v in x)
    return x


SHARED = Recent()
