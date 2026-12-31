"""The name a view class goes by in cache keys and in the checking tools.

Classes were renamed from French to English; the files already cached and the comparisons already made bear the
former names. `class_key(Slide)` is therefore still "Glisse".
"""


def class_key(obj):
    """The name a class goes by in cache keys and in the checking tools: its own `nom_cle` if it has one, otherwise its name.

    A class renamed to English keeps its former name there (`Slide.nom_cle = "Glisse"`): the files cached under that
    name are found again, and a comparison with the old name still holds. Only the attribute set on the class itself
    counts: a subclass goes by its own name.
    """
    cls = obj if isinstance(obj, type) else type(obj)
    return cls.__dict__.get("nom_cle") or cls.__name__
