"""The name a view class goes by in cache keys and in the checking tools: `class_key(Slide)` is "Slide"."""


def class_key(obj):
    """The name a class goes by in cache keys and in the checking tools: the name of the class (`obj` is a class or one of its objects); a subclass goes by its own name."""
    cls = obj if isinstance(obj, type) else type(obj)
    return cls.__name__
