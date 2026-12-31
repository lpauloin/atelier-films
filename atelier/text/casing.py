"""Capitals that follow the rules of a language.

turkish_upper(text)   Turkish capitals: the dotted i keeps its dot, the dotless ı loses nothing
"""


def turkish_upper(x):
    """Turkish capitals: i -> İ (with its dot), ı -> I."""
    return x.replace("i", "İ").replace("ı", "I").upper()
