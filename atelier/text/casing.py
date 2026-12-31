"""Capitals that follow the rules of a language, and other alphabets.

turkish_upper(text)   Turkish capitals: the dotted i keeps its dot, the dotless ı loses nothing
runes(text)           the text in Elder Futhark runes
"""

import unicodedata


def turkish_upper(x):
    """Turkish capitals: i -> İ (with its dot), ı -> I."""
    return x.replace("i", "İ").replace("ı", "I").upper()


FUTHARK = dict(zip("abcdefghijklmnopqrstuvwxyz", "ᚨᛒᚲᛞᛖᚠᚷᚺᛁᛃᚲᛚᛗᚾᛟᛈᚲᚱᛊᛏᚢᚹᚹᛉᛁᛉ"))


def runes(s):
    """Letter-by-letter transliteration into Elder Futhark: accents dropped, words separated by a dot, anything else left out."""
    s = "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")
    return "".join(FUTHARK.get(c, " ᛫ " if c == " " else "") for c in s)
