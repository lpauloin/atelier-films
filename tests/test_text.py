"""The shared lettering modules: capitals, plates, held labels."""

from atelier.text import casing


def test_turkish_capitals_keep_the_dot():
    assert casing.turkish_upper("göreme ılıca") == "GÖREME ILICA"
    assert casing.turkish_upper("istanbul") == "İSTANBUL"
    assert casing.turkish_upper("Kapadokya") == "KAPADOKYA"
