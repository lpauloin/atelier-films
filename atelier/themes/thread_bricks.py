"""fil_briques.py: style "the thread draws, the bricks build, the real photo arrives" (remarriage film). It brings together brique_b (bricks), fil_a (red thread) and temps_c (photos).
3D scenes: blender/bricks/ at the root of the repository. The full montage of that film (histoire_briques.py and scenes_briques.py) is a private example and is not published.
  Morceau(nom, i0, i1, debut, fin)     a 3D sequence stretched exactly over the duration of the shot, joined by a crossfade to a Plein or Tirage view
  DeuxDates(duel, g, d)                the two-player game of brique_b.Duel with a glowing title on each side
  Parole(f, a, z, segs)                a speech heard in one go, in ONE SINGLE shot: the pictures change underneath, the sound never slips
  Calee(nom, debut, ta)                a 3D scene that contains the video of the speech, locked on the second of the source
  son(p, …)                            marks a shot with a sound line; paroles(L) reads these lines back for atelier/son/voix.py"""

import os, cv2, numpy as np
from atelier.core import engine
from atelier.themes import bricks as B
from atelier.themes import thread as A
from atelier.themes.light_writing import D, AVANT, doux, nb, _mot, _add, _ombre, BLANC
from atelier.views import over_a_view, sequence, speech

# names from before the translation, for montages that star-import this module
moteur = engine


class Morceau(sequence.StretchedSequence):
    """frames i0 to i1 of visuels/<nom>/ stretched over the duration of the shot (never a frozen frame, whatever the tempo); v = imposed speed. In 4K, reads visuels/<nom>_4k and stops if it is missing"""

    lead = AVANT


class DeuxDates(over_a_view.SideCaptions):
    """the two-player game (brique_b.Duel, without its plates) with a glowing title on each side"""

    lead = AVANT
    light = BLANC

    def word(s, text, px):
        return _mot(text, px)


class Calee(sequence.LockedSequence):
    """a 3D scene that contains the video of the speech, locked on the second of the source"""

    lead = AVANT


class Parole(speech.SpeechShot):
    """f = file from originaux/, from a to z (seconds of the source). segs = [(instant since a, view)]; view: None = the picture of the speech; a number = another second of the same file (cutaway shot); (scene, start) = 3D scene that contains the video; otherwise a photo (Plein view, Tirage…).
    fil = True: the red thread vibrates with the voice. Change picture every 2 to 5 s, come back to the face at least half of the time"""

    lead = AVANT

    def clip(s, f, start, duration):
        return A.Film(f, start, duration)

    def scene(s, name, start, source_second):
        return Calee(name, start, source_second)

    def voice(s, view, f, source_second, speech_):
        return A.Voix(view, f, source_second, speech_)


son = speech.mark_sound


paroles = speech.sound_lines
