"""fil_briques.py: style "the thread draws, the bricks build, the real photo arrives" (remarriage film). It brings together brique_b (bricks), fil_a (red thread) and temps_c (photos).
3D scenes: blender/bricks/ at the root of the repository. The full montage of that film (histoire_briques.py and scenes_briques.py) is a private example and is not published.
  Piece(name, i0, i1, debut, fin)     a 3D sequence stretched exactly over the duration of the shot, joined by a crossfade to a FullFrame or Print view
  TwoDates(duel, g, d)                the two-player game of brique_b.Duel with a glowing title on each side
  Speech(f, a, z, segs)                a speech heard in one go, in ONE SINGLE shot: the pictures change underneath, the sound never slips
  LockedScene(name, debut, ta)                a 3D scene that contains the video of the speech, locked on the second of the source
  mark_sound(p, …)                            marks a shot with a sound line; sound_lines(L) reads these lines back for atelier/son/voice.py"""

import os, cv2, numpy as np
from atelier.core import engine
from atelier.themes import bricks as B
from atelier.themes import thread as A
from atelier.themes.light_writing import D, LEAD, soft, nb, _word, _add, _soft_shade, WHITE
from atelier.views import over_a_view, sequence, speech

# names from before the translation, for montages that star-import this module


class Piece(sequence.StretchedSequence):
    """frames i0 to i1 of visuals/<name>/ stretched over the duration of the shot (never a frozen frame, whatever the tempo); v = imposed speed. In 4K, reads visuals/<name>_4k and stops if it is missing"""

    lead = LEAD


class TwoDates(over_a_view.SideCaptions):
    """the two-player game (brique_b.Duel, without its plates) with a glowing title on each side"""

    lead = LEAD
    light = WHITE

    def word(s, text, px):
        return _word(text, px)


class LockedScene(sequence.LockedSequence):
    """a 3D scene that contains the video of the speech, locked on the second of the source"""

    lead = LEAD


class Speech(speech.SpeechShot):
    """f = file from originals/, from a to z (seconds of the source). segs = [(instant since a, view)]; view: None = the picture of the speech; a number = another second of the same file (cutaway shot); (scene, start) = 3D scene that contains the video; otherwise a photo (FullFrame view, Print…).
    thread = True: the red thread vibrates with the voice. Change picture every 2 to 5 s, come back to the face at least half of the time"""

    lead = LEAD

    def clip(s, f, start, duration):
        return A.Film(f, start, duration)

    def scene(s, name, start, source_second):
        return LockedScene(name, start, source_second)

    def voice(s, view, f, source_second, speech_):
        return A.Voice(view, f, source_second, speech_)


mark_sound = speech.mark_sound


sound_lines = speech.sound_lines
