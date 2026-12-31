"""Extract from the videos the sounds to be heard in the film (speech, song, piano, ambience), clean them and place them on the montage.

    atelier voices               the sounds marked in the montage of the film (story.py)
    atelier voices draft         those of the montage draft.py (same as `atelier --montage draft voices`)

The sounds are those of the shots marked in the montage with `thread_bricks.mark_sound(shot, "what", "file.mov", start, duration)`:
nothing to copy by hand, everything follows the montage. The first word of "what" chooses the treatment
(the words are French, as in the montages):

    piano…      nearly untouched, -15 LUFS; the music is not lowered (set gain=-90 on the chapter to silence it)
    ambience…   soft, -24 LUFS; music lowered by 4 dB
    … vœux …    a voice (-15.5 LUFS), music not lowered: it is already low in the montage (gain=-14)
    other       a voice: denoised, brightened, compressed, -15.5 LUFS; music lowered by 14 dB

Writes `work/voices/NN.wav` (48 kHz stereo, one per sound, in film order) and `work/voices.json`, the list read by
`atelier mix film.mp4 output.mp4`:

    [{"sound": "work/voices/00.wav",  the cleaned sound
      "t": 62.4,                   the second of the film where it starts
      "ducking": 14,                dB taken off the music during this sound
      "what": "speech of …",       what is heard, as written in the montage
      "src": "file.mov",           the video of originals/ it comes from
      "a": 12.0, "d": 8.5}]        start and length in that video, in seconds (`atelier lipsync` uses them)
"""

import argparse
import json
import os
import sys

from atelier import project
from atelier.media import ffmpeg, lufs, timeline

VOICE = "highpass=f=85,pan=mono|c0=.5*c0+.5*c1,afftdn=nr=10:nf=-45:tn=1,equalizer=f=260:t=q:w=1.1:g=-2.5,equalizer=f=3200:t=q:w=1.2:g=3,deesser=i=.25,acompressor=threshold=-24dB:ratio=2.5:attack=8:release=180"
PIANO = "highpass=f=40,afftdn=nr=6:nf=-48:tn=1,equalizer=f=2600:t=q:w=1.4:g=-1.5,acompressor=threshold=-20dB:ratio=1.6:attack=25:release=300"
AMBIENCE = "highpass=f=70"


def treatment(what):
    """Return (ffmpeg filter, target loudness in LUFS, length of the final fade in s, dB taken off the music) from the first word of `what`."""
    piano, ambience = what.startswith("piano"), what.startswith("ambiance")
    f = PIANO if piano else AMBIENCE if ambience else VOICE
    target = -15 if piano else -24 if ambience else -15.5
    fade = 0.35 if piano or ambience else 0.1
    return f, target, fade, 0 if piano or "vœux" in what else 4 if ambience else 14


def extract(i, p):
    """Extract and clean sound number i, described by `p` (one line of `thread_bricks.sound_lines`); return (its entry for voices.json, the loudness measured before leveling)."""
    D = project.D
    q = p["what"]
    f, target, fade, lowering = treatment(q)
    n = f"work/voices/{i:02d}.wav"
    src = ffmpeg.require_file(f"{D}/originals/{p['src']}", f'video of the sound "{q}"')
    e = ["-nostdin", "-hide_banner", "-ss", str(p["a"]), "-t", str(p["d"]), "-i", src, "-vn", "-ac", "2"]
    measured = lufs.measure(src, f'measuring "{q}" in {p["src"]}', p["a"], p["d"], filters=f, channels=2)
    if measured is None:
        raise SystemExit(f'no sound at {p["a"]} s in {p["src"]} ("{q}")')
    I = measured.integrated
    af = f"{f},volume={target - I:.2f}dB,alimiter=limit=0.89:level=0,afade=t=in:d=0.06,afade=t=out:st={p['d'] - fade:.3f}:d={fade}"
    ffmpeg.run(e + ["-v", "error", "-y", "-af", af, "-ar", "48000", "-ac", "2", f"{D}/{n}"], f'extracting "{q}"')
    print(f"{int(p['t'] // 60)}:{p['t'] % 60:05.2f} {q} {p['d']} s, {I:.1f} -> {target} LUFS", flush=True)
    return dict(sound=n, t=p["t"], ducking=lowering, what=q, src=p["src"], a=p["a"], d=p["d"]), I


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier voices", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("montage", nargs="?", help="the montage module, without .py (default: the film's own, story)")
    a = p.parse_args(argv)
    ffmpeg.require()
    L = timeline.laid_out_montage(a.montage, rhythm_first=True).shots
    from atelier.themes import thread_bricks  # a style: imported only when it is used

    D = project.D
    os.makedirs(D + "/work/voices", exist_ok=True)
    V = [extract(i, x)[0] for i, x in enumerate(thread_bricks.sound_lines(L))]
    with open(D + "/work/voices.json", "w") as f:
        json.dump(V, f, ensure_ascii=False, indent=1)
    print(len(V), "sounds -> work/voices.json")
    if not V:
        print('  (no shot of the montage is marked with thread_bricks.mark_sound(shot, "what", "file.mov", start, duration))')
    return 0


if __name__ == "__main__":
    sys.exit(main())
