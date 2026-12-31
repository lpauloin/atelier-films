"""Try every shot in 4K before rendering: three frames per shot (entry transition, middle, end) and the list of errors.

    atelier shot_test [MODULE] [FROM-TO]
    atelier shot_test                    every shot of story.py
    atelier shot_test 0-12               the first twelve (shots 0 to 11)
    atelier shot_test voyage 40-60       shots 40 to 59 of voyage.py
    atelier --montage voyage shot_test

MODULE: name of the montage, without ".py" (by default the one of `atelier --montage`, else story).
FROM-TO: the shots to try, numbered from 0, the last one excluded (all by default).

Run it BEFORE any 4K render: an error found here (odd size, sequence missing at full size...) saves a render
stopped in the middle of the night. About 200 shots in a few minutes, in batches of twelve in three processes.
Writes no file. Prints the number of shots, the progress, then for each error: the number of the shot, the
second, the class of the view, the error and the last two lines of its traceback; finally "TRIAL DONE, N errors".

Exit code: 1 if there is at least one error, 0 otherwise.
"""

import functools
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

from atelier.checks import _common
from atelier.media import timeline

WIDTH, HEIGHT = 3840, 2160  # the size of the final film
BATCH = 12
WORKERS = 3  # a 4K frame and its layers are heavy in memory: no more
AFTER_START, BEFORE_END = 0.02, 0.3  # seconds after the shot comes in (in the middle of its transition), and before it goes out


def shot_range(text, count):
    """Turn "3-8" into (3, 8), limited to the number of shots; None gives (0, count)."""
    if text is None:
        return 0, count
    try:
        start, end = (int(x) for x in text.split("-"))
    except ValueError:
        raise SystemExit(f'shots to try: FROM-TO, for example 0-12, not "{text}"') from None
    end = min(end, count)
    if not 0 <= start < end:
        raise SystemExit(f"no shot from {start} to {end}: the montage has {count} shots, numbered 0 to {count - 1}")
    return start, end


def moments(shot):
    """Return the three seconds of the film where to try a shot: in its entry transition, at its middle, near its end."""
    return shot.t0 + AFTER_START, (shot.t0 + shot.t1) / 2, max(shot.t0, shot.t1 - BEFORE_END)


@functools.lru_cache(1)
def _montage(module):
    """Return the montage laid out, once per process."""
    return timeline.laid_out_montage(module, announce=False)


def try_batch(batch):
    """Return (number of shots tried, errors); batch = (montage, shot numbers).

    Runs in another process: it reloads the montage, and must stay at module level.
    """
    from atelier.core import montage

    module, numbers = batch
    film = _montage(module)
    errors = []
    for number in numbers:
        shot = film.shots[number]
        for second in moments(shot):
            try:
                frame = montage.frame(film.shots, film.duration, second, WIDTH, HEIGHT)
                assert frame.shape == (HEIGHT, WIDTH, 3), frame.shape
            except Exception as error:  # anything that would stop the render is collected
                errors.append((number, round(second, 2), _common.class_name(shot.view), repr(error), *traceback.format_exc().splitlines()[-3:-1]))
    return len(numbers), errors


def main(argv=None):
    parser = _common.argument_parser("shot_test", __doc__)
    parser.add_argument("module", nargs="?", help="name of the montage, without .py")
    parser.add_argument("shots", nargs="?", metavar="FROM-TO", help="shots to try, for example 0-12")
    options = parser.parse_args(argv)
    if options.shots is None and options.module and options.module.replace("-", "").isdigit():
        options.module, options.shots = None, options.module  # `atelier shot_test 0-12`: the range alone
    module = timeline.montage_name(options.module)
    count = len(timeline.laid_out_montage(module).shots)
    start, end = shot_range(options.shots, count)
    began, done, errors = time.time(), 0, 0
    print(end - start, "shots", flush=True)
    batches = [(module, list(range(first, min(end, first + BATCH)))) for first in range(start, end, BATCH)]
    with ProcessPoolExecutor(WORKERS) as workers:
        for tried, found in workers.map(try_batch, batches):
            done += tried
            errors += len(found)
            print(f"{done}/{end - start} {time.time() - began:.0f} s", *found, sep="\n", flush=True)
    print("TRIAL DONE,", errors, "errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
