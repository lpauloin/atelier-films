"""Run a heavy job without ever freezing the Mac: `atelier queue command…`

Shared by every film and every terminal window. Two queues:

- "gpu" (Blender, cutouts, anything that loads the graphics card): ONE job at a time, always;
- "cpu" (montage, ffmpeg, contact sheets): two at a time.

The queue is guessed from the command, or forced with `ATELIER_QUEUE`. Turns are fair: first a film
that has nothing running, then the oldest arrival. Jobs run at low priority.

Watchdog: every 3 s, `probe` (swift/probe.swift) measures the response time of the screen and of the
graphics card, and `memory_pressure` the free memory. Too slow, or memory almost full: nothing starts,
and the most recent job is stopped cleanly (exit code 75, measurements in the log). After a code 75:
lighten the scene before running it again.

NEVER pause (SIGSTOP) a job on the graphics card, and never run two: that is what froze a Mac twice
in a row.

Settings (environment variables): ATELIER_QUEUE (gpu | cpu), ATELIER_FILM (name used for fair turns),
ATELIER_THRESHOLD (threshold in ms, 1500; setting it also disables the wait at start), ATELIER_REGISTRY
and ATELIER_LOG (shared registry and log files, in /tmp by default).

Sharing the queue with another program. The registry is a JSON file, {"waiting": [job…], "running": [job…]}
with job = [arrival time, process id, film, queue], rewritten under a file lock. A program that keeps the
same kind of registry under other words (another copy of this tool, say) shares the slots when this file
describes its registry: `registry_format.json` in the cache folder (~/Library/Caches/atelier), or the file
named by ATELIER_REGISTRY_FORMAT:

    {"file": "/tmp/its_registry.json", "waiting": "its word", "running": "its word",
     "queues": {"gpu": "its word", "cpu": "its word"}, "inside": "ITS_VARIABLE"}

Every key is optional. `inside` is the environment variable that program sets for the jobs it starts: it is
set and obeyed here too, so that a job of one queue never waits for a turn inside the other.
"""

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time

from atelier import paths

SLOTS = {"gpu": 1, "cpu": 2}


def registry_format(path=None):
    """The words of the registry file: ours, or those of the program the queue is shared with (see the top of the module)."""
    words = {"file": "/tmp/atelier_queue_registry.json", "waiting": "waiting", "running": "running", "queues": {"gpu": "gpu", "cpu": "cpu"}, "inside": None}
    path = path or os.environ.get("ATELIER_REGISTRY_FORMAT") or paths.CACHE + "/registry_format.json"
    if os.path.isfile(path):
        try:
            given = json.load(open(path, encoding="utf-8"))
        except ValueError as e:
            raise SystemExit(f"{path} is not a readable JSON file: {e}") from None
        words["queues"].update(given.pop("queues", {}))
        words.update({k: v for k, v in given.items() if k in words})
    return words


FORMAT = registry_format()
REGISTRY = os.environ.get("ATELIER_REGISTRY") or FORMAT["file"]
LOG = os.environ.get("ATELIER_LOG", "/tmp/atelier_watchdog.log")
THRESHOLD = float(os.environ.get("ATELIER_THRESHOLD", 1500))
STOPPED_BY_WATCHDOG = 75
_GPU = re.compile(r"blender|scenes\.py|prepare\.py|birefnet|cutout|matte|masks|torch|transitions", re.I)


def queue_of(command):
    """The queue of a command: "gpu" if it loads the graphics card, otherwise "cpu"."""
    forced = os.environ.get("ATELIER_QUEUE")
    if forced:
        return forced if forced in SLOTS else "cpu"
    return "gpu" if _GPU.search(command) else "cpu"


def film_of(folder, command):
    """The name used for fair turns: Wedding_A -> A, otherwise the current folder."""
    m = re.search(r"_([A-Z])(?:/|\b)", folder + " " + command)
    return os.environ.get("ATELIER_FILM") or (m[1] if m else os.path.basename(folder))


def step_back():
    """Lower the priority of the job, so that the machine stays usable; a job already at the lowest priority stays there."""
    try:
        os.nice(15)
    except OSError:
        pass


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def registry(action, path=None):
    """Read the registry under a lock, drop dead processes, apply `action(r)` and write it back."""
    with open(path or REGISTRY, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        try:
            r = json.loads(f.read() or "{}")
        except ValueError:
            r = {}
        ours = {word: queue for queue, word in FORMAT["queues"].items()}  # a job without a queue, or of an unknown one, counts as gpu
        r = {k: [x[:3] + [ours.get((x + [None])[3], "gpu")] for x in r.get(FORMAT[k], []) if alive(x[1])] for k in ("waiting", "running")}
        s = action(r)
        f.seek(0)
        f.truncate()
        f.write(json.dumps({FORMAT[k]: [x[:3] + [FORMAT["queues"].get(q, q) for q in (x + ["gpu"])[3:4]] for x in r[k]] for k in ("waiting", "running")}))
        f.flush()
        return s


def whose_turn(r, queue):
    """The process id allowed to start in this queue, or None if it is full or empty."""
    running = [x for x in r["running"] if x[3] == queue]
    waiting = sorted(x for x in r["waiting"] if x[3] == queue)
    if len(running) >= SLOTS[queue] or not waiting:
        return None
    busy_films = {x[2] for x in running}
    return next((x for x in waiting if x[2] not in busy_films), waiting[0])[1]


def probe():
    """The measuring program, compiled once into the cache; None if Swift is not available."""
    binary = paths.CACHE + "/probe"
    source = paths.SWIFT + "/probe.swift"
    if os.path.exists(binary) and (not os.path.exists(source) or os.path.getmtime(binary) >= os.path.getmtime(source)):
        return binary
    os.makedirs(paths.CACHE, exist_ok=True)
    try:
        subprocess.run(["xcrun", "swiftc", "-O", source, "-o", binary], check=True, capture_output=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return binary if os.path.exists(binary) else None
    return binary


def measure(binary):
    """-> (screen response in ms, graphics card response in ms, free memory in %); 9999 if the probe does not answer."""
    if binary is None:
        screen = gpu = 0.0
    else:
        try:
            r = subprocess.run([binary], capture_output=True, text=True, timeout=6).stdout.split()
            screen, gpu = float(r[0]), float(r[1])
        except (subprocess.TimeoutExpired, IndexError, ValueError, OSError):
            screen = gpu = 9999.0
    try:
        free = int(re.search(r"(\d+)%", subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=6).stdout)[1])
    except (subprocess.TimeoutExpired, TypeError, OSError):
        free = 100 if binary is None else 0
    return screen, gpu, free


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    if os.environ.get("ATELIER_INSIDE_QUEUE") or os.environ.get(
        FORMAT["inside"] or "ATELIER_INSIDE_QUEUE"
    ):  # already inside the queue: run directly, otherwise we would wait for ourselves
        os.execvp(argv[0], argv)
    me = os.getpid()
    command = " ".join(argv)
    queue = queue_of(command)
    film = film_of(os.getcwd(), command)
    binary = probe()
    if binary is None:
        print("reduced watchdog: probe.swift could not be compiled (Xcode missing?), only memory is watched", flush=True)

    def note(screen, gpu, free, word=""):
        with open(LOG, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {film} {queue} screen {screen:.0f} ms, graphics card {gpu:.0f} ms, free memory {free} %{word}\n")

    def take(r):
        if whose_turn(r, queue) != me:
            return False
        r["waiting"] = [x for x in r["waiting"] if x[1] != me]
        r["running"].append([time.time(), me, film, queue])
        return True

    registry(lambda r: r["waiting"].append([time.time(), me, film, queue]))
    said = False
    while True:
        if registry(lambda r: whose_turn(r, queue) == me):
            screen, gpu, free = measure(binary)
            if max(screen, gpu) < THRESHOLD / 2 and free >= 25 or "ATELIER_THRESHOLD" in os.environ:
                if registry(take):
                    break
            else:
                note(screen, gpu, free, " WAITING")
                time.sleep(4)
        if not said:
            print(f"queue '{queue}' is busy, waiting", flush=True)
            said = True
        time.sleep(1)

    env = dict(os.environ, ATELIER_INSIDE_QUEUE="1", **({FORMAT["inside"]: "1"} if FORMAT["inside"] else {}))
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(k, "5")
    try:
        p = subprocess.Popen(argv, env=env, start_new_session=True, preexec_fn=step_back)
    except OSError as e:
        registry(lambda r: r.update(running=[x for x in r["running"] if x[1] != me]))
        raise SystemExit(f"command not found: {argv[0]} ({e.strerror})") from None
    slow = 0
    stopped = ""

    def group(sig):
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda n, _: group(n))
    while p.poll() is None:
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            screen, gpu, free = measure(binary)
            bad = max(screen, gpu) > THRESHOLD or free < 12
            slow = slow + 1 if bad else 0
            note(screen, gpu, free, " SLOW" if bad else "")
            if slow >= 2 and not stopped and (slow >= 4 or registry(lambda r: max(r["running"])[1] == me)):
                stopped = f"screen {screen:.0f} ms, graphics card {gpu:.0f} ms, free memory {free} %"
                print("WATCHDOG: job stopped,", stopped, flush=True)
                group(signal.SIGTERM)
                try:
                    p.wait(15)
                except subprocess.TimeoutExpired:
                    group(signal.SIGKILL)
    code = p.returncode
    registry(lambda r: r.update(running=[x for x in r["running"] if x[1] != me]))
    sys.exit(STOPPED_BY_WATCHDOG if stopped else code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
