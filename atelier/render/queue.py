"""Run a heavy job without ever freezing the Mac: `atelier queue command…`

Shared by every film and every terminal window. Two queues:

- "gpu" (Blender, cutouts, anything that loads the graphics card): ONE job at a time, always;
- "cpu" (montage, ffmpeg, contact sheets): two at a time.

The queue is guessed from the command, or forced with `ATELIER_QUEUE`. Turns are fair: first a film
that has nothing running, then the oldest arrival. Jobs run at low priority.

Watchdog: every 3 s, `probe` (swift/sonde.swift) measures the response time of the screen and of the
graphics card, and `memory_pressure` the free memory. Too slow, or memory almost full: nothing starts,
and the most recent job is stopped cleanly (exit code 75, measurements in the log). After a code 75:
lighten the scene before running it again.

NEVER pause (SIGSTOP) a job on the graphics card, and never run two: that is what froze a Mac twice
in a row.

Settings (environment variables): ATELIER_QUEUE (gpu | cpu), ATELIER_FILM (name used for fair turns),
ATELIER_SEUIL (threshold in ms, 1500; setting it also disables the wait at start), ATELIER_REGISTRE
and ATELIER_JOURNAL (shared registry and log files, in /tmp by default).

The registry file keeps its original French keys ("attente" = waiting, "cours" = running) and queue
names ("carte" = gpu, "calcul" = cpu): an older copy of Atelier may share it on the same machine.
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

SLOTS = {"carte": 1, "calcul": 2}
QUEUE_NAMES = {"gpu": "carte", "cpu": "calcul", "carte": "carte", "calcul": "calcul"}
REGISTRY = os.environ.get("ATELIER_REGISTRE", "/tmp/atelier_seul_registre.json")
LOG = os.environ.get("ATELIER_JOURNAL", "/tmp/atelier_garde.log")
THRESHOLD = float(os.environ.get("ATELIER_SEUIL", 1500))
STOPPED_BY_WATCHDOG = 75
_GPU = re.compile(r"blender|scenes\.py|prepare\.py|birefnet|detourer|cutout|masques|torch|passages|transitions", re.I)


def queue_of(command):
    """The queue of a command: "carte" (gpu) if it loads the graphics card, otherwise "calcul" (cpu)."""
    forced = os.environ.get("ATELIER_QUEUE") or os.environ.get("ATELIER_FILE")
    if forced:
        return QUEUE_NAMES.get(forced, "calcul")
    return "carte" if _GPU.search(command) else "calcul"


def film_of(folder, command):
    """The name used for fair turns: Wedding_A -> A, otherwise the current folder."""
    m = re.search(r"_([A-Z])(?:/|\b)", folder + " " + command)
    return os.environ.get("ATELIER_FILM") or (m[1] if m else os.path.basename(folder))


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
        r = {k: [(x + ["carte"])[:4] for x in r.get(k, []) if alive(x[1])] for k in ("attente", "cours")}
        s = action(r)
        f.seek(0)
        f.truncate()
        f.write(json.dumps(r))
        f.flush()
        return s


def whose_turn(r, queue):
    """The process id allowed to start in this queue, or None if it is full or empty."""
    running = [x for x in r["cours"] if x[3] == queue]
    waiting = sorted(x for x in r["attente"] if x[3] == queue)
    if len(running) >= SLOTS[queue] or not waiting:
        return None
    busy_films = {x[2] for x in running}
    return next((x for x in waiting if x[2] not in busy_films), waiting[0])[1]


def probe():
    """The measuring program, compiled once into the cache; None if Swift is not available."""
    binary = paths.CACHE + "/sonde"
    source = paths.SWIFT + "/sonde.swift"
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
    if os.environ.get("ATELIER_DEDANS"):  # already inside the queue: run directly, otherwise we would wait for ourselves
        os.execvp(argv[0], argv)
    me = os.getpid()
    command = " ".join(argv)
    queue = queue_of(command)
    film = film_of(os.getcwd(), command)
    binary = probe()
    if binary is None:
        print("reduced watchdog: sonde.swift could not be compiled (Xcode missing?), only memory is watched", flush=True)

    def note(screen, gpu, free, word=""):
        with open(LOG, "a") as f:
            f.write(
                f"{time.strftime('%H:%M:%S')} {film} {'gpu' if queue == 'carte' else 'cpu'} screen {screen:.0f} ms, graphics card {gpu:.0f} ms, free memory {free} %{word}\n"
            )

    def take(r):
        if whose_turn(r, queue) != me:
            return False
        r["attente"] = [x for x in r["attente"] if x[1] != me]
        r["cours"].append([time.time(), me, film, queue])
        return True

    registry(lambda r: r["attente"].append([time.time(), me, film, queue]))
    said = False
    while True:
        if registry(lambda r: whose_turn(r, queue) == me):
            screen, gpu, free = measure(binary)
            if max(screen, gpu) < THRESHOLD / 2 and free >= 25 or "ATELIER_SEUIL" in os.environ:
                if registry(take):
                    break
            else:
                note(screen, gpu, free, " WAITING")
                time.sleep(4)
        if not said:
            print(f"queue '{'gpu' if queue == 'carte' else 'cpu'}' is busy, waiting", flush=True)
            said = True
        time.sleep(1)

    env = dict(os.environ, ATELIER_DEDANS="1")
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(k, "5")
    try:
        p = subprocess.Popen(argv, env=env, start_new_session=True, preexec_fn=lambda: os.nice(15))
    except OSError as e:
        registry(lambda r: r.update(cours=[x for x in r["cours"] if x[1] != me]))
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
            if slow >= 2 and not stopped and (slow >= 4 or registry(lambda r: max(r["cours"])[1] == me)):
                stopped = f"screen {screen:.0f} ms, graphics card {gpu:.0f} ms, free memory {free} %"
                print("WATCHDOG: job stopped,", stopped, flush=True)
                group(signal.SIGTERM)
                try:
                    p.wait(15)
                except subprocess.TimeoutExpired:
                    group(signal.SIGKILL)
    code = p.returncode
    registry(lambda r: r.update(cours=[x for x in r["cours"] if x[1] != me]))
    sys.exit(STOPPED_BY_WATCHDOG if stopped else code if code >= 0 else 128 - code)


# French names from before the translation
PLACES, REGISTRE, JOURNAL, SEUIL, CODE_COUPE = SLOTS, REGISTRY, LOG, THRESHOLD, STOPPED_BY_WATCHDOG
file_de, film_de, vivant, registre, a_qui_le_tour, sonde, mesure = queue_of, film_of, alive, registry, whose_turn, probe, measure

if __name__ == "__main__":
    main()
