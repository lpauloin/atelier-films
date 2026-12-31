"""The end of the chain: the queue and watchdog (queue), the final render (final) and the patch of a few segments (patch).

The queue is tested through what it does (who may start, exit codes), with its own registry file and a fake probe:
no real measure of the screen or of the graphics card. The final render is run small (640 x 360) on the demo film,
with a copy of the montage tests/montages/tour_dark_epic.py that the tests are free to change.
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = "640x360"
NAME = "render trial"  # name of the films written by these tests
MONTAGE = "render_trial"
SHORT_MONTAGE = "short_trial"

video = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg is not installed")


# ---------- the queue and its watchdog (atelier/render/queue.py)


@pytest.fixture
def queue(monkeypatch):
    """the queue module, with no queue or film forced by the environment"""
    for variable in ("ATELIER_QUEUE", "ATELIER_FILM"):
        monkeypatch.delenv(variable, raising=False)
    from atelier.render import queue

    return queue


@pytest.fixture
def queues(queue):
    """(queue of what loads the graphics card, queue of the other heavy jobs)"""
    gpu, cpu = queue.queue_of("blender -b scene.blend -P scenes.py"), queue.queue_of("ffmpeg -i a.mp4 b.mp4")
    assert gpu != cpu
    return gpu, cpu


@pytest.fixture
def registry(queue, tmp_path):
    """an empty registry file and the names of its two lists: (file, waiting, running)"""
    file = str(tmp_path / "registry.json")
    waiting, running = queue.registry(lambda r: list(r), file)
    return file, waiting, running


@pytest.fixture
def launch(env, tmp_path):
    """runs `python -m atelier.render.queue …` with its own registry and log, a fake probe that always answers at once, and no wait for a quiet machine"""
    cache = tmp_path / "cache"
    cache.mkdir()
    probe = cache / "probe"
    probe.write_text("#!/bin/sh\necho 1 1\n")
    probe.chmod(0o755)
    own = dict(
        env, ATELIER_REGISTRY=str(tmp_path / "registry.json"), ATELIER_LOG=str(tmp_path / "watchdog.log"), ATELIER_CACHE=str(cache), ATELIER_THRESHOLD="100000"
    )
    for k in ("ATELIER_QUEUE", "ATELIER_FILM", "ATELIER_INSIDE_QUEUE"):
        own.pop(k, None)

    def run(*command, start=False):
        full = [sys.executable, "-m", "atelier.render.queue", *command]
        if start:
            return subprocess.Popen(full, env=own, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return subprocess.run(full, env=own, cwd=tmp_path, capture_output=True, text=True, timeout=120)

    run.registry = own["ATELIER_REGISTRY"]
    run.env = own
    return run


def entries(file):
    """every entry of a registry file, waiting or running"""
    return [x for group in json.load(open(file)).values() for x in group]


def test_registry_can_take_the_words_of_another_program(env, tmp_path):
    """registry_format.json: the registry is read and written with the words of the program the queue is shared with"""
    words = {"file": str(tmp_path / "theirs.json"), "waiting": "W", "running": "R", "queues": {"gpu": "card", "cpu": "sums"}, "inside": "THEIR_QUEUE"}
    (tmp_path / "format.json").write_text(json.dumps(words))
    (tmp_path / "theirs.json").write_text(
        json.dumps({"W": [[5.0, os.getpid(), "their film", "card"], [6.0, os.getpid(), "old job"]], "R": [[1.0, os.getpid(), "x", "sums"]]})
    )
    code = (
        "import json, os; from atelier.render import queue as q\n"
        "print(json.dumps([q.REGISTRY, q.registry(lambda r: json.loads(json.dumps(r))), q.FORMAT['inside']]))\n"
        "q.registry(lambda r: r['waiting'].append([7.0, os.getppid(), 'mine', 'cpu']))"
    )
    own = {k: v for k, v in env.items() if k != "ATELIER_REGISTRY"} | {"ATELIER_REGISTRY_FORMAT": str(tmp_path / "format.json")}
    r = subprocess.run([sys.executable, "-c", code], env=own, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    file, seen, inside = json.loads(r.stdout)
    assert file == words["file"] and inside == "THEIR_QUEUE"
    assert [x[2:] for x in seen["waiting"]] == [["their film", "gpu"], ["old job", "gpu"]], (
        "their queue names are read as ours; a job without a queue counts as gpu"
    )
    assert [x[2:] for x in seen["running"]] == [["x", "cpu"]]
    written = json.loads((tmp_path / "theirs.json").read_text())
    assert sorted(written) == ["R", "W"] and [x[3] for x in written["W"]] == ["card", "card", "sums"], "and written back with their words"


def test_a_job_started_by_the_other_program_does_not_wait_again(launch, tmp_path):
    (tmp_path / "format.json").write_text(json.dumps({"inside": "THEIR_QUEUE"}))
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "atelier.render.queue",
            sys.executable,
            "-c",
            "import os; print(os.environ.get('ATELIER_INSIDE_QUEUE'), os.environ.get('THEIR_QUEUE'))",
        ],
        env=launch.env | {"ATELIER_REGISTRY_FORMAT": str(tmp_path / "format.json")},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.stdout.split() == ["1", "1"], "a job of this queue carries both marks"
    assert not os.path.exists(launch.registry) or not entries(launch.registry)
    r = subprocess.run(
        [sys.executable, "-m", "atelier.render.queue", sys.executable, "-c", "print('ran')"],
        env=launch.env | {"ATELIER_REGISTRY_FORMAT": str(tmp_path / "format.json"), "THEIR_QUEUE": "1", "ATELIER_REGISTRY": str(tmp_path / "untouched.json")},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.stdout.split() == ["ran"] and not os.path.exists(tmp_path / "untouched.json"), "inside their queue: run at once, no registry"


def test_queue_is_chosen_from_the_command(queue, queues):
    gpu, cpu = queues
    assert queue.queue_of(f"{sys.executable} -m atelier.sorting.birefnet photo.jpg") == gpu
    assert queue.queue_of("blender --background") == gpu
    assert queue.queue_of(f"{sys.executable} -m atelier.core.montage --preview") == cpu


def test_film_name_for_the_fair_turn(queue):
    assert queue.film_of("/films/Mariage_A", "python -m atelier.core.montage") == "A", "a trial folder NAME_A counts as film A"
    assert queue.film_of("/films/Vietnam", "ffmpeg -i a b") == "Vietnam"


def test_turn_is_fair_between_two_films(queue, queues, registry):
    gpu, cpu = queues
    _, waiting, running = registry
    r = {waiting: [[1.0, 101, "A", cpu], [2.0, 102, "A", cpu], [3.0, 103, "B", cpu]], running: []}
    assert queue.whose_turn(r, cpu) == 101, "nothing running: the oldest starts"
    r[running] = [[0.5, 100, "A", cpu]]
    assert queue.whose_turn(r, cpu) == 103, "film A already has a job running: film B goes first"
    r[waiting] = r[waiting][:2]
    assert queue.whose_turn(r, cpu) == 101, "only film A is waiting: it takes the free place"
    assert queue.whose_turn({waiting: [], running: []}, cpu) is None


def test_one_place_on_the_gpu_queue_two_on_the_other(queue, queues, registry):
    gpu, cpu = queues
    _, waiting, running = registry
    wait = [[5.0, 201, "A", gpu], [6.0, 202, "B", cpu]]
    assert queue.whose_turn({waiting: wait, running: []}, gpu) == 201
    assert queue.whose_turn({waiting: wait, running: [[1.0, 200, "C", gpu]]}, gpu) is None, "a single job at a time on the graphics card"
    assert queue.whose_turn({waiting: wait, running: [[1.0, 200, "C", gpu]]}, cpu) == 202, "a second place on the other queue"
    assert queue.whose_turn({waiting: wait, running: [[1.0, 200, "C", cpu], [2.0, 203, "D", cpu]]}, cpu) is None, "and no third one"
    assert queue.whose_turn({waiting: wait, running: [[1.0, 200, "C", cpu], [2.0, 203, "D", cpu]]}, gpu) == 201, "each queue has its own places"


def test_registry_forgets_dead_processes(queue, queues, registry):
    gpu, cpu = queues
    file, waiting, running = registry
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    me = os.getpid()
    assert (
        queue.registry(lambda r: r[waiting].extend([[1.0, me, "A", cpu], [2.0, dead.pid, "B", cpu]]) or "result of the action", file) == "result of the action"
    )
    assert queue.registry(lambda r: [x[1] for x in r[waiting]], file) == [me], "only the living process is left"
    assert [x[1] for x in entries(file)] == [me], "and the file was written again"
    queue.registry(lambda r: r.update({waiting: [], running: [[3.0, me, "A"]]}), file)
    assert queue.registry(lambda r: r[running], file) == [[3.0, me, "A", gpu]], "an entry from before the two queues is on the graphics card queue"
    open(file, "w").write("not json")
    assert queue.registry(lambda r: (r[waiting], r[running]), file) == ([], []), "an unreadable registry is an empty registry"


def test_queue_returns_the_exit_code_of_the_command(launch):
    r = launch(sys.executable, "-c", "import sys; print('hello'); sys.exit(7)")
    assert r.returncode == 7 and "hello" in r.stdout
    assert entries(launch.registry) == [], "the place is given back"
    assert launch(sys.executable, "-c", "pass").returncode == 0


def test_queue_command_not_found(launch):
    r = launch("no_such_command_of_the_atelier", "--now")
    assert r.returncode != 0
    assert r.stderr.strip() and "Traceback" not in r.stderr, "a message, not a stack trace"
    assert "no_such_command_of_the_atelier" in r.stderr
    assert entries(launch.registry) == [], "the place is given back"


def test_queue_without_a_command_explains_itself(launch):
    r = launch()
    assert r.returncode != 0 and len(r.stderr) > 200 and "Traceback" not in r.stderr


def test_queue_inside_queue_does_not_wait_for_itself(launch, queue):
    """a queued job that queues another one (blender started by a tool) runs it at once, even on the single-place queue"""
    marker = "blender"  # this word alone sends both commands to the graphics card queue
    inner = [sys.executable, "-m", "atelier.render.queue", sys.executable, "-c", "print('inside')", marker]
    r = launch(*inner, marker)
    assert r.returncode == 0 and "inside" in r.stdout, r.stderr[-800:]


def test_queue_waits_while_the_gpu_queue_is_busy(launch, queue, queues, tmp_path):
    gpu, _ = queues
    done = tmp_path / "done.txt"
    command = [sys.executable, "-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('ok')", str(done), "blender"]
    assert queue.queue_of(" ".join(command)) == gpu
    waiting, running = queue.registry(lambda r: list(r), launch.registry)
    queue.registry(lambda r: r[running].append([time.time(), os.getpid(), "another film", gpu]), launch.registry)
    p = launch(*command, start=True)
    try:
        time.sleep(2.5)
        assert p.poll() is None and not done.exists(), "the place is taken: the command must wait"
        assert [x[1] for x in queue.registry(lambda r: r[waiting], launch.registry)] == [p.pid], "it is registered as waiting"
        queue.registry(lambda r: r[running].clear(), launch.registry)
        assert p.wait(30) == 0 and done.read_text() == "ok", "the place is free: the command runs"
    finally:
        if p.poll() is None:
            p.kill()
        p.communicate()


# ---------- the final render: pure functions


def package_state():
    """a digest of every module of the atelier package"""
    from atelier import paths

    h = hashlib.md5()
    for f in sorted(glob.glob(paths.A + "/**/*.py", recursive=True)):
        with open(f, "rb") as content:
            h.update(content.read())
    return h.hexdigest()


def package_watch():
    """returns a function that skips the test if a module of the atelier was edited since this call

    The fingerprint of a render follows every module of the package: a test that expects segments to be kept cannot
    tell anything while someone is editing the package.
    """
    before = package_state()

    def check():
        if package_state() != before:
            pytest.skip("the atelier package was edited while the test ran: its fingerprint changed, as it should")

    return check


@pytest.fixture(scope="module")
def final(film):
    from atelier.render import final

    return final


def test_sizes_and_names(final, film):
    assert final.size("3840x2160") == (3840, 2160) and final.size("1280×720") == (1280, 720)
    with pytest.raises(argparse.ArgumentTypeError, match="WIDTHxHEIGHT"):
        final.size("large")
    with pytest.raises(SystemExit, match="even"):
        final.size("641x360")
    assert [final.size_name(*s) for s in ((3840, 2160), (1920, 1080), (640, 360), (1280, 544))] == ["4K", "1080p", "360p", "1280x544"]
    assert final.segments_folder() == film + "/work/seg4k" and final.w == film + "/work/seg4k", "the 4K folder keeps its name: an old render can be resumed"
    assert final.segments_folder(640, 360) == film + "/work/seg360p", "another size never mixes with the 4K segments"
    assert final.film_file("Mon film") == film + "/Mon film - 4K.mp4" and final.film_file("Mon film", 1920, 1080) == film + "/Mon film - 1080p.mp4"
    assert final.bitrate(3840, 2160) == "55M" and final.bitrate(1920, 1080) == "14M" and final.bitrate(640, 360) == "4M"


def test_plan_of_segments(final):
    plan = final.segments(629, 640, 360, "story", "/film/work/seg360p")
    assert [(s[0], s[1], s[2]) for s in plan] == [(0, 0, 120), (1, 120, 240), (2, 240, 360), (3, 360, 480), (4, 480, 600), (5, 600, 629)]
    assert plan[0] == (0, 0, 120, 640, 360, "story", None, "4M", "/film/work/seg360p/f000.mp4"), "the tuple montage.segment expects"
    assert plan[5][8].endswith("/f005.mp4")
    assert [s[2] - s[1] for s in final.segments(629, 640, 360, "story", "/x", 300)] == [300, 300, 29]
    assert final.segments(240, 640, 360, "story", "/x")[-1][:3] == (1, 120, 240), "no empty segment at the end"


def test_fingerprint_follows_code_and_visuals(final, film):
    untouched = package_watch()
    before = final.fingerprint("story")
    assert len(before) == 32 and before == final.fingerprint("story")
    code, visual = film + "/fingerprint_trial.py", film + "/visuals/fingerprint_trial.png"
    try:
        open(code, "w").write("X = 1\n")
        with_code = final.fingerprint("story")
        open(visual, "w").write("image")
        with_visual = final.fingerprint("story")
        assert len({before, with_code, with_visual}) == 3, "a new module of the film, then a new visual, each change the fingerprint"
        open(code, "w").write("X = 2\n")
        assert final.fingerprint("story") != with_visual, "the content of the code counts, not only its name"
    finally:
        for f in (code, visual):
            if os.path.exists(f):
                os.remove(f)
    again = final.fingerprint("story")
    untouched()
    assert again == before, "same files again: same fingerprint"
    package = [f for f in final.code_files("story") if f.endswith("/atelier/core/engine.py") or f.endswith("/atelier/themes/dark_epic.py")]
    assert len(package) == 2 and film + "/story.py" in final.code_files("story"), "the whole package and the montage are covered"


@video
@pytest.mark.slow
def test_assemble_in_a_folder_with_a_quote(final, tmp_path):
    """the concat list of ffmpeg must survive a quote in the path of the film ("L'été")"""
    folder = tmp_path / "L'été 2024"
    folder.mkdir()
    parts = []
    for i, frames in enumerate((5, 7)):
        parts.append(str(folder / f"f{i:03d}.mp4"))
        make = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30", "-frames:v", str(frames), "-c:v", "mpeg4", parts[-1]]
        subprocess.run(make, check=True)
    assert final.concat_line("/a/L'été/f000.mp4") == "file '/a/L'\\''été/f000.mp4'\n"
    out = final.assemble(parts, str(folder), str(folder / "film.mp4"))
    assert final.frame_count(out) == 12 and final.frame_count(str(folder / "missing.mp4")) == 0


# ---------- the final render and the patch, small, on the demo film


def tool(module, *arguments, film, env):
    """runs a tool of atelier.render in the film folder"""
    return subprocess.run([sys.executable, "-m", f"atelier.render.{module}", *arguments], cwd=film, env=env, capture_output=True, text=True, timeout=600)


def streams(file):
    """{"video": {...}, "audio": {...}} of a film file, with the number of packets of each stream"""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=codec_type,width,height,nb_read_packets,duration", "-of", "json", file],
        capture_output=True,
        text=True,
    )
    return {s["codec_type"]: s for s in json.loads(r.stdout)["streams"]}


def write_montage(film, shots=None):
    """copies tests/montages/tour_dark_epic.py in the film as the montage of these tests, keeping only the first `shots` shots"""
    lines = open(HERE + "/montages/tour_dark_epic.py", encoding="utf-8").read().split("\n")
    where = [i for i, line in enumerate(lines) if line.strip().startswith("P(")]
    assert len(where) >= 6, "tour_dark_epic.py no longer has one shot per line: adapt write_montage"
    dropped = set(where[shots:]) if shots else set()
    with open(f"{film}/{MONTAGE}.py", "w", encoding="utf-8") as f:
        f.write("\n".join(line for i, line in enumerate(lines) if i not in dropped))


def segment_dates(film):
    """{segment file: date of last write} in the folder of the small render"""
    folder = film + "/work/seg360p"
    return {f: os.stat(f"{folder}/{f}").st_mtime_ns for f in sorted(os.listdir(folder)) if f.startswith("f") and f.endswith(".mp4")}


@pytest.fixture(scope="module")
def render(film, env):
    """the small render of the demo film, done once; returns a function that runs `final` again and returns the finished process

    `render.first` is the first run; `render.ensure()` renders again only if a test left the montage changed
    (`render.changed = True`) or if the package was edited since the last run. Both montages of these tests are written first: a new module in the film folder
    changes the fingerprint.
    """
    write_montage(film)
    with open(f"{film}/{SHORT_MONTAGE}.py", "w", encoding="utf-8") as f:
        f.write(
            'from atelier import project\nfrom atelier.core.montage import P, Chapter\nfrom atelier.core.engine import Photo\n\n\ndef film():\n    return [Chapter("short", "DEMO", 0, [P(Photo("DEMO_0001"), 2), P(Photo("DEMO_0002"), 2, "crossfade", 0.5)], end=0.5)]\n'
        )

    def run(*more):
        run.package = package_state()
        r = tool("final", NAME, MONTAGE, "--size", SMALL, *more, film=film, env=env)
        run.changed = r.returncode != 0
        return r

    def ensure():
        if run.changed or run.package != package_state():
            r = run()
            assert r.returncode == 0, r.stderr[-1500:]

    run.ensure = ensure
    run.first = run()
    yield run
    for f in (f"{film}/{MONTAGE}.py", f"{film}/{SHORT_MONTAGE}.py"):
        os.remove(f)
    for f in os.listdir(film):
        if f.startswith(("render trial", "short trial", "other trial")) and f.endswith(".mp4"):
            os.remove(f"{film}/{f}")
    for d in ("seg360p", "seg1152p", "seg"):
        shutil.rmtree(f"{film}/work/{d}", ignore_errors=True)


@video
@pytest.mark.slow
def test_final_writes_the_film(render, film):
    r = render.first
    assert r.returncode == 0, r.stderr[-1500:]
    s = streams(f"{film}/{NAME} - 360p.mp4")
    frames = int(s["video"]["nb_read_packets"])
    assert (s["video"]["width"], s["video"]["height"]) == (640, 360)
    assert abs(frames - 21 * 30) <= 2, "tour_dark_epic lasts 42 beats at 120 per minute: 21 seconds at 30 frames per second"
    assert f"{frames} frames expected" in r.stdout and f"{frames} in {NAME} - 360p.mp4" in r.stdout
    assert "audio" in s and abs(float(s["audio"]["duration"]) - frames / 30) < 0.3, "the sound track runs the length of the film"
    folder = film + "/work/seg360p"
    assert sorted(os.listdir(folder)) == ["f000.mp4", "f001.mp4", "f002.mp4", "f003.mp4", "f004.mp4", "f005.mp4", "fingerprint.txt", "l.txt", "sound.m4a"]
    assert len(open(folder + "/fingerprint.txt").read()) == 32
    assert not os.path.exists(f"{film}/{NAME} - 1080p.mp4") and "no 1080p copy" in r.stdout, "a film smaller than 1080p is not blown up"
    assert not os.path.exists(film + "/work/seg4k"), "a trial never touches the 4K segments"


@video
@pytest.mark.slow
def test_final_again_renders_nothing(render, film, run):
    """run through `atelier final`, as a user does: complete segments are kept"""
    untouched = package_watch()
    render.ensure()
    before = segment_dates(film)
    r = run("final", NAME, MONTAGE, "--size", SMALL)
    assert r.returncode == 0, r.stderr[-1500:]
    untouched()
    assert segment_dates(film) == before and len(before) == 6, "no segment was written again"
    assert "6 already done" in r.stdout


@video
@pytest.mark.slow
def test_final_renders_a_cut_segment_again(render, film):
    """a segment cut short (the render was interrupted) is the only one rendered again"""
    untouched = package_watch()
    render.ensure()
    before = segment_dates(film)
    with open(film + "/work/seg360p/f002.mp4", "r+b") as f:
        f.truncate(2000)
    r = render()
    untouched()
    assert r.returncode == 0 and "5 already done" in r.stdout, r.stderr[-1500:]
    after = segment_dates(film)
    assert [f for f in after if after[f] != before[f]] == ["f002.mp4"]
    assert int(streams(f"{film}/{NAME} - 360p.mp4")["video"]["nb_read_packets"]) in (629, 630)


@video
@pytest.mark.slow
def test_patch_renders_one_segment_and_updates_the_fingerprint(render, film, env):
    render.ensure()
    with open(f"{film}/{MONTAGE}.py", "a", encoding="utf-8") as f:
        f.write("\n# a small correction that changes no duration\n")
    before, old_print = segment_dates(film), open(film + "/work/seg360p/fingerprint.txt").read()
    os.remove(f"{film}/{NAME} - 360p.mp4")
    r = tool("patch", "1", "--name", NAME, "--montage", MONTAGE, "--size", SMALL, film=film, env=env)
    assert r.returncode == 0, r.stderr[-1500:]
    after = segment_dates(film)
    assert [f for f in after if after[f] != before[f]] == ["f001.mp4"], "only the segment asked for is rendered again"
    s = streams(f"{film}/{NAME} - 360p.mp4")
    assert int(s["video"]["nb_read_packets"]) in (629, 630) and "audio" in s, "the film is assembled again, with the sound already mixed"
    assert open(film + "/work/seg360p/fingerprint.txt").read() != old_print
    untouched = package_watch()
    r = render()
    untouched()
    assert r.returncode == 0 and segment_dates(film) == after and "6 already done" in r.stdout, "after a patch, final keeps every segment"


@video
@pytest.mark.slow
def test_patch_refuses_what_it_cannot_do(render, film, env):
    render.ensure()
    before = segment_dates(film)
    r = tool("patch", "6", "--name", NAME, "--montage", MONTAGE, "--size", SMALL, film=film, env=env)
    assert r.returncode == 1 and "segments 6 to 6" in r.stderr and "Traceback" not in r.stderr
    r = tool("patch", "1", "--name", NAME, "--montage", MONTAGE, film=film, env=env)
    assert r.returncode == 1 and "atelier final" in r.stderr and "Traceback" not in r.stderr, "no 4K render to patch: it says so"
    assert tool("patch", film=film, env=env).returncode == 2
    assert segment_dates(film) == before


@video
@pytest.mark.slow
def test_patch_preview(render, film, env, tmp_path):
    sheet = str(tmp_path / "preview.jpg")
    r = tool("patch", "--preview", "3", "9", sheet, "--montage", MONTAGE, film=film, env=env)
    assert r.returncode == 0, r.stderr[-1500:]
    assert cv2.imread(sheet).shape == (1080, 1920, 3), "nine images of 640 x 360"
    assert r.stdout.strip().endswith("atelier patch 0 2"), "seconds 3 to 9 are in segments 0 to 2"
    r = tool("patch", "--preview", "3", "900", sheet, "--montage", MONTAGE, film=film, env=env)
    assert r.returncode == 1 and "Traceback" not in r.stderr


OTHER_SEGMENTS = """
import os
from atelier import project
from atelier.core import montage
from atelier.render import final
os.makedirs(project.D + "/work/seg", exist_ok=True)
shots, sounds, length = montage.layout(montage.load("render_trial", None))
montage.prepare(shots, 640, 360, 2)
if __name__ == "__main__":
    final.render_segments(final.segments(round(length * montage.FPS), 640, 360, "render_trial", project.D + "/work/seg", 300))
"""


@video
@pytest.mark.slow
def test_patch_segments_kept_elsewhere(render, film, env):
    """segments of 300 frames in work/seg: another folder and another length than those of `atelier final`"""
    r = subprocess.run([sys.executable, "-c", OTHER_SEGMENTS], cwd=film, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    folder = film + "/work/seg"
    before = {f: os.stat(f"{folder}/{f}").st_mtime_ns for f in ("f000.mp4", "f001.mp4", "f002.mp4")}
    r = tool(
        "patch", "2", "--segments", "work/seg", "--segment-frames", "300", "--name", "other trial", "--montage", MONTAGE, "--size", SMALL, film=film, env=env
    )
    assert r.returncode == 0, r.stderr[-1500:]
    after = {f: os.stat(f"{folder}/{f}").st_mtime_ns for f in before}
    assert [f for f in after if after[f] != before[f]] == ["f002.mp4"], "600 frames in the first two segments, the rest in the third"
    s = streams(f"{film}/other trial - 360p.mp4")
    assert int(s["video"]["nb_read_packets"]) in (629, 630) and "audio" not in s, "no sound.m4a next to these segments: a silent film"
    assert not os.path.exists(folder + "/fingerprint.txt"), "no fingerprint is invented for segments that never had one"


@video
@pytest.mark.slow
def test_final_makes_the_1080p_copy(render, film, env):
    """a film larger than 1080p gets its reduced copy, unless --no-1080p"""
    untouched = package_watch()
    r = tool("final", "short trial", SHORT_MONTAGE, "--size", "2048x1152", film=film, env=env)
    assert r.returncode == 0, r.stderr[-1500:]
    large, copy = streams(f"{film}/short trial - 1152p.mp4"), streams(f"{film}/short trial - 1080p.mp4")
    assert (large["video"]["width"], large["video"]["height"]) == (2048, 1152) and (copy["video"]["width"], copy["video"]["height"]) == (1920, 1080)
    assert large["video"]["nb_read_packets"] == copy["video"]["nb_read_packets"] and abs(int(copy["video"]["nb_read_packets"]) - 60) <= 2
    assert "audio" in large and "audio" in copy
    os.remove(f"{film}/short trial - 1080p.mp4")
    r = tool("final", "short trial", SHORT_MONTAGE, "--width", "2048", "--no-1080p", film=film, env=env)
    untouched()
    assert r.returncode == 0 and "1 already done" in r.stdout and not os.path.exists(f"{film}/short trial - 1080p.mp4")


def test_final_refuses_what_it_cannot_do(film, env):
    r = tool("final", NAME, "no_such_montage", "--size", SMALL, film=film, env=env)
    assert r.returncode == 1 and "no_such_montage" in r.stderr and "Traceback" not in r.stderr
    assert tool("final", "--size", "large", film=film, env=env).returncode == 2
    r = tool("final", "--size", "641x360", film=film, env=env)
    assert r.returncode == 1 and "641x360" in r.stderr and "Traceback" not in r.stderr
    assert tool("final", "--size", SMALL, "--width", "640", film=film, env=env).returncode == 2, "--size or --width, not both"
    assert tool("final", "--help", film=film, env=env).stdout.startswith("usage: atelier final")


@video
@pytest.mark.slow
def test_final_new_montage_renders_everything_again(render, film):
    """the montage changes: the fingerprint no longer matches, old segments are deleted, the film is the new one"""
    render.ensure()
    before, old_print = segment_dates(film), open(film + "/work/seg360p/fingerprint.txt").read()
    write_montage(film, shots=3)
    try:
        r = render()
        assert r.returncode == 0, r.stderr[-1500:]
        after = segment_dates(film)
        assert sorted(after) == ["f000.mp4", "f001.mp4", "f002.mp4"], "the segments of the longer film are gone"
        assert all(after[f] != before[f] for f in after), "every segment was rendered again"
        assert open(film + "/work/seg360p/fingerprint.txt").read() != old_print
        frames = int(streams(f"{film}/{NAME} - 360p.mp4")["video"]["nb_read_packets"])
        assert abs(frames - 9 * 30) <= 2 and f"{frames} frames expected" in r.stdout, "three shots: 18 beats, 9 seconds"
        assert "0 already done" in r.stdout and "6 segments deleted" in r.stdout
    finally:
        write_montage(film)
        render.changed = True
