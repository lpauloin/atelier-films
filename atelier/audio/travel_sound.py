"""The sound of a leg of the journey, made from nothing: the engine and the road from close, the wind from above.

A 3D leg has no sound of its own. This library draws one that follows the camera: near the vehicle one hears its
engine and its wheels, or the water along its hull; as the camera rises, they fade and the wind takes over.
Everything is computed (no recording, no licence), in stereo at 48 kHz, as float arrays (2, samples) from -1 to 1.

    import numpy as np
    from atelier.audio import travel_sound as sound

    rng = np.random.default_rng(1)
    y = sound.leg("bus", height=[2, 2, 40, 900], distance=[12, 12, 60, 1200], seconds=14, rng=rng)
    sound.write("music/SFX_to_the_pass.wav", y)

    leg(kind, height, distance, seconds, rng, rumble=None)
            `kind`: a name of VEHICLES, or None for the wind alone; `height` of the camera above the ground and its
            `distance` along the ground to the vehicle, in metres: values spread evenly over the duration (one per
            frame if you have them); `rumble`: (start, end) in seconds, a deep rumble that grows between them and
            stays (a volcano, a storm)
    engine(samples, pitch, harmonics, unsteady, rng)      an engine: mono, mean power 1
    band(x, low, high)                                    noise kept between two frequencies (Hz), mean power 1
    crickets(samples, rng)                                a night of crickets
    shutter(y, second, rng)                               the click of a camera, added in place
    fade(y, start, end)                                   soft ends and a soft limit
    write(file, y)                                        a 16-bit WAV file

VEHICLES: "bus" (asphalt), "track" (a car on a dirt track), "ferry", "boat" (an outboard motor). Give another as a
dict with the same keys. The sounds are judged by ear: nobody listens during a computation, so listen to them.
"""

import wave

import numpy as np

RATE = 48000

VEHICLES = {
    "bus": dict(
        pitch=31.0, harmonics=((1, 0.5), (2, 1.0), (3, 0.55), (4, 0.6), (6, 0.35), (8, 0.2), (11, 0.1)), unsteady=0.5, motor=0.16, band=(90, 900), road=0.10
    ),
    "track": dict(
        pitch=28.0, harmonics=((1, 0.5), (2, 1.0), (3, 0.6), (4, 0.6), (6, 0.35), (9, 0.2)), unsteady=0.7, motor=0.15, band=(60, 2600), road=0.07, jolts=0.06
    ),
    "ferry": dict(
        pitch=19.0, harmonics=((1, 0.6), (2, 1.0), (3, 0.5), (4, 0.7), (5, 0.3), (8, 0.25)), unsteady=0.6, motor=0.16, band=(250, 3200), road=0.085, swell=0.42
    ),
    "boat": dict(pitch=62.0, harmonics=((1, 0.7), (2, 1.0), (3, 0.7), (4, 0.4), (6, 0.3)), unsteady=0.5, motor=0.09, band=(400, 4200), road=0.085),
}  # motor, road: loudness of the engine and of the wheels or the water; band: pitch of the latter, Hz; jolts: bumps of a track; swell: waves per second


def band(x, low, high):
    """Return the noise `x` kept between `low` and `high` Hz, brought to a mean power of 1."""
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], 1 / RATE)
    gain = 1 / (1 + (low / np.maximum(f, 1)) ** 4) ** 0.5 / (1 + (f / high) ** 4) ** 0.5
    y = np.fft.irfft(X * gain, x.shape[-1], axis=-1)
    return y / (np.sqrt((y**2).mean()) + 1e-9)


def engine(samples, pitch, harmonics, unsteady, rng):
    """Return an engine turning at `pitch` Hz, never quite steady: `harmonics` [(rank, strength), …], `unsteady` 0 to 1."""
    t = np.arange(samples) / RATE
    knots = np.arange(0, t[-1] + 1, 0.35)
    f = pitch * (1 + 0.018 * np.interp(t, knots, rng.normal(size=len(knots))))
    phase = 2 * np.pi * np.cumsum(f) / RATE
    y = sum(a * np.sin(phase * k + rng.uniform(0, 6.28)) for k, a in harmonics)
    y *= 1 + unsteady * band(rng.normal(size=samples), 2, 18) * 0.5
    y = np.tanh(y * 0.9)
    return y / np.sqrt((y**2).mean())


def leg(kind, height, distance, seconds, rng, rumble=None):
    """Return the sound of a leg, (2, samples): see the module docstring."""
    samples = int(seconds * RATE)
    t = np.arange(samples) / RATE
    over = lambda v: np.interp(t, np.linspace(0, seconds, len(v)), v) if np.ndim(v) else np.full(samples, float(v))
    h, d = over(height), over(distance)
    near = 1 / (1 + (np.hypot(d, h) / 26.0) ** 1.5)
    high = np.clip(np.log(np.maximum(h / 1000, 0.02) / 0.05) / np.log(40), 0, 1)
    air = rng.normal(size=(2, samples))
    gusts = np.arange(0, t[-1] + 1, 25 / 30)
    wind = band(air, 120, 520) * (0.55 + 0.25 * np.interp(t, gusts, rng.random(len(gusts)))) * 0.055 * (0.35 + 0.65 * high)
    y = wind
    if kind is not None:
        v = VEHICLES[kind] if isinstance(kind, str) else kind
        motor = engine(samples, v["pitch"], v["harmonics"], v["unsteady"], rng)
        road = band(rng.normal(size=(2, samples)), *v["band"])
        loud = v["road"]
        if v.get("jolts"):
            loud = loud + v["jolts"] * np.clip(band(rng.normal(size=samples), 3, 14), 0, 4)
        if v.get("swell"):
            loud = loud * (1 + 0.5 * np.sin(2 * np.pi * t * v["swell"]))
        y = y + (motor[None] * v["motor"] + road * loud) * near
    if rumble:
        y = y + band(rng.normal(size=(2, samples)), 25, 160) * 0.16 * np.interp(t, rumble, [0, 1]) * (1 + 0.35 * np.sin(2 * np.pi * t * 0.7))
    return fade(y)


def crickets(samples, rng):
    """Return a night of crickets, (2, samples): three of them, each at its place between left and right."""
    t = np.arange(samples) / RATE
    y = np.zeros((2, samples))
    for pitch, loud, pace in ((4150, 0.006, 2.1), (4620, 0.004, 2.7), (3890, 0.005, 1.6)):
        s = np.sin(2 * np.pi * pitch * t) * np.clip(np.sin(2 * np.pi * 31 * t), 0, 1) * np.clip(np.sin(2 * np.pi * pace * t + pitch), 0, 1) ** 0.5
        side = rng.uniform(0.3, 0.7)
        y += np.stack([s * side, s * (1 - side)]) * loud * 2
    return y


def shutter(y, second, rng):
    """Add the two clicks of a camera shutter to `y` at `second`, in place; return `y`."""
    length = int(0.03 * RATE)
    for later, loud in ((0, 0.5), (0.075, 0.35)):
        k = int((second + later) * RATE)
        part = y[:, k : k + length]
        click = band(rng.normal(size=(2, length)), 1200, 7000) * np.exp(-np.arange(length) / RATE / 0.006) * loud * 0.5
        part += click[:, : part.shape[1]]
    return y


def fade(y, start=1.0, end=1.4):
    """Return `y` with soft ends (seconds) and its peaks gently held under 1."""
    n = y.shape[-1]
    k = np.arange(n)
    return np.tanh(y * np.minimum(1, np.minimum(k / RATE / start, (n - k) / RATE / end)) * 1.1)


def write(file, y):
    """Write `y` (2, samples) as a 16-bit stereo WAV file."""
    with wave.open(file, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(y, -1, 1) * 32000).astype("<i2").T.tobytes())
