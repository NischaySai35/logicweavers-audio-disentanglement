"""Acoustic environments: simulated ground-truth rooms, their measurable parameters,
and the physical renderer that turns predicted parameters back into sound.

Room = convolution, noise = addition. Z_bg therefore acts *outside* the speech decoder,
so swapping it cannot alter words or voice by construction.
"""
import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

from .config import N_NOISE_BANDS, SCENES, SR, T60_BANDS

NOISES = {
    "studio": [],
    "room": ["vacuum_cleaner", "washing_machine", "keyboard_typing", "clock_tick", "pouring_water"],
    "hall": ["footsteps", "wind", "clapping", "church_bells"],
    "street": ["engine", "train", "rain", "wind", "helicopter", "car_horn", "siren", "airplane"],
}
SNR = {"studio": (50, 60), "room": (18, 32), "hall": (22, 38), "street": (4, 16)}
NOISE_EDGES = np.geomspace(60, 7800, N_NOISE_BANDS + 1)


def _octave(x, fc):
    lo, hi = fc / 2 ** 0.5, min(fc * 2 ** 0.5, SR / 2 * 0.98)
    return sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), x)


def simulate_rir(scene, rng):
    """One random impulse response of the given scene (image source + ray tracing)."""
    if scene == "studio":
        h = np.zeros(SR // 10); h[0] = 1.0
        return h
    if scene == "street":   # open air: direct sound, a few facade reflections, faint diffuse tail
        h = np.zeros(SR // 2); h[0] = 1.0
        for _ in range(rng.integers(2, 5)):
            h[rng.integers(int(.012 * SR), int(.09 * SR))] += rng.uniform(.05, .22) * rng.choice([-1, 1])
        t = np.arange(len(h)) / SR
        h += rng.normal(size=len(h)) * np.exp(-6.9 * t / rng.uniform(.15, .3)) * .02 * (t > .004)
        return h
    import pyroomacoustics as pra
    if scene == "room":
        dim = [rng.uniform(3, 6.5), rng.uniform(2.8, 5), rng.uniform(2.4, 3.1)]; t60 = rng.uniform(.25, .6)
    else:
        dim = [rng.uniform(11, 26), rng.uniform(9, 18), rng.uniform(4.5, 9)]; t60 = rng.uniform(1.0, 2.1)
    try:
        a, _ = pra.inverse_sabine(t60, dim)
    except ValueError:
        a = 0.6
    room = pra.ShoeBox(dim, fs=SR, materials=pra.Material(float(a), 0.1), max_order=4,
                       ray_tracing=True, air_absorption=True)
    src = [rng.uniform(.6, d - .6) for d in dim[:2]] + [1.5]
    dist = rng.uniform(.8, 1.8) if scene == "room" else rng.uniform(1.5, 4.0)
    for _ in range(60):
        ang = rng.uniform(0, 2 * np.pi)
        mic = [src[0] + dist * np.cos(ang), src[1] + dist * np.sin(ang), 1.4]
        if all(.3 < m < d - .3 for m, d in zip(mic, dim)):
            break
    else:
        mic = [dim[0] / 2, dim[1] / 2, 1.4]
    room.add_source(src); room.add_microphone(mic); room.compute_rir()
    h = np.asarray(room.rir[0][0], dtype=np.float64)
    k = int(np.argmax(np.abs(h) > .5 * np.abs(h).max()))   # align direct path to t=0
    h = h[max(0, k - 8):]
    h = h[: int(SR * 2.2)]
    return h / np.abs(h[:80]).max()


def edc(h):
    """Schroeder energy decay curve in dB."""
    e = np.cumsum(h[::-1] ** 2)[::-1]
    return 10 * np.log10(e / (e[0] + 1e-20) + 1e-12)


def t60_of(h):
    """T60 from a -5..-25 dB line fit of the decay curve."""
    d = edc(h)
    i, j = np.argmax(d <= -5), np.argmax(d <= -25)
    if j - i < 32:
        return float(max(3 * (j - i), 160) / SR)
    slope = np.polyfit(np.arange(i, j) / SR, d[i:j], 1)[0]
    return float(np.clip(-60 / slope, .01, 3))


def room_params(h, noise, speech_rms):
    """Measure the interpretable parameter vector of a true environment."""
    n0 = int(.0025 * SR)
    direct = np.sum(h[:n0] ** 2) + 1e-12
    tail = h[n0:]
    drr = 10 * np.log10(direct / (np.sum(tail ** 2) + 1e-9))
    t60, lev = [], []
    for fc in T60_BANDS:
        b = _octave(np.pad(h, (0, 1600)), fc)
        t60.append(np.log(np.clip(t60_of(b[n0:]), .03, 3)))
        lev.append(10 * np.log10(np.sum(b[n0:] ** 2) / (np.sum(b ** 2) + 1e-12) + 1e-5))
    nb = noise_bands(noise, speech_rms)
    return np.array([np.clip(drr, -15, 60)] + t60 + lev + list(nb), dtype="float32")


def noise_bands(noise, speech_rms):
    """Noise level per band in dB relative to the speech."""
    if noise is None or not np.any(noise):
        return np.full(N_NOISE_BANDS, -70.0)
    p = np.abs(np.fft.rfft(noise)) ** 2 / len(noise) ** 2 * 2
    f = np.fft.rfftfreq(len(noise), 1 / SR)
    out = [p[(f >= a) & (f < b)].sum() for a, b in zip(NOISE_EDGES[:-1], NOISE_EDGES[1:])]
    return np.clip(10 * np.log10(np.array(out) / speech_rms ** 2 + 1e-7), -70, 10)


def render_rir(p, seed=0):
    """Predicted parameters -> impulse response (direct impulse + band-wise decaying noise)."""
    drr, t60, lev = p[0], np.exp(p[1:6]), p[6:11]
    n = int(SR * min(2.2, 1.2 * t60.max() + .05))
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    w = rng.normal(size=n + 3200)
    h = np.zeros(n)
    for fc, T, L in zip(T60_BANDS, t60, lev):
        b = _octave(w, fc)[1600:1600 + n] * np.exp(-6.908 * t / T)
        b[: int(.0025 * SR)] = 0
        h += b / np.sqrt(np.sum(b ** 2) + 1e-12) * np.sqrt(fc / 1000) * 10 ** (L / 20)
    h *= 10 ** (-drr / 20) / np.sqrt(np.sum(h ** 2) + 1e-12)
    h[0] = 1.0
    return h


def render_noise(p, n, speech_rms, seed=1):
    """Stationary noise with the predicted band levels."""
    lev = p[11:]
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.normal(size=n)); f = np.fft.rfftfreq(n, 1 / SR)
    g = np.interp(np.log(np.maximum(f, 20)), np.log((NOISE_EDGES[:-1] * NOISE_EDGES[1:]) ** .5), lev)
    shaped = np.zeros_like(X)
    for a, b, L in zip(NOISE_EDGES[:-1], NOISE_EDGES[1:], lev):
        m = (f >= a) & (f < b)
        if m.any():
            P = (np.abs(X[m]) ** 2).sum() / n ** 2 * 2
            shaped[m] = X[m] * np.sqrt(speech_rms ** 2 * 10 ** (L / 10) / (P + 1e-20))
    del g
    y = np.fft.irfft(shaped, n)
    return y if lev.max() > -55 else y * 0


def apply_room(x, p):
    """Place dry speech x into the environment described by p."""
    rms = np.sqrt(np.mean(x ** 2) + 1e-9)
    y = fftconvolve(x, render_rir(p))[: len(x)]
    y = y + render_noise(p, len(x), rms)
    peak = np.abs(y).max()
    return (y / peak * .98 if peak > .98 else y).astype("float32")


def make_environment(scene, speech, rir, noise, snr):
    """True (simulated) environment used to build training/test inputs."""
    y = fftconvolve(speech, rir)[: len(speech)]
    rms = np.sqrt(np.mean(speech ** 2) + 1e-9)
    if noise is not None:
        noise = noise / (np.sqrt(np.mean(noise ** 2)) + 1e-9) * rms * 10 ** (-snr / 20)
        y = y + noise
    return y.astype("float32"), room_params(rir, noise, rms)


def scene_id(name):
    return SCENES.index(name)
