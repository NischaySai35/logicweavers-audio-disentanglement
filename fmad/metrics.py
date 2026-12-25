import re
import numpy as np
from scipy.fft import dct
from .rooms import edc

_NUM = {"11": "eleven", "o clock": "o'clock", "oclock": "o'clock"}


def norm_text(s):
    s = re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("’", "'").replace("11:00", "eleven o'clock"))
    s = re.sub(r"\b11\b", "eleven", s)
    s = re.sub(r"\bo clock\b|\boclock\b", "o'clock", s)
    return re.sub(r"\s+", " ", s).strip()


def si_snr(ref, est):
    n = min(len(ref), len(est)); r, e = ref[:n] - ref[:n].mean(), est[:n] - est[:n].mean()
    t = (e @ r) / (r @ r + 1e-9) * r
    return float(10 * np.log10((t @ t) / ((e - t) @ (e - t) + 1e-9)))


def mcd(mel_a, mel_b):
    """Mel-cepstral distortion (dB) from natural-log mels, coefficients 1-13, frame aligned."""
    n = min(mel_a.shape[1], mel_b.shape[1])
    c = lambda m: dct(m[:, :n], axis=0, norm="ortho")[1:14] / np.sqrt(m.shape[0] / 2)
    keep = mel_a[:, :n].mean(0) > mel_a.mean() - 1.0                 # ignore silence
    d = c(mel_a) - c(mel_b)
    return float((10 / np.log(10) * np.sqrt(2 * (d ** 2).sum(0)))[keep].mean())


def rir_metrics(h, g):
    """Ground-truth h vs estimate g."""
    n = max(len(h), len(g)); h, g = np.pad(h, (0, n - len(h))), np.pad(g, (0, n - len(g)))
    H, G = np.maximum(edc(h), -60), np.maximum(edc(g), -60)
    lin = lambda x: 10 ** (x / 10)
    def edr(x):
        import scipy.signal as ss
        _, _, S = ss.stft(x, 16000, nperseg=512, noverlap=384)
        P = np.abs(S[8:200]) ** 2
        P = np.stack([b.sum(0) for b in np.array_split(P, 12)])
        E = np.cumsum(P[:, ::-1], 1)[:, ::-1]
        return np.maximum(10 * np.log10(E / (E[:, :1] + 1e-12) + 1e-9), -40)
    act = np.arange(n) < np.argmax(H <= -40) if (H <= -40).any() else np.ones(n, bool)
    return dict(nmse_waveform_db=float(10 * np.log10(((h - g) ** 2).sum() / (h ** 2).sum())),
                nmse_edc_db=float(10 * np.log10(((lin(H) - lin(G)) ** 2).sum() / (lin(H) ** 2).sum() + 1e-9)),
                edc_mae_db=float(np.abs(H - G)[act].mean()), edr_mae_db=float(np.abs(edr(h) - edr(g)).mean()))
