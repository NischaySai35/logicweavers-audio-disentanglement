"""Waveform I/O, mel front-end (matched to the vocoder) and prosody extraction."""
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from math import gcd
from scipy.signal import resample_poly

from .config import HOP, N_MELS, SR

_mel = None


def load_wav(path, sr=SR):
    x, r = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if r != sr:
        g = gcd(r, sr)
        x = resample_poly(x, sr // g, r // g).astype("float32")
    return x


def normalise(x, rms_db=-25.0):
    """Loudness-normalise, then guard against clipping."""
    rms = np.sqrt(np.mean(x ** 2) + 1e-9)
    x = x * (10 ** (rms_db / 20) / rms)
    peak = np.abs(x).max()
    return (x / peak * 0.98 if peak > 0.98 else x).astype("float32")


def log_mel(wav):
    """wav (B, T) or (T,) -> log-mel (B, 128, frames), identical to the HiFi-GAN front-end."""
    global _mel
    import librosa
    wav = torch.as_tensor(wav)
    if wav.dim() == 1:
        wav = wav[None]
    if _mel is None:
        fb = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, htk=False, norm="slaney")
        _mel = (torch.tensor(fb, dtype=torch.float32), torch.hann_window(1024))
    fb, win = (t.to(wav.device) for t in _mel)
    pad = (1024 - HOP) // 2
    x = F.pad(wav[:, None], (pad, pad), "reflect")[:, 0]
    spec = torch.stft(x, 1024, HOP, 1024, win, center=False, return_complex=True).abs()
    return torch.log(torch.clamp(fb @ spec, min=1e-5))


def prosody(wav, n_frames):
    """Return interpolated log-F0, voicing and log-energy on the mel frame grid."""
    import pyworld as pw
    x = np.ascontiguousarray(wav, dtype=np.float64)
    f0, _ = pw.harvest(x, SR, f0_floor=65, f0_ceil=550, frame_period=1000 * HOP / SR)
    f0 = np.pad(f0, (0, max(0, n_frames - len(f0))))[:n_frames]
    voiced = f0 > 0
    if voiced.sum() > 4:
        idx = np.arange(n_frames)
        lf0 = np.interp(idx, idx[voiced], np.log(f0[voiced]))
    else:
        lf0 = np.full(n_frames, np.log(160.0))
    pad = np.pad(x, (512, 512))
    fr = np.lib.stride_tricks.sliding_window_view(pad, 1024)[::HOP][:n_frames]
    en = np.log(np.sqrt((fr ** 2).mean(1)) + 1e-4)
    en = np.pad(en, (0, n_frames - len(en)), mode="edge")
    return lf0.astype("float32"), voiced.astype("float32"), en.astype("float32")
