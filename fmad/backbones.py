"""Frozen, documented, openly licensed pretrained networks (none of them is trained here)."""
import warnings
import numpy as np
import torch

from .config import PRETRAINED, ROOT, URLS

warnings.filterwarnings("ignore", message=".*weight_norm.*")


def _fetch(name):
    path = PRETRAINED / name
    if not path.exists():
        PRETRAINED.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...")
        torch.hub.download_url_to_file(URLS[name], str(path))
    d = torch.load(path, map_location="cpu", weights_only=True)
    return {k.removeprefix("module."): v for k, v in d.items()}


def content_backbone(device="cpu"):
    """HuBERT-Soft (van Niekerk et al., ICASSP 2022, MIT)."""
    from .third_party.hubert import HubertSoft
    m = HubertSoft(); m.load_state_dict(_fetch("hubert-soft-0d54a1f4.pt"))
    return m.eval().to(device)


def vocoder(device="cpu"):
    """HiFi-GAN 16 kHz, 128 mels (same authors, MIT)."""
    from .third_party.hifigan import HifiganGenerator
    m = HifiganGenerator(); m.load_state_dict(_fetch("hifigan-67926ec6.pt"))
    m.eval(); m.remove_weight_norm()
    return m.to(device)


class SpeakerBackbone:
    """GE2E d-vector network from Resemblyzer (Resemble AI, Apache-2.0), exposing its frame-level states.
    The weights are included in checkpoints/ so no compiler-dependent package is needed."""

    def __init__(self, device="cpu"):
        self.lstm, self.linear, self.device = torch.nn.LSTM(40, 256, 3, batch_first=True), torch.nn.Linear(256, 256), device
        w = torch.load(ROOT / "checkpoints" / "ge2e_dvector.pt", map_location="cpu", weights_only=True)
        for name in ("lstm", "linear"):
            getattr(self, name).load_state_dict({k.split(".", 1)[1]: v for k, v in w.items() if k.startswith(name)})
            getattr(self, name).to(device).eval()

    @torch.inference_mode()
    def frames(self, wav):
        """(T,) numpy -> (n, 256) states every 100 ms."""
        import librosa
        rms = np.sqrt(np.mean(wav ** 2) + 1e-9)
        wav = wav * (10 ** (-30 / 20) / rms)
        mel = librosa.feature.melspectrogram(y=wav, sr=16000, n_fft=400, hop_length=160, n_mels=40)
        x = torch.from_numpy(mel.astype("float32").T)[None].to(self.device)
        h, _ = self.lstm(x)
        h = torch.relu(self.linear(h))[0]
        return h[20::10] if h.shape[0] > 40 else h[-3:]
