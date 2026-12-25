"""External listeners used for evaluation and for on-screen text. Neither is ever used in training."""
from pathlib import Path
import numpy as np

from .config import PRETRAINED, SR


def unloop(text):
    """Whisper sometimes gets stuck repeating itself ("don don don ..."). Collapse three or more repeats of 1-3 words to one."""
    for n in (1, 2, 3):
        w, out, i = text.split(), [], 0
        while i < len(w):
            k = 1
            while i + (k + 1) * n <= len(w) and w[i + k * n:i + (k + 1) * n] == w[i:i + n]:
                k += 1
            if k >= 3:
                out += w[i:i + n]; i += n * k
            else:
                out.append(w[i]); i += 1
        text = " ".join(out)
    return text


class Ears:
    """Whisper base.en through sherpa-onnx."""

    def __init__(self, folder=None, threads=2):
        import sherpa_onnx
        f = Path(folder or PRETRAINED / "sherpa-onnx-whisper-base.en")
        self.asr = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=str(next(f.glob("*encoder.int8.onnx"))), decoder=str(next(f.glob("*decoder.int8.onnx"))),
                                                              tokens=str(next(f.glob("*tokens.txt"))), num_threads=threads, language="en")

    def __call__(self, x):
        s = self.asr.create_stream()
        s.set_option("max_tokens_per_second", "20")        # the default of 6 cuts off fast speech
        s.accept_waveform(SR, np.r_[np.zeros(3200), x, np.zeros(4800)].astype("float32"))
        self.asr.decode_stream(s)
        return unloop(s.result.text.strip())


class VoiceID:
    """CAM++ speaker embedding (WeSpeaker, VoxCeleb) through sherpa-onnx."""

    def __init__(self, path=None, threads=2):
        import sherpa_onnx
        self.net = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(path or PRETRAINED / "wespeaker_en_voxceleb_CAM++.onnx"), num_threads=threads))

    def __call__(self, x):
        s = self.net.create_stream(); s.accept_waveform(SR, np.asarray(x, "float32")); s.input_finished()
        e = np.array(self.net.compute(s))
        return e / np.linalg.norm(e)
