"""Download the two external evaluation models (Whisper base.en, CAM++). They are never used in training."""
import sys, tarfile, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.config import PRETRAINED
base = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
PRETRAINED.mkdir(parents=True, exist_ok=True)
if not (PRETRAINED / "sherpa-onnx-whisper-base.en").exists():
    t = PRETRAINED / "whisper.tar.bz2"; print("downloading Whisper base.en ...")
    urllib.request.urlretrieve(base + "asr-models/sherpa-onnx-whisper-base.en.tar.bz2", t)
    with tarfile.open(t) as f: f.extractall(PRETRAINED, filter="data")
    t.unlink()
sv = PRETRAINED / "wespeaker_en_voxceleb_CAM++.onnx"
if not sv.exists():
    print("downloading CAM++ ..."); urllib.request.urlretrieve(base + "speaker-recongition-models/wespeaker_en_voxceleb_CAM%2B%2B.onnx", sv)
print("ready:", PRETRAINED)
