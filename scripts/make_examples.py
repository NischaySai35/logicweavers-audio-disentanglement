"""Demo recordings: test-set actors (never seen in training) placed in test-set rooms."""
import sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.audio import load_wav, normalise
from fmad.config import DATA, ROOT, SR
from fmad.rooms import make_environment
bank = np.load(DATA / "cache/rooms.npz", allow_pickle=True)["bank"].item()["test"]
out = ROOT / "app/examples"; out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(5)
PICK = [("1_Man_angry_small_room", "1045_TIE_ANG_XX", "room", 7), ("2_Woman_neutral_large_hall", "1028_ITH_NEU_XX", "hall", 16),
        ("3_Woman_angry_small_room", "1018_ITH_ANG_XX", "room", 10), ("4_Man_sad_large_hall", "1031_ITS_SAD_XX", "hall", 13),
        ("5_Man_happy_studio", "1017_IWL_HAP_XX", "studio", 0), ("6_Woman_happy_studio", "1061_IWL_HAP_XX", "studio", 0)]
for name, stem, scene, k in PICK:
    x = normalise(load_wav(DATA / f"crema/{stem}.wav")); x = np.r_[x, np.zeros(SR // 2 if scene == "hall" else 0, "float32")]
    y, _ = make_environment(scene, x, bank[scene][k], rng.normal(size=len(x)) if scene != "studio" else None, 38)
    sf.write(out / f"{name}.wav", (y / max(1, np.abs(y).max() / .95)).astype("float32"), SR); print(name, round(len(y) / SR, 1), "s")
