"""Intervention check on cross-gender voice swaps: does an external classifier hear the donor's gender afterwards?
The classifier is linear on CAM++ embeddings of real recordings of the training speakers. Adds "gender_swap" to results/metrics.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.audio import load_wav, normalise
from fmad.config import DATA, ROOT
from fmad.data import Store
from fmad.extract import item_latents
from fmad.judges import VoiceID
from fmad.pipeline import Decomposer
from fmad.probes import fit
from fmad.splits import gender, speakers
hear, dec, rng = VoiceID(), Decomposer(), np.random.default_rng(4)
clips = lambda a, n: [str(f) for f in rng.permutation(sorted(map(str, (DATA / "crema").glob(f"{a}_*.wav"))))[:n]]
X, y = zip(*[(hear(normalise(load_wav(f))), gender(a)) for a in speakers("train") for f in clips(a, 5)])
m, mu, sd = fit(np.array(X), np.array(y)); st = Store("test")
real, got, base = [], [], []
for k in range(100):
    A = st.items[rng.integers(len(st))]; B = st.items[rng.choice([i for i, d in enumerate(st.items) if gender(d["actor"]) != gender(A["actor"])])]
    zA, zB = item_latents(dec, A, "c"), item_latents(dec, B, "c"); g = lambda x: int(m.predict(((hear(x) - mu) / sd)[None])[0])
    real.append(g(normalise(load_wav(DATA / f"crema/{B['stem']}.wav"))) == gender(B["actor"]))
    base.append(g(dec.speech(zA)) == gender(A["actor"])); got.append(g(dec.speech(zA.with_(spk=zB.spk))) == gender(B["actor"]))
p = ROOT / "results/metrics.json"; R = json.loads(p.read_text())
R["gender_swap"] = dict(follow=float(np.mean(got)), n=len(got), classifier_on_real_audio=float(np.mean(real)), rebuilt_keeps_own_gender=float(np.mean(base)))
p.write_text(json.dumps(R, indent=1)); print(R["gender_swap"])
