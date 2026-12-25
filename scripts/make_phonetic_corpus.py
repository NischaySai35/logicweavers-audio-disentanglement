"""Phonetic-coverage corpus: CREMA-D only has 12 sentences, so we add public-domain sentences read by
904 voices of the open Piper LibriTTS-R model. Used for TRAINING ONLY; every reported metric is on real humans.
    python scripts/make_phonetic_corpus.py --tts <vits-piper-en_US-libritts_r-medium> --text <gutenberg dir> -n 2100
"""
import argparse, re
from pathlib import Path
import numpy as np, soundfile as sf
from piper_tts import PiperVoice, SynthesisConfig
from scipy.signal import resample_poly
ap = argparse.ArgumentParser()
ap.add_argument("--tts", required=True); ap.add_argument("--text", required=True)
ap.add_argument("--out", required=True); ap.add_argument("-n", type=int, default=2100)
ap.add_argument("--first-voice", type=int, default=0); ap.add_argument("--voices", type=int, default=300)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
books = ["austen-emma.txt", "carroll-alice.txt", "chesterton-brown.txt", "edgeworth-parents.txt", "melville-moby_dick.txt", "bryant-stories.txt"]
sents = []
for b in books:
    t = re.sub(r"\s+", " ", (Path(a.text) / b).read_text(encoding="latin-1"))
    sents += [s for s in re.findall(r"[A-Z][a-z' ,]+[.?!]", t) if 6 <= len(s.split()) <= 12]
sents = [sents[i] for i in rng.permutation(len(sents))[a.first_voice * 7 : a.first_voice * 7 + a.n]]
voice = PiperVoice.load(next(Path(a.tts).glob("*.onnx")))
voices = rng.permutation(voice.config.num_speakers)[a.first_voice : a.first_voice + a.voices]
txt = open(out / "transcripts.tsv", "a")
for i, s in enumerate(sents):
    v = int(voices[i % len(voices)])
    cfg = SynthesisConfig(speaker_id=v, length_scale=float(rng.uniform(.85, 1.1)), noise_scale=.8, noise_w_scale=.9)
    x = np.concatenate([c.audio_float_array for c in voice.synthesize(s, syn_config=cfg)])
    x = resample_poly(x, 320, 441).astype("float32")
    sf.write(out / f"{5000 + v}_S{i:04d}_NEU_XX.wav", x[:16000 * 5], 16000)
    txt.write(f"{i}\t{v}\t{s}\n")
    if i % 300 == 0: print(i, flush=True)
