"""Qualitative examples for the report: reconstructions, single-latent swaps, interpolation."""
import sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.audio import load_wav
from fmad.config import ROOT, SCENES, SR
from fmad.pipeline import Decomposer
dec = Decomposer(); ex = ROOT / "app/examples"; out = ROOT / "docs/samples"; out.mkdir(parents=True, exist_ok=True)
a, b = (load_wav(next(ex.glob(f"{i}_*.wav"))) for i in (1, 2)); A, B = dec.decompose(a), dec.decompose(b)
w = lambda n, x: sf.write(out / f"{n}.wav", x, SR)
w("00_recording_A", a); w("01_recording_B", b); w("02_A_rebuilt_from_its_four_latents", dec.compose(A)); w("03_A_rebuilt_without_the_room", dec.speech(A))
w("04_A_with_voice_of_B", dec.compose(A.with_(spk=B.spk))); w("05_A_with_expression_of_B", dec.compose(A.with_(style=B.style)))
w("06_A_with_place_of_B", dec.compose(A.with_(bg_code=B.bg_code, bg_res=B.bg_res))); w("07_A_with_words_of_B", dec.compose(A.with_(codes=B.codes)))
for i, s in enumerate(SCENES): w(f"{8 + i:02d}_A_in_{s}_from_the_codebook", dec.compose(dec.in_scene(A, s)))
m = [np.r_[dec.speech(A.with_(spk=torch.nn.functional.normalize((1 - t) * A.spk + t * B.spk, dim=0))), np.zeros(SR // 3)] for t in (0, .25, .5, .75, 1)]
w("12_voice_interpolated_A_to_B_in_five_steps", np.concatenate(m)); print("samples in", out)
