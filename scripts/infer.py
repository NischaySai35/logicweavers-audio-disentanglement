"""Command-line inference.
    python scripts/infer.py decompose a.wav --out a_latents.npz
    python scripts/infer.py swap a.wav b.wav --take voice --out mix.wav         # also: words, expression, place
    python scripts/infer.py room a.wav --scene hall --out hall.wav
    python scripts/infer.py interpolate a.wav b.wav --take voice --steps 5 --out morph.wav
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.audio import load_wav
from fmad.config import SCENES, SR
from fmad.pipeline import Decomposer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("task", choices=["decompose", "swap", "room", "interpolate"]); ap.add_argument("wav", nargs="+")
ap.add_argument("--take", nargs="+", default=["voice"], choices=["words", "voice", "expression", "place"])
ap.add_argument("--scene", default="hall", choices=SCENES); ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--ckpt", default=None); ap.add_argument("--out", default="out.wav")
a = ap.parse_args()
dec = Decomposer(a.ckpt); Z = [dec.decompose(load_wav(w)) for w in a.wav]


def take(z, b):
    parts = dict(words=dict(codes=b.codes), voice=dict(spk=b.spk), expression=dict(style=b.style), place=dict(bg_code=b.bg_code, bg_res=b.bg_res))
    for k in a.take: z = z.with_(**parts[k])
    return z


if a.task == "decompose":
    z = Z[0]
    np.savez(a.out, z_sem=z.codes, z_spk=z.spk, z_style=z.style, z_bg_code=z.bg_code, z_bg_residual=z.bg_res, room_params=dec.room(z))
    print(json.dumps(dec.describe(z), indent=1))
elif a.task == "swap":
    sf.write(a.out, dec.compose(take(Z[0], Z[1])), SR)
elif a.task == "room":
    sf.write(a.out, dec.compose(dec.in_scene(Z[0], a.scene)), SR)
else:
    out = []
    for t in np.linspace(0, 1, a.steps):
        z = Z[0]
        if "voice" in a.take: z = z.with_(spk=torch.nn.functional.normalize((1 - t) * Z[0].spk + t * Z[1].spk, dim=0))
        if "place" in a.take: z = z.with_(bg_code=(Z[0] if t < .5 else Z[1]).bg_code, bg_res=(1 - t) * Z[0].bg_res + t * Z[1].bg_res)
        out += [dec.compose(z), np.zeros(SR // 4)]
    sf.write(a.out, np.concatenate(out), SR)
print("wrote", a.out)
