"""Linear read-outs (gender, emotion) used only to *name* latents in captions and the demo.
Fitted after training, on frozen latents; the model itself never saw these labels.
    python scripts/fit_readout.py --ckpt checkpoints/fmad.pt"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.extract import latent_table
from fmad.probes import fit
from fmad.config import ROOT
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default=ROOT / "checkpoints/fmad.pt"); a = ap.parse_args()
t = latent_table(a.ckpt, ("train", "val"))
out = {}
for name, z, y in (("gender", "spk", np.where(t["gender"] == 1, "male", "female")), ("emotion", "style", t["emotion"])):
    m, mu, sd = fit(t[z], y)
    W, b = (np.vstack([-m.coef_, m.coef_]), np.r_[-m.intercept_, m.intercept_]) if len(m.classes_) == 2 else (m.coef_, m.intercept_)
    out |= {f"{name}_W": W, f"{name}_b": b, f"{name}_mu": mu, f"{name}_sd": sd, f"{name}_classes": m.classes_.astype(str)}
out["scene_residual"] = np.stack([t["bg"][t["scene"] == i][:, 4:].mean(0) for i in range(4)])     # typical example of each scene code
np.savez(Path(a.ckpt).parent / "readout.npz", **out); print("saved read-outs")
