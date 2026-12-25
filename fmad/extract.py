"""Run the encoders over cached features and tabulate the latents."""
import numpy as np
import torch

from .data import Store
from .pipeline import Decomposer, load_model
from .splits import gender


class _Light(Decomposer):
    """Decomposer without the audio backbones (cached features are used instead)."""
    def __init__(self, ckpt):
        self.dev = "cpu"; self.net = load_model(ckpt)


def item_latents(dec, d, v):
    t = lambda k: torch.from_numpy(d[f"{v}_{k}"].astype("float32"))[None]
    return dec.from_features(t("units"), t("mel"), t("pros"), t("spk"))


def latent_table(ckpt, parts, stores=None):
    """All in-room clips plus every third dry clip, i.e. four roughly balanced scenes. Human speech only."""
    dec = _Light(ckpt); rows = []
    for p in parts:
        st = (stores or {}).get(p) or Store(p, human_only=True)
        for i, d in enumerate(st.items):
            if d["actor"] >= 5000:
                continue
            for v in ("r", "c") if i % 3 == 0 else ("r",):
                z = item_latents(dec, d, v)
                raw = np.r_[d[v + "_units"].astype("float32").mean(0), d[v + "_mel"].astype("float32").mean(1), d[v + "_mel"].astype("float32").std(1)]
                rows.append(dict(dec.vectors(z), raw=raw, gender=gender(d["actor"]), speaker=d["actor"], emotion=d["emo"],
                                 content=d["sent"], scene=int(d["scene"]) if v == "r" else 0, stem=d["stem"], view=v))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}
