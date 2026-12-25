"""In-memory feature store and batch sampler."""
import numpy as np
import torch
from pathlib import Path

from .config import DATA, SENT_IDS
from .splits import split_of


def parse(stem):
    a, s, e = stem.split("_")[:3]
    return int(a), (SENT_IDS.index(s) if s in SENT_IDS else -1), e


def _spectrum(d):
    from .model import coarse_spectrum
    return coarse_spectrum(torch.from_numpy(d["c_mel"].astype("float32"))[None], torch.from_numpy(d["c_pros"][2:].astype("float32"))[None])[0].numpy()


class Store:
    def __init__(self, part, cache=None, limit=0, human_only=False):
        cache = Path(cache or DATA / "cache")
        fs = [f for f in sorted(cache.glob("*.npz")) if f.stem != "rooms" and split_of(parse(f.stem)[0]) == part
              and not (human_only and parse(f.stem)[0] >= 5000)]
        if limit:
            fs = fs[:: max(1, len(fs) // limit)]
        self.items = []
        for f in fs:
            d = {k: v for k, v in np.load(f).items()}
            if not np.isfinite(d["r_mel"]).all() or d["c_mel"].shape[1] < 64:
                continue
            d["stem"] = f.stem
            d["actor"], d["sent"], d["emo"] = parse(f.stem)
            self.items.append(d)
        self.by_actor = {}
        for i, d in enumerate(self.items):
            self.by_actor.setdefault(d["actor"], []).append(i)
        # resting pitch: mean over all clips of one speaker (grouping only, no gender label)
        self.rest = {a: float(np.mean([np.median(self.items[i]["c_pros"][0]) for i in ix])) for a, ix in self.by_actor.items()}
        spec = [_spectrum(d) for d in self.items]
        self.rest_spec = {a: np.mean([spec[i] for i in ix], 0) for a, ix in self.by_actor.items()}

    def __len__(self):
        return len(self.items)

    def room_stats(self):
        p = np.stack([d[k] for d in self.items for k in ("c_room", "r_room")])
        return p.mean(0), p.std(0) + 1e-2

    def batch(self, rng, n_spk=12, per=2, frames=160, device="cpu"):
        """Half CREMA-D actors, half phonetic-corpus voices; both the dry and in-room view of each clip."""
        real = [a for a in self.by_actor if a < 5000]
        syn = [a for a in self.by_actor if a >= 5000 and len(self.by_actor[a]) >= per]
        k = n_spk // 2 if syn else n_spk
        acts = list(rng.choice(real, min(k, len(real)), replace=False)) + (list(rng.choice(syn, n_spk - k, replace=False)) if syn else [])
        ids = [i for a in acts for i in rng.choice(self.by_actor[a], per, replace=len(self.by_actor[a]) < per)]
        out = {k: [] for k in ("c_mel", "r_mel", "c_units", "r_units", "c_pros", "r_pros", "c_spk", "r_spk", "mask",
                               "c_room", "r_room", "scene", "actor", "rest", "rest_spec", "dvec")}
        for i in ids:
            d = self.items[i]
            T = d["c_mel"].shape[1]
            s = 2 * rng.integers(0, max(1, (T - frames) // 2 + 1))
            for v in "cr":
                m, p, u = d[v + "_mel"][:, s:s + frames], d[v + "_pros"][:, s:s + frames], d[v + "_units"][s // 2:(s + frames) // 2]
                if m.shape[1] < frames:
                    q = frames - m.shape[1]
                    m, p = np.pad(m, ((0, 0), (0, q)), mode="edge"), np.pad(p, ((0, 0), (0, q)), mode="edge")
                u = np.pad(u, ((0, frames // 2 - len(u)), (0, 0)), mode="edge")
                out[v + "_mel"].append(m); out[v + "_pros"].append(p); out[v + "_units"].append(u)
                f = d[v + "_spk"]
                pick = np.sort(rng.integers(0, len(f), 16))
                out[v + "_spk"].append(f[pick]); out[v + "_room"].append(d[v + "_room"])
            out["mask"].append(np.ones(16, bool)); out["scene"].append(int(d["scene"]))
            out["actor"].append(d["actor"]); out["rest"].append(self.rest[d["actor"]]); out["rest_spec"].append(self.rest_spec[d["actor"]])
            e = d["c_spk"].astype("float32").mean(0); out["dvec"].append(e / (np.linalg.norm(e) + 1e-6))
        b = {k: torch.as_tensor(np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v)) for k, v in out.items()}
        return {k: (v.float() if v.is_floating_point() else v).to(device) for k, v in b.items()}
