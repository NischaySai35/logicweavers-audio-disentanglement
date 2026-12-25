"""Stage 2: sharpen Z_bg alone. The background branch shares no weights with the speech branches, so it can keep learning
from an unlimited stream of freshly simulated rooms without touching words, voice or expression.
    python scripts/train_place.py --ckpt checkpoints/fmad.pt
"""
import argparse, csv, io, sys, time, zipfile
from pathlib import Path
import numpy as np, soundfile as sf, torch, torch.nn.functional as F
from scipy.signal import resample_poly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.audio import load_wav, log_mel, normalise
from fmad.config import DATA, SCENES, SR
from fmad.losses import cos_loss, distance_correlation
from fmad.model import FMAD, grl, mlp
from fmad.rooms import NOISES, SNR, make_environment, simulate_rir
from fmad.splits import split_of

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="checkpoints/fmad.pt"); ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--rooms", type=int, default=400); ap.add_argument("--pool", type=int, default=9000); ap.add_argument("--esc50", default=DATA / "esc50.zip")
ap.add_argument("--prepare-only", action="store_true"); a = ap.parse_args()
rng, pool_file = np.random.default_rng(11), DATA / "cache_place.npz"
if not pool_file.exists():
    t0 = time.time()
    bank = {s: [simulate_rir(s, np.random.default_rng([99, k, i])) for i in range(a.rooms if s != "studio" else 1)] for k, s in enumerate(SCENES)}
    print("rooms simulated", round(time.time() - t0), "s", flush=True)
    z = zipfile.ZipFile(a.esc50); root = z.namelist()[0].split("/")[0]; noise = {}
    for r in csv.DictReader(io.StringIO(z.read(f"{root}/meta/esc50.csv").decode())):
        if r["fold"] != "5" and any(r["category"] in v for v in NOISES.values()):      # fold 5 stays unseen
            x = resample_poly(sf.read(io.BytesIO(z.read(f"{root}/audio/{r['filename']}")), dtype="float32")[0], 160, 441)
            if np.sqrt(np.mean(x ** 2)) > 1e-3: noise.setdefault(r["category"], []).append(x.astype("float32"))
    files = [f for f in sorted((DATA / "cache").glob("*_*.npz")) if split_of(int(f.stem.split("_")[0])) == "train"]
    M, P, S, D, L = [], [], [], [], []
    for i in range(a.pool):
        f = files[rng.integers(len(files))]; src = DATA / ("crema" if int(f.stem[:4]) < 5000 else "phonetic") / f"{f.stem}.wav"
        x = normalise(load_wav(src)); s = int(rng.integers(4)); scene = SCENES[s]
        if rng.random() < .3: x = np.r_[x, np.zeros(int(rng.uniform(.1, .8) * SR), "float32")]        # audible tails
        snr = rng.uniform(*SNR[scene]); u = rng.random()
        if scene == "studio" or (u < .25 and scene != "street"): n, snr = None if u < .6 else rng.normal(size=len(x)), rng.uniform(48, 65)
        elif u < .45: n = np.cumsum(rng.normal(size=len(x) + 1))[1:]; n -= resample_poly(n, 1, 1).mean(); n = np.diff(n, prepend=0) + .02 * n
        else:
            c = noise[NOISES[scene][rng.integers(len(NOISES[scene]))]]; n = np.tile(np.roll(c[rng.integers(len(c))], rng.integers(SR * 4)), 3)[: len(x)]
        y, p = make_environment(scene, x, bank[scene][rng.integers(len(bank[scene]))], n, snr)
        y = normalise(y) if rng.random() < .5 else y / max(1, np.abs(y).max() / .98)
        m = log_mel(y)[0].numpy(); T = 256; k = rng.integers(0, max(1, m.shape[1] - T + 1)); m = m[:, k:k + T]; L.append(m.shape[1])
        M.append(np.pad(m, ((0, 0), (0, T - m.shape[1])), mode="wrap").astype("float16")); P.append(p); S.append(s)
        e = np.load(f)["c_spk"].astype("float32").mean(0); D.append(e / np.linalg.norm(e))
        if i % 1000 == 0: print("pool", i, round(time.time() - t0), "s", flush=True)
    np.savez(pool_file, mel=np.stack(M), room=np.stack(P), scene=np.array(S), dvec=np.stack(D))
if a.prepare_only: sys.exit()
d = np.load(pool_file); mel, room, scene, dvec = (d[k] for k in ("mel", "room", "scene", "dvec"))
ck = torch.load(a.ckpt, map_location="cpu", weights_only=True); net = FMAD(**ck["cfg"]); net.load_state_dict(ck["model"]); bg = net.bg.train()
adv = mlp(8, 64, 256); opt = torch.optim.AdamW([*bg.parameters(), *adv.parameters()], 1e-3, weight_decay=.03); hold = len(mel) // 12
ema = {k: v.clone() for k, v in bg.state_dict().items()}


def loss(i, lam):
    x = torch.from_numpy(mel[i].astype("float32")) + .3 * torch.randn(len(i), 1, 1) * lam; y = torch.from_numpy(scene[i]).long()
    with torch.autocast("cpu", torch.bfloat16): logit, res = bg(x)
    t = (torch.from_numpy(room[i]) - bg.p_mean) / bg.p_std
    p = (bg.params(F.one_hot(y, 4).float(), res.float()) - bg.p_mean) / bg.p_std
    fit = F.smooth_l1_loss(p, t) + F.smooth_l1_loss(p[:, :6], t[:, :6]); ce = F.cross_entropy(logit.float(), y, label_smoothing=.05)
    v = torch.from_numpy(dvec[i]).float()
    return fit + .5 * ce, .5 * cos_loss(adv(grl(res.float(), lam)), v) + .2 * distance_correlation(res, v).clamp(min=0), (logit.argmax(1) == y).float().mean()


t0 = time.time()
for step in range(a.steps):
    for g in opt.param_groups: g["lr"] = 1e-3 * min(1, step / 100) * .5 * (1 + np.cos(np.pi * step / a.steps))
    l, q, _ = loss(rng.integers(hold, len(mel), 64), 1.0); opt.zero_grad(); (l + q).backward(); torch.nn.utils.clip_grad_norm_(bg.parameters(), 1.); opt.step()
    for k, v in bg.state_dict().items(): ema[k].lerp_(v, .005) if step > 300 else ema[k].copy_(v)
    if step % 500 == 0 or step == a.steps - 1:
        with torch.no_grad(): h, _, acc = loss(np.arange(hold), 0.0)
        print(step, f"held-out loss {h:.3f} scene {acc:.1%} | {time.time() - t0:.0f}s", flush=True)
bg.load_state_dict(ema); ck["model"] = net.state_dict(); torch.save(ck, a.ckpt); print("updated", a.ckpt)
