"""Stage 3: encoders frozen, decoder only. The four latents (and every disentanglement score) stay exactly as they are;
only the quality of the sound rebuilt from them improves.
    python scripts/train_decoder.py --steps 12000
Two additions over stage 1: a discriminator that also sees Z_spk ("is this real speech *of this voice*?") and a speaker critic.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.config import D_SPK, N_CODES, N_MELS, ROOT, STYLE_POOL
from fmad.data import Store
from fmad.extract import _Light, item_latents
from fmad.model import ConvStack, fine_structure, style_pool
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default=ROOT / "checkpoints/fmad.pt"); ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--frames", type=int, default=160); ap.add_argument("--gan-from", type=float, default=.12)
ap.add_argument("--resume", default=""); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
rng, dev = np.random.default_rng(1), "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(1)
dec, st = _Light(a.ckpt), Store("train", limit=a.limit); net = dec.net.to(dev)
Z = []
with torch.no_grad():
    for d in st.items:
        e = {v: item_latents(dec, d, v) for v in "cr"}
        p = torch.from_numpy(d["c_pros"].astype("float32"))[None]; en = p[:, 2:]
        true = torch.cat([style_pool((p[:, :1] - st.rest[d["actor"]]) * 4), style_pool(en - en.mean(-1, keepdim=True))], 1)[0]
        Z.append({v: (z.codes.numpy().astype("int16"), z.spk.numpy().copy(), np.concatenate([true.numpy()[:, : z.style.shape[1]], z.style[2:].numpy()]).astype("float32")) for v, z in e.items()})
        for k in list(d):
            if k not in ("c_mel", "actor"): del d[k]
real = [x for x in st.by_actor if x < 5000 and len(st.by_actor[x]) > 1]; syn = [x for x in st.by_actor if x >= 5000 and len(st.by_actor[x]) > 1]
print(len(Z), "clips cached", flush=True)


def batch():
    acts = [*rng.choice(real, a.batch // 2, replace=False), *rng.choice(syn, a.batch - a.batch // 2, replace=False)]; o = {k: [] for k in "cszmr"}
    for x in acts:
        i, j = rng.choice(st.by_actor[x], 2, replace=False); v, u = rng.choice(["c", "r"], 2); m = st.items[i]["c_mel"]; codes, _, sty = Z[i][v]
        T = m.shape[1] // STYLE_POOL * STYLE_POOL; q = STYLE_POOL * int(rng.integers(0, max(1, (T - a.frames) // STYLE_POOL + 1))); n = a.frames
        pad = lambda y, w: np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, w - y.shape[-1])], mode="edge")
        o["m"].append(pad(m[:, q:q + n], n)); o["c"].append(pad(codes[q // 2:(q + n) // 2], n // 2)); o["s"].append(pad(sty[:, q // STYLE_POOL:(q + n) // STYLE_POOL], n // STYLE_POOL))
        o["z"].append(Z[j][u][1]); o["r"].append(st.rest[x])                           # voice from another clip of the same speaker
    f = lambda k, t=torch.float32: torch.as_tensor(np.stack(o[k]) if k != "r" else np.array(o[k])).to(dev, t)
    return f("c", torch.long), f("s"), f("z"), f("m"), f("r")


class Judge(nn.Module):
    """Two-scale patch discriminator with speaker projection."""

    def __init__(self, c=40):
        super().__init__()
        ch = [1, c, 2 * c, 3 * c, 4 * c]
        self.nets = nn.ModuleList(nn.ModuleList(nn.Conv2d(ch[i], ch[i + 1], (5, 3 + 2 * s), (2, 1 + (i % 2)), (2, 1 + s)) for i in range(4)) for s in range(2))
        self.out, self.proj = nn.ModuleList(nn.Conv2d(ch[-1], 1, 3, padding=1) for _ in range(2)), nn.ModuleList(nn.Linear(D_SPK, ch[-1]) for _ in range(2))

    def forward(self, mel, z):
        S, fs = [], []
        for s, (net_, out, proj) in enumerate(zip(self.nets, self.out, self.proj)):
            x = (mel[:, None] + 5) / 2.5
            if s: x = F.avg_pool2d(x, (1, 2))
            for l in net_: x = F.leaky_relu(l(x), .2); fs.append(x)
            S.append((out(x)[:, 0] + (x * proj(z * 8)[:, :, None, None]).sum(1) / x.shape[1] ** .5).float())
        return S, fs


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.words, self.voice, self.o = ConvStack(N_MELS, 192, N_CODES, (2, 1, 1)), ConvStack(N_MELS, 192, 192, (2, 2, 1)), nn.Linear(384, D_SPK)

    def forward(self, m):
        m = (m + 5) / 2.5; h = self.voice(m)
        return self.words(m).transpose(1, 2), F.normalize(self.o(torch.cat([h.mean(-1), h.std(-1)], -1)).float(), dim=-1)


D, C = Judge().to(dev), Critic().to(dev); g = net.dec
for q in net.parameters(): q.requires_grad_(False)
for q in g.parameters(): q.requires_grad_(True)
og, od, oc = torch.optim.AdamW(g.parameters(), 6e-4, betas=(.8, .98), weight_decay=.01), torch.optim.AdamW(D.parameters(), 3e-4, betas=(.5, .9)), torch.optim.AdamW(C.parameters(), 1e-3)
ema, start = {k: v.clone() for k, v in g.state_dict().items()}, 0
if a.resume:
    r = torch.load(a.resume, map_location=dev, weights_only=False); start = r["step"]; ema = r["ema"]
    for m_, k in ((g, "g"), (D, "D"), (C, "C"), (og, "og"), (od, "od"), (oc, "oc")): m_.load_state_dict(r[k])
amp = lambda: torch.autocast(dev, torch.bfloat16); t0 = time.time(); log = {}
hinge = lambda S, sign: sum(F.relu(1 - sign * x).mean() for x in S) / len(S)
for step in range(start, a.steps):
    f = step / a.steps; lr = 6e-4 * min(1, (step - start + 1) / 100) * (.03 + .97 * .5 * (1 + np.cos(np.pi * f)))
    for o in og.param_groups: o["lr"] = float(lr)
    c, s, z, m, rest = batch(); sem = net.sem.vq.lookup(c); swap = step % 3 == 2; perm = torch.randperm(len(z), device=dev); ganning = f > a.gan_from; L = {}
    for q in (*C.parameters(), *D.parameters()): q.requires_grad_(False)
    with amp():
        zz, base = (z[perm], rest[perm]) if swap else (z, rest); y = g(sem, zz, s, base)
        w, v = C(y); L["voice"] = (.6 if step > 300 else 0) * (1 - (v * zz).sum(-1)).mean(); L["words"] = (.15 if step > 300 else 0) * F.cross_entropy(w.float().reshape(-1, N_CODES), c.reshape(-1))
        if not swap:
            L["mel"] = 1.5 * (y - m).abs().mean(); L["harm"] = 1.2 * (fine_structure(y) - fine_structure(m))[:, :80].abs().mean()
        if ganning:
            S, fy = D(y, zz); L["gan"] = -.12 * sum(x.mean() for x in S) / 2
            if not swap:
                with torch.no_grad(): _, fm = D(m, z)
                L["fm"] = .8 * sum((p - q).abs().mean() for p, q in zip(fy, fm)) / len(fm)
    og.zero_grad(); sum(L.values()).backward(); torch.nn.utils.clip_grad_norm_(g.parameters(), 1.); og.step()
    for q in (*C.parameters(), *D.parameters()): q.requires_grad_(True)
    if step % 2 == 0 or step < 400:
        with amp(): w, v = C(m); l = F.cross_entropy(w.float().reshape(-1, N_CODES), c.reshape(-1)) + 2 * (1 - (v * z).sum(-1)).mean()
        oc.zero_grad(); l.backward(); oc.step()
    if ganning or f > a.gan_from - .03:
        with amp(): l = hinge(D(m, z)[0], 1) + hinge(D(y.detach(), zz)[0], -1) + .5 * hinge(D(m, z[perm])[0], -1)
        od.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(D.parameters(), 1.); od.step(); L["judge"] = l
    with torch.no_grad():
        for k, v in g.state_dict().items(): ema[k].lerp_(v, .002) if step > 500 else ema[k].copy_(v)
    for k, v in L.items(): log.setdefault(k, []).append(float(v.detach()))
    if step % 200 == 0 or step == a.steps - 1:
        print(json.dumps(dict(step=step, min=round((time.time() - t0) / 60, 1), **{k: round(float(np.mean(v[-60:])), 4) for k, v in log.items()})), flush=True)
    if (step + 1) % 1000 == 0 or step == a.steps - 1:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
        for k, v in ema.items(): ck["model"]["dec." + k] = v.cpu().clone()
        torch.save(ck, Path(a.ckpt).with_name("fmad_dec.pt"))
        torch.save(dict(step=step + 1, ema=ema, **{k: m_.state_dict() for m_, k in ((g, "g"), (D, "D"), (C, "C"), (og, "og"), (od, "od"), (oc, "oc"))}), Path(a.ckpt).with_name("dec_resume.pt"))
print("done")
