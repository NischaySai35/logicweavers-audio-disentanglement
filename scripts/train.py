"""Weakly-supervised training. No gender, emotion or transcript label is ever read.
What the objectives may use: which clips share a speaker, and the parameters of rooms we simulated ourselves.
    python scripts/train.py --steps 12000 --out checkpoints/fmad.pt
    python scripts/train.py --no-disentangle ...      # ablation: same network, no leakage suppression, no swap cycle
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.data import Store
from fmad.losses import cos_loss, distance_correlation, same_speaker_contrastive, stat_pool
from fmad.model import FMAD, Adversaries, Critics, MelDiscriminator, coarse_spectrum, fine_structure, grl, style_pool

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--out", default="checkpoints/fmad.pt")
ap.add_argument("--dim", type=int, default=224); ap.add_argument("--depth", type=int, default=7)
ap.add_argument("--speakers", type=int, default=16); ap.add_argument("--decode", type=int, default=16); ap.add_argument("--frames", type=int, default=160)
ap.add_argument("--lr", type=float, default=1.2e-3); ap.add_argument("--gan-from", type=float, default=.55)
ap.add_argument("--no-disentangle", action="store_true"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--time-limit", type=float, default=0, help="minutes; the schedule adapts to it")
ap.add_argument("--init", default="", help="continue from a checkpoint"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--cache", default=None)
a = ap.parse_args()
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
tr, va = Store("train", a.cache, a.limit), Store("val", a.cache, a.limit)
print(f"{len(tr)} train clips, {len(tr.by_actor)} speakers | {len(va)} val clips | {dev}", flush=True)

net, crit, adv, disc = FMAD(a.dim, a.depth).to(dev), Critics().to(dev), Adversaries().to(dev), MelDiscriminator().to(dev)
if a.init: net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)["model"], strict=False)
m, s = tr.room_stats(); net.bg.p_mean.copy_(torch.tensor(m)); net.bg.p_std.copy_(torch.tensor(s))
print("params", sum(p.numel() for p in net.parameters()) / 1e6, "M", flush=True)
opt = torch.optim.AdamW(net.parameters(), a.lr, betas=(.9, .98), weight_decay=.01)
opt_aux = torch.optim.AdamW([*crit.parameters(), *adv.parameters()], 1.5e-3, betas=(.9, .98))
opt_d = torch.optim.AdamW(disc.parameters(), 4e-4, betas=(.5, .9))
ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
amp = lambda: torch.autocast(dev, torch.bfloat16)
log, t0, prog = [], time.time(), 0.0


def forward(b, p, n_dec, cycle=True):
    """Encode every clip twice (dry view, in-room view of the same words), decode a random subset."""
    L, B = {}, len(b["scene"])
    both = lambda k: torch.cat([b["c_" + k], b["r_" + k]])
    twice = lambda x: torch.cat([x, x])
    e = net.encode(both("units"), both("mel"), both("pros"), both("spk"), twice(b["mask"]))
    scene = torch.cat([torch.zeros_like(b["scene"]), b["scene"]])
    room = (both("room") - net.bg.p_mean) / net.bg.p_std
    rest, rest_spec = twice(b["rest"]), twice(b["rest_spec"])
    # ---- measured signal statistics of the dry clip (targets for style, nuisances for everything else)
    lf0, en = b["c_pros"][:, :1], b["c_pros"][:, 2:]
    tgt0, tgt1 = twice(style_pool((lf0 - b["rest"][:, None, None]) * 4)), twice(style_pool(en - en.mean(-1, keepdim=True)))
    effort = twice(coarse_spectrum(b["c_mel"], en) - b["rest_spec"])
    hist = torch.zeros(B, 256, device=scene.device).scatter_add_(1, e["codes"][:B], torch.ones_like(e["codes"][:B], dtype=torch.float))
    hist = twice(hist / hist.sum(1, keepdim=True))
    expected = adv.sem2spec(hist * 16)                          # part of the spectrum explained by the words alone
    L["w2s"] = F.smooth_l1_loss(expected, effort)               # (trains only this helper)
    effort = (effort - expected).detach()
    how = torch.cat([tgt0.mean(-1), tgt0.std(-1), tgt1.std(-1), twice(en).mean(-1) + 3.5, effort], -1)
    # ---- each latent gets its own physically matched target
    clean = twice(net.sem.norm(b["c_units"]).detach())
    L["sem"] = F.smooth_l1_loss(net.sem.units_from(e["sem"]), clean) * 4 + .25 * e["commit"]
    room_logits = F.normalize(e["pre"][B:].float(), dim=-1) @ net.sem.vq.book.T / .1       # same words in a room -> same codes
    L["same"] = .7 * F.cross_entropy(room_logits.reshape(-1, room_logits.shape[-1]), e["codes"][:B].reshape(-1))
    L["spk"] = .4 * same_speaker_contrastive(e["spk"], twice(b["actor"]))
    L["rest"] = 4 * (e["base"] - rest).abs().mean() + .5 * (e["timbre"] - rest_spec).abs().mean()
    sty = stat_pool(e["style"])
    L["sty"] = F.smooth_l1_loss(e["style"][:, :1], tgt0) + F.smooth_l1_loss(e["style"][:, 1:2], tgt1) \
        + F.smooth_l1_loss(net.style.to_effort(stat_pool(e["style"][:, 2:])), effort) + (e["style"][:B] - e["style"][B:]).abs().mean()
    pred = (net.bg.params(F.one_hot(scene, 4).float(), e["bg_res"]) - net.bg.p_mean) / net.bg.p_std
    L["bg"] = F.smooth_l1_loss(pred, room) + .4 * F.cross_entropy(e["bg_logits"], scene)
    # ---- reconstruction of the dry speech from the three speech latents
    k = torch.randperm(2 * B, device=scene.device)[:n_dec]
    y = twice(b["c_mel"])[k]
    voice_of = k if a.no_disentangle else k ^ 1                 # voice taken from ANOTHER clip of the same speaker, so Z_spk
    # can only hold what those two clips share. Pitch and energy are teacher-forced so the decoder learns to obey them exactly.
    forced = torch.cat([tgt0, tgt1, e["style"][:, 2:]], 1)
    mel = net.decode(e["sem"][k].detach(), e["spk"][voice_of], forced[k], rest[k])
    L["mel"] = 1.5 * (mel - y).abs().mean()
    L["harm"] = 1.2 * (fine_structure(mel) - fine_structure(y))[:, :80].abs().mean()      # get the harmonics right, not just the envelope
    out = dict(e=e, mel=mel, y=y, scene=scene)
    if a.no_disentangle:
        return L, out
    # ---- leakage suppression: adversaries behind gradient reversal
    lam = min(1., p * 5)
    dvec, where = twice(b["dvec"]), room[:, :6]
    ce = lambda q: -(hist * q.log_softmax(-1)).sum(1).mean()
    sem = stat_pool(F.normalize(e["pre"].float(), dim=-1).transpose(1, 2)) * 4; g = lambda x, s: grl(x, s * lam)
    L["adv"] = cos_loss(adv.sem2spk(g(sem, .2)), dvec) + cos_loss(adv.sty2spk(g(sty, 1.5)), dvec) + .5 * cos_loss(adv.bg2spk(g(e["bg_res"], 1)), dvec) \
        + F.smooth_l1_loss(adv.spk2sty(g(e["spk"], 1.5)), how) + F.smooth_l1_loss(adv.sem2sty(g(sem, .15)), how) \
        + F.smooth_l1_loss(adv.spk2room(g(e["spk"], 1.5)), where) + F.smooth_l1_loss(adv.sem2room(g(sem, .3)), where) \
        + F.smooth_l1_loss(adv.sty2room(g(sty, 2)), where) + .3 * (ce(adv.spk2sem(g(e["spk"], 1))) + ce(adv.sty2sem(g(sty, 1))))
    pairs = [(e["spk"], how), (e["spk"], where), (e["spk"], sty), (e["spk"], e["bg_res"]), (sty, e["bg_res"]), (sty, where), (sty, dvec),
             (e["bg_res"], dvec), (sem, where), (e["spk"], hist), (sty, hist)]
    L["dcor"] = .25 * lam * sum(distance_correlation(u, v).clamp(min=0) for u, v in pairs)
    # ---- swap cycle: exchange one latent, decode, re-encode, everything else must stay put
    if p > .08 and cycle:
        j = k[torch.randperm(n_dec, device=k.device)]
        voice = bool(torch.rand(()) < .6)
        zs, zt = (e["spk"][j], e["style"][k]) if voice else (e["spk"][k], e["style"][j])
        x = net.decode(e["sem"][k].detach(), zs, zt)
        c, s_, r = crit(x)
        want = torch.stack([(net.spk.pitch(zs)[:, None] + zt[:, 0] / 4 - 5.1) * 3, zt[:, 1]], 1).detach()
        L["cyc"] = .25 * F.cross_entropy(c.reshape(-1, c.shape[-1]), e["codes"][k].reshape(-1)) \
            + cos_loss(s_, zs.detach()) + .7 * F.smooth_l1_loss(r[..., :want.shape[-1]], want)
        out["swap"] = x
    return L, out


def critic_loss(b, e):
    c, k, r = crit(b["c_mel"])
    lf = style_pool(b["c_pros"][:, :1] - 5.1)[:, 0] * 3
    en = b["c_pros"][:, 2:]; en = style_pool(en - en.mean(-1, keepdim=True))[:, 0]
    want = torch.stack([lf, en], 1)
    return .5 * F.cross_entropy(c.reshape(-1, c.shape[-1]), e["codes"][:len(c)].reshape(-1)) + cos_loss(k, e["spk"][:len(c)].detach()) \
        + F.smooth_l1_loss(r[..., :want.shape[-1]], want)


@torch.no_grad()
def validate():
    net.eval(); r = np.random.default_rng(1); acc = {}
    for _ in range(4 if len(va) else 0):
        b = va.batch(r, 6, 4, a.frames, dev)
        with amp(): L, o = forward(b, 0.0, 16)
        for k in ("mel", "bg", "sty", "rest", "sem"):
            acc[k] = acc.get(k, 0) + L[k].item() / 4
        acc["scene"] = acc.get("scene", 0) + (o["e"]["bg_logits"].argmax(-1) == o["scene"]).float().mean().item() / 4
    net.train(); return acc


step = 0
while True:
    prog = step / a.steps if not a.time_limit else max(step / a.steps, (time.time() - t0) / 60 / a.time_limit)
    if prog >= 1:
        break
    lr = a.lr * min(1, step / 200) * (.02 + .98 * .5 * (1 + np.cos(np.pi * prog)))
    for g in opt.param_groups: g["lr"] = lr
    b = tr.batch(rng, a.speakers, 2, a.frames, dev)
    for q in crit.parameters(): q.requires_grad_(False)
    with amp(): L, o = forward(b, prog, a.decode, step % 3 == 0)
    gan = prog > a.gan_from
    if gan:
        fakes = o["swap"] if "swap" in o and step % 6 == 0 else o["mel"]
        s_f, f_f = disc(fakes)
        L["gan"] = .15 * (1 - s_f).pow(2).mean()
        if fakes is o["mel"]:
            with torch.no_grad(): _, f_r = disc(o["y"])
            L["fm"] = .3 * sum((x - y).abs().mean() for x, y in zip(f_f, f_r))
    opt.zero_grad(set_to_none=True); opt_aux.zero_grad(set_to_none=True)
    sum(L.values()).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    for q in crit.parameters(): q.requires_grad_(True)
    if not a.no_disentangle and step % 3 != 0:
        crit.zero_grad(set_to_none=True); critic_loss({k: v[:a.decode] for k, v in b.items()}, {k: v[:a.decode] for k, v in o["e"].items() if k in ("codes", "spk")}).backward()
    opt_aux.step()
    if gan:
        s_r, _ = disc(o["y"]); s_f, _ = disc(fakes.detach())
        opt_d.zero_grad(); ((1 - s_r).pow(2).mean() + s_f.pow(2).mean()).backward(); opt_d.step()
    with torch.no_grad():
        for k, v in net.state_dict().items():
            ema[k].lerp_(v, .003) if v.is_floating_point() and step > 300 else ema[k].copy_(v)
        ema["sem.vq.book"].copy_(net.sem.vq.book)
    if step % 100 == 0:
        row = dict(step=step, min=round((time.time() - t0) / 60, 1), codes=int(o["e"]["codes"].unique().numel()),
                   **{k: round(v.item(), 4) for k, v in L.items()})
        if step % 500 == 0: row["val"] = {k: round(v, 4) for k, v in validate().items()}
        log.append(row); print(json.dumps(row), flush=True)
    step += 1
    if step % 1000 == 0:
        torch.save(dict(model=ema, cfg=net.cfg, step=step, args=vars(a)), a.out)
net.load_state_dict(ema); print("final val", validate())
torch.save(dict(model=ema, cfg=net.cfg, step=step, args=vars(a)), a.out)
Path(a.out).with_suffix(".log.json").write_text(json.dumps(log))
print("saved", a.out, step, "steps", round((time.time() - t0) / 60, 1), "min")
