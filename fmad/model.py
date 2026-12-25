"""The factor-matched asymmetric latent split.

    Z_sem    discrete    (T/50Hz) code indices, 256-entry codebook
    Z_spk    continuous  64-d unit vector, one per utterance
    Z_style  continuous  8 channels at 25 Hz (ch0 pitch deviation, ch1 energy, ch2-7 learned)
    Z_bg     hybrid      1 of 4 scene codes + 8-d continuous residual
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import D_BG, D_SEM, D_SPK, D_STYLE, HOP, N_CODES, N_MELS, N_ROOM_PARAMS, N_SPEC, SCENES, SR, STYLE_POOL


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grl(x, lam=1.0):
    return GradReverse.apply(x, lam)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class ConvStack(nn.Module):
    """Small residual 1-D conv stack; `strides` downsample."""

    def __init__(self, i, h, o, strides=(1, 1, 1), k=5):
        super().__init__()
        self.inp = nn.Conv1d(i, h, 1)
        self.convs = nn.ModuleList(nn.Conv1d(h, h, k, s, k // 2) for s in strides)
        self.norms = nn.ModuleList(nn.GroupNorm(1, h) for _ in strides)
        self.strides = strides
        self.out = nn.Conv1d(h, o, 1)

    def forward(self, x):
        x = self.inp(x)
        for c, n, s in zip(self.convs, self.norms, self.strides):
            y = F.gelu(n(c(x)))
            x = x + y if s == 1 else y
        return self.out(x)


# ------------------------------------------------------------------ Z_sem
class VectorQuantizer(nn.Module):
    """Cosine codebook with EMA updates and dead-code revival."""

    def __init__(self, n=N_CODES, d=D_SEM, decay=0.97):
        super().__init__()
        self.decay = decay
        self.register_buffer("book", F.normalize(torch.randn(n, d), dim=-1))
        self.register_buffer("usage", torch.ones(n))
        self.register_buffer("ready", torch.tensor(False))

    def lookup(self, idx):
        return self.book[idx]

    def forward(self, z):                                   # (B, T, d)
        z = F.normalize(z.float(), dim=-1)
        flat = z.reshape(-1, z.shape[-1])
        if self.training and not self.ready:
            self.book.copy_(flat[torch.randint(len(flat), (len(self.book),))].detach())
            self.ready.fill_(True)
        idx = (flat @ self.book.T).argmax(-1)
        q = self.book[idx].view_as(z)
        if self.training:
            with torch.no_grad():
                n = torch.zeros_like(self.usage).index_add_(0, idx, torch.ones_like(idx, dtype=z.dtype))
                s = torch.zeros_like(self.book).index_add_(0, idx, flat)
                hit = n > 0
                new = F.normalize(s[hit] / n[hit, None], dim=-1)
                self.book[hit] = F.normalize(self.decay * self.book[hit] + (1 - self.decay) * new, dim=-1)
                self.usage.mul_(.99).add_(n, alpha=.01)
                dead = (self.usage < .03).nonzero()[:, 0]
                if len(dead):
                    self.book[dead] = flat[torch.randint(len(flat), (len(dead),))]
                    self.usage[dead] = 1.0
        commit = (z - q.detach()).pow(2).sum(-1).mean()
        return z + (q - z).detach(), idx.view(z.shape[:-1]), commit


class Context(nn.Module):
    """Residual look-around (dilated, +-0.4 s): lets the encoder infer the clean sound under echo and noise."""

    def __init__(self, d=256, dilations=(1, 2, 4)):
        super().__init__()
        self.dw = nn.ModuleList(nn.Conv1d(d, d, 7, padding=3 * r, dilation=r, groups=d) for r in dilations)
        self.pw = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 384), nn.GELU(), nn.Linear(384, d)) for _ in dilations)
        for p in self.pw:
            nn.init.zeros_(p[-1].weight); nn.init.zeros_(p[-1].bias)

    def forward(self, x):                                       # (B, T, d)
        for a, b in zip(self.dw, self.pw):
            x = x + b(a(x.transpose(1, 2)).transpose(1, 2))
        return x


class SemanticEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.context = Context()
        self.net = ConvStack(256, 192, D_SEM, (1, 1), k=3)
        self.vq = VectorQuantizer()
        self.recon = ConvStack(D_SEM, 192, 256, (1, 1), k=3)    # codes -> clean backbone units

    def forward(self, units):                                   # (B, T, 256)
        z = self.net(self.context(self.norm(units)).transpose(1, 2)).transpose(1, 2)
        q, idx, commit = self.vq(z)
        return q, idx, commit, z

    def units_from(self, q):
        return self.recon(q.transpose(1, 2)).transpose(1, 2)


# ------------------------------------------------------------------ Z_spk
class SpeakerEncoder(nn.Module):
    """Attentive temporal pooling over frozen d-vector states -> unit hypersphere."""

    def __init__(self):
        super().__init__()
        self.att = mlp(256, 64, 1)
        self.net = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, D_SPK))
        self.baseline = mlp(D_SPK, 96, 1 + N_SPEC)              # resting pitch (log Hz) and resting timbre

    def forward(self, frames, mask):                            # (B, n, 256), (B, n)
        w = self.att(frames).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1)
        return F.normalize(self.net(F.normalize((w[..., None] * frames).sum(1), dim=-1) * 16), dim=-1)

    def resting(self, z):
        b = self.baseline(z)
        return 5.1 + .4 * b[:, 0], b[:, 1:]

    def pitch(self, z):
        return self.resting(z)[0]


# ------------------------------------------------------------------ Z_style
def style_pool(x):
    return F.avg_pool1d(x, STYLE_POOL, STYLE_POOL, ceil_mode=True, count_include_pad=False)


def coarse_spectrum(mel, energy):
    """Loudness-free average spectrum over the louder half of the clip, in 16 coarse bands."""
    w = (energy > energy.mean(-1, keepdim=True)).to(mel.dtype)
    m = (mel * w).sum(-1) / w.sum(-1).clamp(min=1)
    m = m.view(len(m), N_SPEC, -1).mean(-1)
    return m - m.mean(-1, keepdim=True)


class StyleEncoder(nn.Module):
    """Prosodic residual: pitch and timbre are measured relative to the speaker's own resting values."""

    def __init__(self):
        super().__init__()
        self.net = ConvStack(N_MELS + 3 + N_SPEC, 128, D_STYLE, (2, 2, 1, 1), k=5)
        self.to_effort = nn.Linear(2 * (D_STYLE - 2), N_SPEC)   # residual channels must explain vocal effort

    def forward(self, mel, pros, base, timbre):                 # pros = lf0, voiced, energy
        d = (coarse_spectrum(mel, pros[:, 2:]) - timbre)[..., None].expand(-1, -1, mel.shape[-1])
        m = (mel - mel.mean(-1, keepdim=True)) / (mel.std(-1, keepdim=True) + 1e-3)
        dev = ((pros[:, :1] - base[:, None, None]) * 4).clamp(-4, 4)
        e = pros[:, 2:] - pros[:, 2:].mean(-1, keepdim=True)
        z = self.net(torch.cat([m, dev, pros[:, 1:2], e, d], 1))
        res = torch.tanh(z[:, 2:])
        if self.training:
            res = res + .15 * torch.randn_like(res)             # information bottleneck
        return torch.cat([z[:, :2], res], 1)                    # (B, 8, T/4)


# ------------------------------------------------------------------ Z_bg
class BackgroundEncoder(nn.Module):
    """Discrete scene code + continuous residual, decoded into physical room parameters."""

    def __init__(self):
        super().__init__()
        self.net = ConvStack(N_MELS, 160, 160, (2, 2, 2), k=5)
        self.head = nn.Sequential(nn.Linear(480, 160), nn.GELU())
        self.code = nn.Linear(160, len(SCENES))
        self.res = nn.Linear(160, D_BG)
        self.emb = nn.Embedding(len(SCENES), 16)
        self.to_params = nn.Sequential(nn.Linear(16 + D_BG, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(),
                                       nn.Linear(128, N_ROOM_PARAMS))
        self.register_buffer("p_mean", torch.zeros(N_ROOM_PARAMS))
        self.register_buffer("p_std", torch.ones(N_ROOM_PARAMS))

    def forward(self, mel):
        h = self.net((mel + 5) / 2.5)
        q = torch.quantile(h, .1, dim=-1) if h.shape[-1] > 1 else h[..., 0]   # quiet frames reveal the noise floor
        h = self.head(torch.cat([h.mean(-1), h.std(-1), q], -1))
        return self.code(h), torch.tanh(self.res(h))

    def params(self, code, res):
        """code: (B,) long or (B, 4) soft weights."""
        e = self.emb(code) if code.dim() == 1 else code @ self.emb.weight
        return self.to_params(torch.cat([e, res], -1)) * self.p_std + self.p_mean


# ------------------------------------------------------------------ decoder
class Block(nn.Module):
    def __init__(self, d, dil=1):
        super().__init__()
        self.dw = nn.Conv1d(d, d, 7, padding=3 * dil, dilation=dil, groups=d)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.ada = nn.Linear(D_SPK, 2 * d)
        self.a, self.b = nn.Linear(d, 3 * d), nn.Linear(3 * d, d)
        self.g = nn.Parameter(torch.full((d,), .1))

    def forward(self, x, spk):                                  # x (B, d, T)
        y = self.norm(self.dw(x).transpose(1, 2))
        s, t = self.ada(spk * 8).chunk(2, -1)
        y = self.b(F.gelu(self.a(y * (1 + s[:, None]) + t[:, None])))
        return x + (self.g * y).transpose(1, 2)


def fine_structure(logmel):
    """Remove the smooth spectral envelope (22 cepstral terms), keep the harmonics."""
    k = torch.arange(N_MELS, device=logmel.device, dtype=torch.float32)
    D = torch.cos(torch.pi / N_MELS * (k + .5) * torch.arange(22, device=logmel.device)[:, None]) * (2 / N_MELS) ** .5   # DCT-II
    D[0] *= .5 ** .5
    return logmel - D.T @ (D @ logmel)


def harmonic_template(lf0):
    """log-F0 (B, T) -> (B, 128, T) harmonic fine structure of a pulse train at exactly that pitch (no gradient)."""
    from .audio import log_mel
    with torch.no_grad(), torch.autocast(lf0.device.type, enabled=False):
        f = F.interpolate(lf0.float().exp()[:, None], scale_factor=HOP, mode="linear", align_corners=False)[:, 0]
        ph = torch.cumsum(f / SR, -1)
        pulse = torch.diff(torch.floor(ph), dim=-1, prepend=torch.zeros_like(ph[:, :1])) * .6
        return fine_structure(log_mel(pulse + .004 * torch.randn_like(pulse))).clamp(-2.5, 2.5)


class MelDecoder(nn.Module):
    """(Z_sem, Z_spk, Z_style) -> dry log-mel. The room is added later, physically."""

    def __init__(self, d=256, n=8):
        super().__init__()
        self.sem = nn.Conv1d(D_SEM, d, 3, padding=1)
        self.sty = nn.Conv1d(D_STYLE - 1, d, 1)
        self.register_buffer("grid", torch.linspace(4.2, 6.4, 48))
        self.f0 = nn.Conv1d(48, d, 1)
        self.spk = nn.Linear(D_SPK, d)
        self.blocks = nn.ModuleList(Block(d, 1 + i % 3) for i in range(n))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, N_MELS)
        self.gate = nn.Linear(d, N_MELS)                        # how voiced is each band right now?
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, sem, spk, style, base):                   # sem (B, T50, d)
        n = sem.shape[1] * 2
        s = F.interpolate(sem.transpose(1, 2), size=n, mode="nearest")
        st = F.interpolate(style, size=n, mode="linear", align_corners=False)
        lf0 = base[:, None] + st[:, 0] / 4
        f = torch.exp(-((lf0[:, None] - self.grid[None, :, None]) / .05) ** 2)
        x = self.sem(s) + self.sty(st[:, 1:]) + self.f0(f) + self.spk(spk * 8)[..., None]
        for b in self.blocks:
            x = b(x, spk)
        h = self.norm(x.transpose(1, 2))
        env, gate = self.out(h).float().transpose(1, 2) * 2.5 - 5, torch.sigmoid(self.gate(h).float()).transpose(1, 2)
        return env + gate * harmonic_template(lf0.detach())


# ------------------------------------------------------------------ full model
class FMAD(nn.Module):
    def __init__(self, dim=256, depth=8):
        super().__init__()
        self.cfg = dict(dim=dim, depth=depth)
        self.sem, self.spk = SemanticEncoder(), SpeakerEncoder()
        self.style, self.bg = StyleEncoder(), BackgroundEncoder()
        self.dec = MelDecoder(dim, depth)

    def encode(self, units, mel, pros, frames, mask):
        q, idx, commit, pre = self.sem(units)
        zs = self.spk(frames, mask)
        base, timbre = self.spk.resting(zs)
        st = self.style(mel, pros, base.detach(), timbre.detach())
        logits, res = self.bg(mel)
        return dict(sem=q, codes=idx, commit=commit, pre=pre, spk=zs, base=base, timbre=timbre, style=st, bg_logits=logits, bg_res=res)

    def decode(self, sem, spk, style, base=None):
        return self.dec(sem, spk, style, self.spk.pitch(spk) if base is None else base)


# ------------------------------------------------------------------ training-only helpers
class Critics(nn.Module):
    """Mel-domain re-encoders for swap-cycle consistency. Trained on real speech only."""

    def __init__(self):
        super().__init__()
        self.content = ConvStack(N_MELS, 192, N_CODES, (2, 1, 1), k=5)
        self.speaker = ConvStack(N_MELS, 160, 160, (2, 2, 1), k=5)
        self.spk_out = nn.Linear(320, D_SPK)
        self.prosody = ConvStack(N_MELS, 128, 2, (2, 2, 1, 1), k=5)

    def forward(self, mel):
        m = (mel + 5) / 2.5
        h = self.speaker(m)
        return (self.content(m).transpose(1, 2),
                F.normalize(self.spk_out(torch.cat([h.mean(-1), h.std(-1)], -1)), dim=-1),
                self.prosody(m))


class Adversaries(nn.Module):
    """Gradient-reversal probes. Targets are other latents or measured signal statistics, never human labels."""

    def __init__(self):
        super().__init__()
        self.sem2spk, self.sty2spk, self.bg2spk = mlp(2 * D_SEM, 128, 256), mlp(2 * D_STYLE, 128, 256), mlp(D_BG, 64, 256)
        self.spk2sty, self.spk2room = mlp(D_SPK, 128, 4 + N_SPEC), mlp(D_SPK, 128, 6)
        self.spk2sem, self.sty2sem = mlp(D_SPK, 128, 256), mlp(2 * D_STYLE, 128, 256)
        self.sem2sty, self.sem2room = mlp(2 * D_SEM, 128, 4 + N_SPEC), mlp(2 * D_SEM, 128, 6)
        self.sty2room = mlp(2 * D_STYLE, 128, 6)
        self.sem2spec = nn.Linear(256, N_SPEC)


class MelDiscriminator(nn.Module):
    """Small patch discriminator: keeps the mel sharp so the frozen vocoder sounds natural."""

    def __init__(self, c=32):
        super().__init__()
        ch = [1, c, 2 * c, 2 * c, 4 * c]
        self.net = nn.ModuleList(nn.Conv2d(ch[i], ch[i + 1], (5, 3), (2, 2 if i % 2 else 1), (2, 1)) for i in range(4))
        self.out = nn.Conv2d(ch[-1], 1, 3, padding=1)

    def forward(self, mel):
        x, feats = (mel[:, None] + 5) / 2.5, []
        for l in self.net:
            x = F.leaky_relu(l(x), .2); feats.append(x)
        return self.out(x), feats
