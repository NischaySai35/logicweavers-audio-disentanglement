import torch
import torch.nn.functional as F


def distance_correlation(x, y):
    """Bias-corrected distance correlation (Szekely & Rizzo 2014). 0 = independent, 1 = identical up to rotation."""
    n = len(x)

    def centred(a):
        a = a.float()
        d = ((a[:, None] - a[None]).pow(2).sum(-1) + 1e-6).sqrt()
        d = d * (1 - torch.eye(n, device=a.device))
        r = d.sum(1, keepdim=True) / (n - 2)
        return (d - r - r.T + d.sum() / ((n - 1) * (n - 2))) * (1 - torch.eye(n, device=a.device))
    A, B = centred(x), centred(y)
    return (A * B).sum() / ((A * A).sum() * (B * B).sum() + 1e-9).sqrt()


def same_speaker_contrastive(z, spk, t=.1):
    """Pull clips of one (anonymous) speaker together. Needs only 'same file owner', no identity or gender."""
    s = z @ z.T / t
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    pos = (spk[:, None] == spk[None]) & ~eye
    logp = s.masked_fill(eye, -1e4).log_softmax(-1)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


def stat_pool(x):                       # (B, C, T) -> (B, 2C)
    return torch.cat([x.mean(-1), x.std(-1)], -1)


def cos_loss(a, b):
    return (1 - F.cosine_similarity(a, b, dim=-1)).mean()
