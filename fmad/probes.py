"""Linear probes and block-level disentanglement metrics."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

FACTORS = ["content", "speaker", "gender", "emotion", "scene"]
LATENTS = ["sem", "spk", "style", "bg"]
OWNER = dict(content="sem", speaker="spk", gender="spk", emotion="style", scene="bg")


def fit(X, y, C=.3):
    mu, sd = X.mean(0), X.std(0) + 1e-3
    m = LogisticRegression(C=C, max_iter=600).fit((X - mu) / sd, y)
    return m, mu, sd


def score(X, y, Xt, yt, C=.3):
    m, mu, sd = fit(X, y, C)
    P = m.predict_proba((Xt - mu) / sd); pred = m.classes_[P.argmax(1)]
    return dict(acc=float((pred == yt).mean()), f1=float(f1_score(yt, pred, average="macro")),
                ce=float(log_loss(yt, np.clip(P, 1e-6, 1), labels=m.classes_)))


def cv_score(X, y, k=5):
    r = [score(X[a], y[a], X[b], y[b]) for a, b in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y)]
    return {q: float(np.mean([v[q] for v in r])) for q in r[0]}


def chance(y):
    _, n = np.unique(y, return_counts=True)
    return float(n.max() / n.sum())


def entropy(y):
    _, n = np.unique(y, return_counts=True); p = n / n.sum()
    return float(-(p * np.log(p)).sum())


def mig_sap(table, H):
    """table[factor][latent] = probe scores. MI is the usual variational bound H(y) - CE(probe).

    MIG = (best MI - runner-up MI) / H(y);  SAP = best accuracy - runner-up accuracy.
    Computed over the four latent blocks. Positive credit is given only if the best block is the intended owner."""
    mig, sap, mi = {}, {}, {}
    for f, row in table.items():
        I = {z: max(0., H[f] - row[z]["ce"]) / H[f] for z in LATENTS}
        o = OWNER[f]; rest = [z for z in LATENTS if z != o]
        mi[f] = I
        mig[f] = I[o] - max(I[z] for z in rest)
        sap[f] = row[o]["acc"] - max(row[z]["acc"] for z in rest)
    return mig, sap, mi
