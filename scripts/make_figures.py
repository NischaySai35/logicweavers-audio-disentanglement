"""Turn results/*.json into the figures used in the report. Every number comes from the JSON files."""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results/metrics.json").read_text()); A = ROOT / "results/ablation.json"
AB = json.loads(A.read_text()) if A.exists() else None
out = ROOT / "docs/figures"; out.mkdir(parents=True, exist_ok=True)
INK, SOFT = "#1d2148", "#5b6189"
C = dict(sem="#2b56d6", spk="#c42a68", style="#a65f00", bg="#0b7a67")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": "#c9cfe3", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
seq = LinearSegmentedColormap.from_list("s", ["#f4f6fc", "#8ea2e6", "#1d2148"])
pct = lambda v: f"{int(v * 100 + .5)}%"
Z = dict(sem="Z_sem (words)", spk="Z_spk (voice)", style="Z_style (expression)", bg="Z_bg (place)", raw="undivided features")
F = dict(content="Sentence", speaker="Speaker ID", gender="Gender", emotion="Emotion", scene="Scene")


def heat(ax, M, rows, cols, text, vmax=1.0):
    ax.imshow(M, cmap=seq, vmin=0, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, text[i][j], ha="center", va="center", color="white" if M[i, j] > .5 * vmax else INK, fontsize=12)
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)


# 1 probe matrix: how far above chance (0) towards perfect (1)
zs = ["sem", "spk", "style", "bg", "raw"]
acc = np.array([[R["probes"][f][z]["acc"] for f in F] for z in zs]); ch = np.array([R["chance"][f] for f in F])
fig, ax = plt.subplots(figsize=(9, 4.2))
heat(ax, np.clip((acc - ch) / (1 - ch), 0, 1), [Z[z] for z in zs], [f"{F[f]}\nchance {pct(R['chance'][f])}" for f in F], [[pct(v) for v in r] for r in acc])
ax.axhline(3.5, color="white", lw=6); ax.set_title("Linear-probe accuracy on unseen speakers (shade: gain over chance)", loc="left", pad=12)
fig.savefig(out / "probe_matrix.png"); plt.close(fig)
# 2 swap matrix
if "swap_matrix" in R:
    k = ["content", "speaker", "style", "scene"]; n = dict(content="Words", speaker="Voice", style="Expression", scene="Place")
    M = np.array([[R["swap_matrix"][a][b] for b in k] for a in k])
    fig, ax = plt.subplots(figsize=(6.6, 4.2)); heat(ax, M, [f"Swap {n[a].lower()}" for a in k], [n[b] for b in k], [[pct(v) for v in r] for r in M])
    ax.set_title("Share of edited clips that follow the donor", loc="left", pad=12); fig.savefig(out / "swap_matrix.png"); plt.close(fig)
# 3 T60
if "rir" in R:
    s = R["rir"]["scatter"]; fig, ax = plt.subplots(figsize=(5, 4.6)); sc = np.array(s["scene"])
    for q, c, m in (("room", "#2b56d6", "o"), ("hall", "#0b7a67", "^")):
        ax.scatter(np.array(s["true"])[sc == q], np.array(s["est"])[sc == q], s=26, c=c, marker=m, alpha=.6, lw=0, label=f"small {q}" if q == "room" else "large hall")
    ax.plot([0, 2.4], [0, 2.4], color=SOFT, lw=1); ax.set(xlabel="True T60 at 1 kHz (s)", ylabel="T60 decoded from Z_bg (s)", xlim=(0, 2.4), ylim=(0, 2.4))
    ax.legend(frameon=False); fig.savefig(out / "t60.png"); plt.close(fig)
# 4 ablation
if AB:
    fig, ax = plt.subplots(figsize=(8, 3.8)); lab, w = [], .38
    pairs = [("content", "style"), ("gender", "style"), ("speaker", "style"), ("scene", "style"), ("emotion", "spk"), ("scene", "spk"), ("speaker", "sem"), ("emotion", "sem"), ("scene", "sem")]
    for i, (f, z) in enumerate(pairs):
        for x, S, c in ((i - w / 2, AB, "#b7bedb"), (i + w / 2, R, C[z])):
            ax.bar(x, S["probes"][f][z]["acc"], w * .92, color=c)
        ax.plot([i - .45, i + .45], [R["chance"][f]] * 2, color=INK, lw=1.6); lab.append(f"{F[f].split()[0].lower()}\nin {Z[z].split()[0]}")
    ax.set_xticks(range(len(pairs)), lab, fontsize=9); ax.set_ylabel("Probe accuracy (lower is better)"); ax.yaxis.grid(True, color="#e6e9f3"); ax.set_axisbelow(True)
    ax.set_title("Leakage without (grey) and with suppression (colour); line = chance", loc="left"); fig.savefig(out / "leakage_ablation.png"); plt.close(fig)
print("figures in", out)
