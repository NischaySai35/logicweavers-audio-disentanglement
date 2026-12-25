"""Every probe listed in Problem Statement 3, on speakers, rooms, noises and two sentences unseen in training.
    python scripts/evaluate.py --ckpt checkpoints/fmad.pt --whisper <dir> --sv <onnx> --out results/metrics.json
    python scripts/evaluate.py --ckpt checkpoints/ablation.pt --probes-only --out results/ablation.json
External judges (never used in training): Whisper base.en for words, CAM++ (WeSpeaker) for voices.
"""
import argparse, json, sys, time, zlib
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.audio import load_wav, log_mel, normalise, prosody
from fmad.config import DATA, EMOTION_WORDS, HELD_OUT_SENTENCES, ROOT, SCENES, SENT_IDS, SENTENCES, SR
from fmad.data import Store
from fmad.extract import item_latents, latent_table
from fmad.losses import distance_correlation
from fmad.metrics import mcd, norm_text, rir_metrics, si_snr
from fmad.pipeline import Decomposer, caption
from fmad.probes import FACTORS, LATENTS, chance, cv_score, entropy, mig_sap, score
from fmad.rooms import apply_room, render_rir, t60_of
from fmad.splits import gender

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=ROOT / "checkpoints/fmad.pt"); ap.add_argument("--out", default=ROOT / "results/metrics.json")
ap.add_argument("--crema", default=DATA / "crema")
ap.add_argument("--whisper", default=ROOT / "pretrained/sherpa-onnx-whisper-base.en")
ap.add_argument("--sv", default=ROOT / "pretrained/wespeaker_en_voxceleb_CAM++.onnx")
ap.add_argument("-n", type=int, default=128); ap.add_argument("--probes-only", action="store_true")
a = ap.parse_args()
R = dict(ckpt=str(Path(a.ckpt).name)); t0 = time.time()
test = Store("test")

# ===================================================================== 1. linear probes, MIG, SAP, independence
tr, te = latent_table(a.ckpt, ("train", "val")), latent_table(a.ckpt, ("test",), dict(test=test))
seen = [SENT_IDS.index(s) for s in SENT_IDS if s not in HELD_OUT_SENTENCES]
table, H, ch = {}, {}, {}
for f in FACTORS:
    table[f] = {}
    m = np.isin(te["content"], seen) if f == "content" else np.ones(len(te["scene"]), bool)
    H[f], ch[f] = entropy(te[f][m]), chance(te[f][m])
    for z in LATENTS + ["raw"]:
        table[f][z] = cv_score(te[z], te[f]) if f == "speaker" else score(tr[z], tr[f], te[z][m], te[f][m])
mig, sap, mi = mig_sap(table, H)
R |= dict(probes=table, chance=ch, normalised_mi=mi, mig=mig, sap=sap, mig_mean=float(np.mean(list(mig.values()))),
          sap_mean=float(np.mean(list(sap.values()))), n_probe=dict(train=len(tr["scene"]), test=len(te["scene"])))
sub = np.random.default_rng(0).permutation(len(te["scene"]))[:600]
zt = {z: torch.tensor((te[z][sub] - te[z][sub].mean(0)) / (te[z][sub].std() + 1e-6)).float() for z in LATENTS}
perm = torch.randperm(len(sub), generator=torch.Generator().manual_seed(0))
R["distance_correlation"] = {f"{p}-{q}": dict(value=float(distance_correlation(zt[p], zt[q])), independent_floor=float(distance_correlation(zt[p], zt[q][perm])))
                             for i, p in enumerate(LATENTS) for q in LATENTS[i + 1:]}
for f in FACTORS:
    print(f"{f:9s} chance {ch[f]:.2f} | " + "  ".join(f"{z}:{table[f][z]['acc']:.2f}" for z in table[f]), flush=True)
print("MIG", {k: round(v, 3) for k, v in mig.items()}, "SAP", {k: round(v, 3) for k, v in sap.items()}, flush=True)
save = lambda: (Path(a.out).parent.mkdir(exist_ok=True, parents=True), Path(a.out).write_text(json.dumps(R, indent=1)))
save()
if a.probes_only:
    sys.exit()

# ===================================================================== 2. room impulse response, unseen rooms
bank = np.load(DATA / "cache/rooms.npz", allow_pickle=True)["bank"].item()
dec = Decomposer(a.ckpt)
mean_p = Store("val").room_stats()[0]


def environment(stem):
    """Replay the random draw made in preprocess.py."""
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    scene = SCENES[1 + rng.integers(3)]
    return scene, bank["test"][scene][rng.integers(len(bank["test"][scene]))]


rows, truth, est, scenes = [], [], [], []
for d in test.items:
    scene, h = environment(d["stem"])
    z = item_latents(dec, d, "r"); p = dec.room(z); g = render_rir(p)
    truth.append(d["r_room"]); est.append(p); scenes.append(scene)
    if len(rows) < 400:
        rows.append(dict(scene=scene, **rir_metrics(h, g), **{f"base_{k}": v for k, v in rir_metrics(h, render_rir(mean_p)).items()},
                         t60=t60_of(h), t60_hat=t60_of(g)))
truth, est, scenes = np.array(truth), np.array(est), np.array(scenes); enc = scenes != "street"
T, E = np.exp(truth[:, 3]), np.exp(est[:, 3])          # 1 kHz band
R["rir"] = dict(n=len(truth), t60_mae_s=float(np.abs(T - E)[enc].mean()), t60_rel_error=float((np.abs(T - E) / T)[enc].mean()),
                t60_corr=float(np.corrcoef(T[enc], E[enc])[0, 1]), t60_mae_baseline_s=float(np.abs(T - T[enc].mean())[enc].mean()),
                drr_mae_db=float(np.abs(truth[:, 0] - est[:, 0])[enc].mean()), noise_mae_db=float(np.abs(truth[:, 11:] - est[:, 11:]).mean()),
                scatter=dict(true=T[enc][:300].round(3).tolist(), est=E[enc][:300].round(3).tolist(), scene=scenes[enc][:300].tolist()),
                by_scene={s: float(np.abs(T - E)[scenes == s].mean()) for s in ("room", "hall")},
                **{k: float(np.mean([r[k] for r in rows if r["scene"] != "street"])) for k in rows[0] if "db" in k})
print("RIR", {k: v for k, v in R["rir"].items() if k != "scatter"}, flush=True); save()

# ===================================================================== 3-6. listening tests by machine
import jiwer
from fmad.judges import Ears, VoiceID
from pesq import pesq
from pystoi import stoi
hear, voice = Ears(a.whisper), VoiceID(a.sv)
words = lambda x: norm_text(hear(x))

rng = np.random.default_rng(3); by = {}
for i in rng.permutation(len(test.items)): by.setdefault(test.items[i]["actor"], []).append(int(i))
order = [ix[j] for j in range(60) for ix in by.values() if j < len(ix)]
A = order[: a.n]
B = []                                                                   # donor: other speaker, other sentence
for i in A:
    ok = [j for j in order if test.items[j]["actor"] != test.items[i]["actor"] and test.items[j]["sent"] != test.items[i]["sent"]
          and test.items[j]["scene"] != test.items[i]["scene"]]
    B.append(int(rng.choice(ok)))


def original(d, view):
    x = normalise(load_wav(Path(a.crema) / f"{d['stem']}.wav")); x = x[: len(x) // 320 * 320][: SR * 5]
    if view == "c": return x
    scene, h = environment(d["stem"]); from scipy.signal import fftconvolve
    y = fftconvolve(x, h)[: len(x)]                                       # reverberation only: reference for voice / words
    return (y / max(1, np.abs(y).max() / .98)).astype("float32")


ref_text = lambda d: SENTENCES[SENT_IDS[d["sent"]]]
hyp, ref = {}, {}
def wer_add(k, d, x):
    hyp.setdefault(k, []).append(words(x) or "-"); ref.setdefault(k, []).append(norm_text(ref_text(d))); return hyp[k][-1]
q = {k: [] for k in ("pesq", "stoi", "mcd", "sisnr", "f0_corr", "pesq_voc", "stoi_voc", "mcd_voc", "sisnr_voc", "mcd_room")}
follow = {s: {c: [] for c in ("content", "speaker", "style", "scene")} for s in ("nothing", "content", "speaker", "style", "scene")}
gender_pairs = {"same": [], "different": []}
caps_h, caps_r, attr = [], [], []


def contour(z):                                                          # pitch + energy movement, 24 points
    s = torch.nn.functional.interpolate(z.style[None, :2], size=24, mode="linear")[0].cpu().numpy()
    return np.r_[s[0] - s[0].mean(), s[1] - s[1].mean()], float(s[0].mean())


def judge(kind, y, dA, dB, zA, zB, xA, xB, room):
    """For each attribute: 1 if the edited clip is closer to the donor, 0 if closer to the source.
    Reference voices are played in the same room as the edited clip, so CAM++ compares voices, not rooms."""
    z = dec.decompose(y); e = voice(y); t = words(y); eA, eB = voice(apply_room(xA, room)), voice(apply_room(xB, room))
    cer = lambda d: jiwer.cer(norm_text(ref_text(d)), t or "-")
    cz, cA, cB = contour(z)[0], contour(zA)[0], contour(zB)[0]
    corr = lambda u, v: float(np.corrcoef(u, v)[0, 1])
    follow[kind]["content"].append(float(cer(dB) < cer(dA)))
    follow[kind]["speaker"].append(float(e @ eB > e @ eA))
    if kind == "speaker": gender_pairs["same" if gender(dA["actor"]) == gender(dB["actor"]) else "different"].append(follow[kind]["speaker"][-1])
    follow[kind]["style"].append(float(corr(cz, cB) > corr(cz, cA)))
    follow[kind]["scene"].append(float(z.bg_code == dB["scene"]))


for k, (i, j) in enumerate(zip(A, B)):
    dA, dB = test.items[i], test.items[j]
    xA, xB = original(dA, "c"), original(dB, "c")
    zc, zA, zB = (item_latents(dec, d, v) for d, v in ((dA, "c"), (dA, "r"), (dB, "r")))
    wer_add("original (dry)", dA, xA); wer_add("original (in room)", dA, original(dA, "r"))
    voc = normalise(dec.voc(log_mel(torch.tensor(xA)))[0, 0].detach().numpy())
    dry = dec.speech(zc); fromroom = dec.speech(zA)
    wer_add("reconstruction (dry input)", dA, dry); t_hat = wer_add("reconstruction (in-room input)", dA, fromroom)
    if dA["sent"] in [SENT_IDS.index(s) for s in HELD_OUT_SENTENCES]: wer_add("reconstruction, unseen sentence", dA, dry)
    n = min(len(xA), len(dry)); lm = log_mel(torch.tensor(xA))[0].numpy()
    for tag, y in (("", dry), ("_voc", voc)):
        try: q["pesq" + tag].append(pesq(SR, xA[:n], y[:n], "wb"))
        except Exception: pass
        q["stoi" + tag].append(stoi(xA[:n], y[:n], SR)); q["sisnr" + tag].append(si_snr(xA, y)); q["mcd" + tag].append(mcd(lm, log_mel(torch.tensor(y))[0].numpy()))
    f = lambda x: prosody(x, n // 160)
    (fa, va, _), (fb, vb, _) = f(xA), f(dry); m = (va * vb) > 0
    if m.sum() > 20: q["f0_corr"].append(float(np.corrcoef(fa[m], fb[m])[0, 1]))
    # swaps
    pA, pB = dec.room(zA), dec.room(zB); full = dec.compose(zA, fromroom)
    judge("nothing", full, dA, dB, zA, zB, xA, xB, pA)
    y = {"speaker": dec.speech(zA.with_(spk=zB.spk)), "style": dec.speech(zA.with_(style=zB.style)), "content": dec.speech(zA.with_(codes=zB.codes))}
    for kind, dryy in y.items():
        if kind != "content": wer_add(f"after {kind} swap", dA, dryy)
        judge(kind, dec.compose(zA, dryy), dA, dB, zA, zB, xA, xB, pA)
    yb = dec.compose(zA.with_(bg_code=zB.bg_code, bg_res=zB.bg_res), fromroom)
    wer_add("after background swap", dA, yb); judge("scene", yb, dA, dB, zA, zB, xA, xB, pB)
    wer_add("full reconstruction (room re-rendered)", dA, full)
    # description
    if dec.readout:
        s = dec.describe(zA, t_hat); g = "male" if gender(dA["actor"]) else "female"
        caps_h.append(s["caption"]); caps_r.append(caption(g, EMOTION_WORDS[dA["emo"]], SCENES[dA["scene"]], norm_text(ref_text(dA))))
        attr.append((s["gender"] == g, s["emotion"] == EMOTION_WORDS[dA["emo"]], s["scene"] == SCENES[dA["scene"]]))
    if k % 16 == 0: print(k, round((time.time() - t0) / 60, 1), "min", flush=True)

R["asr"] = {k: dict(wer=jiwer.wer(ref[k], hyp[k]), cer=jiwer.cer(ref[k], hyp[k]), n=len(hyp[k])) for k in hyp}
R["reconstruction"] = {k: float(np.mean(v)) for k, v in q.items() if v}
R["swap_matrix"] = {s: {c: float(np.mean(v)) for c, v in r.items()} for s, r in follow.items()}
R["swap_n"] = len(A); R["voice_swap_by_gender_pair"] = {k: dict(follow=float(np.mean(v)), n=len(v)) for k, v in gender_pairs.items() if v}
R["transcripts"] = {k: list(zip(ref[k], hyp[k])) for k in hyp}
if caps_h:
    import sacrebleu
    R["description"] = dict(bleu4=sacrebleu.corpus_bleu(caps_h, [caps_r]).score, gender_acc=float(np.mean([x[0] for x in attr])),
                            emotion_acc=float(np.mean([x[1] for x in attr])), scene_acc=float(np.mean([x[2] for x in attr])),
                            examples=[dict(ref=r, hyp=h) for r, h in list(zip(caps_r, caps_h))[:8]])
    try:
        from bert_score import score as bs
        R["description"]["bertscore_f1"] = float(bs(caps_h, caps_r, lang="en")[2].mean())
    except Exception:
        R["description"]["bertscore_f1"] = None
R["minutes"] = (time.time() - t0) / 60
save(); print(json.dumps({k: R[k] for k in ("asr", "reconstruction", "swap_matrix")}, indent=1))
