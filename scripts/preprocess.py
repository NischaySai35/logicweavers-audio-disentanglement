"""CREMA-D + simulated rooms + ESC-50 noise -> cached features.

Each clip is stored twice: as recorded ("studio") and inside a random simulated environment.
Test speakers get rooms and noise clips that training never sees.
    python scripts/preprocess.py --crema data/crema --esc50 data/esc50.zip [--shard 0 --shards 1]
"""
import argparse, csv, io, sys, zipfile, zlib
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmad.audio import load_wav, log_mel, normalise, prosody
from fmad.backbones import SpeakerBackbone, content_backbone
from fmad.config import DATA, HELD_OUT_SENTENCES, SCENES, SR
from fmad.rooms import NOISES, SNR, make_environment, simulate_rir
from fmad.splits import split_of

ap = argparse.ArgumentParser()
ap.add_argument("--crema", default=DATA / "crema"); ap.add_argument("--esc50", default=DATA / "esc50.zip")
ap.add_argument("--out", default=DATA / "cache"); ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--shards", type=int, default=1); ap.add_argument("--phonetic", default=DATA / "phonetic")
ap.add_argument("--train-clips", type=int, default=34); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--only-prosody", action="store_true", help="recompute pitch and energy in an existing cache")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
if a.shards > 1:
    torch.set_num_threads(1)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

# ---- noise clips: ESC-50 folds 1-4 train, fold 5 test
z = zipfile.ZipFile(a.esc50); root = z.namelist()[0].split("/")[0]
meta = list(csv.DictReader(io.StringIO(z.read(f"{root}/meta/esc50.csv").decode())))
wanted = {c for v in NOISES.values() for c in v}
noise = {"train": {}, "test": {}}
for r in meta:
    if r["category"] in wanted:
        part = "test" if r["fold"] == "5" else "train"
        if len(noise[part].setdefault(r["category"], [])) < 8:
            x, _ = sf.read(io.BytesIO(z.read(f"{root}/audio/{r['filename']}")), dtype="float32")
            from scipy.signal import resample_poly
            x = resample_poly(x, 160, 441).astype("float32")
            if np.sqrt(np.mean(x ** 2)) > 1e-3:
                noise[part][r["category"]].append(x)

# ---- room bank (cached so every shard shares the same rooms)
bank_file = out / "rooms.npz"
if bank_file.exists():
    b = np.load(bank_file, allow_pickle=True); bank = b["bank"].item()
else:
    bank = {p: {s: [simulate_rir(s, np.random.default_rng(zlib.crc32(f"{p}{s}{i}".encode())))
                    for i in range(1 if s == "studio" else n)] for s in SCENES}
            for p, n in (("train", 60), ("test", 20))}
    np.savez(bank_file, bank=np.array(bank, dtype=object))

hub, spk = (None, None) if a.only_prosody else (content_backbone(dev), SpeakerBackbone(dev))
# per-speaker subset; held-out sentences are never cached for training speakers
quota = {"train": a.train_clips, "val": 24, "test": 60}
by_actor = {}
for f in sorted(Path(a.crema).glob("*.wav")):
    actor, sent = f.stem.split("_")[:2]
    if f.stat().st_size > 20000 and not (split_of(int(actor)) == "train" and sent in HELD_OUT_SENTENCES):
        by_actor.setdefault(int(actor), []).append(f)
files = []
for actor, fs in by_actor.items():
    pick = np.random.default_rng(actor).permutation(len(fs))[: quota[split_of(actor)]]
    files += [fs[i] for i in sorted(pick)]
files += sorted(Path(a.phonetic).glob("*.wav"))
if a.limit:
    files = files[:: max(1, len(files) // a.limit)]


@torch.inference_mode()
def features(wav):
    n = len(wav) // 320 * 320
    wav = wav[:n]; w = torch.from_numpy(wav).to(dev)
    mel = log_mel(w)[0].cpu().numpy()                                    # (128, n/160)
    with torch.autocast(dev, torch.bfloat16):
        units = hub.units(w[None, None])[0]
    units = units.float().cpu().numpy()                                  # (n/320, 256)
    lf0, v, en = prosody(wav, mel.shape[1])
    return dict(mel=mel.astype("float16"), units=units[: n // 320].astype("float16"),
                spk=spk.frames(wav).cpu().numpy().astype("float16"),
                pros=np.stack([lf0, v, en]).astype("float16"))


for i, f in enumerate(files):
    if i % a.shards != a.shard:
        continue
    dst = out / f"{f.stem}.npz"
    if dst.exists() != a.only_prosody:
        continue
    actor, sent, emo = f.stem.split("_")[:3]
    part = "test" if split_of(int(actor)) == "test" else "train"
    rng = np.random.default_rng(zlib.crc32(f.stem.encode()))
    x = normalise(load_wav(f)); x = x[: len(x) // 320 * 320][: SR * 5]
    scene = SCENES[1 + rng.integers(3)]
    h = bank[part][scene][rng.integers(len(bank[part][scene]))]
    nz = noise[part][NOISES[scene][rng.integers(len(NOISES[scene]))]]
    nz = np.roll(nz[rng.integers(len(nz))], rng.integers(SR * 4))
    nz = np.tile(nz, 2)[: len(x)]
    y, params = make_environment(scene, x, h, nz, rng.uniform(*SNR[scene]))
    _, dry = make_environment("studio", x, bank[part]["studio"][0], None, 60)
    g = max(1.0, np.abs(y).max() / .98); y = y / g
    if a.only_prosody:
        with np.load(dst) as old: d = dict(old)
        for k, w in (("c_pros", x), ("r_pros", y)): d[k] = np.stack(prosody(w, d["c_mel"].shape[1])).astype("float16")
        np.savez(dst, **d)
        if i % 200 == a.shard: print(i, "/", len(files), flush=True)
        continue
    c, r = features(x), features(y)
    np.savez(dst, **{f"c_{k}": v for k, v in c.items()}, **{f"r_{k}": v for k, v in r.items()},
             c_room=dry, r_room=params, scene=SCENES.index(scene))
    if i % 200 == a.shard:
        print(i, "/", len(files), flush=True)
print("done", a.shard)
