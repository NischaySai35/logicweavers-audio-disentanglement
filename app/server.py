"""Local demo: split two recordings into four latents, choose each latent from either one, listen.
    python app/server.py            ->  http://localhost:7860
"""
import argparse, base64, json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fmad.audio import load_wav, normalise
from fmad.config import SCENES, SR
from fmad.pipeline import Decomposer
from fmad.rooms import edc, render_rir

ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=7860); ap.add_argument("--ckpt", default=None)
args = ap.parse_args()
dec, slots, lock = Decomposer(args.ckpt), {}, threading.Lock()
EX = ROOT / "app/examples"
try:                                                 # optional, only prints the words on screen: scripts/get_judges.py
    from fmad.judges import Ears
    words = Ears()
except (ImportError, StopIteration):
    words = lambda x: ""


def b64(x): return base64.b64encode((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()).decode()


def view(z, text):
    p = dec.room(z); d = dec.describe(z, text or None)
    h = edc(render_rir(p)); t = np.linspace(0, min(len(h), SR * 2) - 1, 80).astype(int)
    lf0 = float(dec.net.spk.pitch(z.spk[None])[0]) + z.style[0].numpy() / 4
    return dict(text=text, codes=z.codes.tolist(), spk=z.spk.numpy().round(4).tolist(), pitch=np.exp(lf0).round(1).tolist(),
                energy=z.style[1].numpy().round(3).tolist(), residual=z.style[2:].numpy().round(2).tolist(),
                decay=dict(t=(t / SR).round(3).tolist(), db=np.maximum(h[t], -60).round(1).tolist()),
                noise=p[11:].round(1).tolist(), **d)


def decompose(q):
    x = load_wav(EX / Path(q["example"]).name) if "example" in q else np.frombuffer(base64.b64decode(q["pcm"]), "<f4")
    x = normalise(np.array(x[: SR * 10], "float32"))
    if len(x) < SR * .6: raise ValueError("The recording is shorter than 0.6 seconds. Record or choose a longer one.")
    z = dec.decompose(x); t = words(x); slots[q["slot"]] = (z, t)
    return dict(audio=b64(x), latents=view(z, t))


def compose(q):
    if len(slots) < 2: raise ValueError("Load both recordings first.")
    pick = lambda k: slots[q[k]][0]
    z = pick("words").with_(spk=pick("voice").spk, style=pick("expression").style, bg_code=pick("place").bg_code, bg_res=pick("place").bg_res)
    z = z.pitch_shift(float(q.get("pitch", 0))).expressiveness(float(q.get("range", 1)))
    if q.get("scene") is not None:                    # choose a room straight from the codebook
        z = dec.in_scene(z, int(q["scene"]))
    y = dec.compose(z); zz = dec.decompose(y)          # listen to our own output again: did only the swapped part move?
    A, B = slots["A"][0], slots["B"][0]
    toward = lambda a, b, c: float(torch.sigmoid(6 * (c @ b - c @ a) / (1 - a @ b).clamp(min=.05)))
    check = dict(voice=toward(A.spk, B.spk, zz.spk), text=words(y), scene=SCENES[zz.bg_code])
    return dict(audio=b64(y), latents=view(z, slots[q["words"]][1]), check=check)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/examples": return self.send(sorted(p.name for p in EX.glob("*.wav")))
        f = ROOT / "app/static" / ("index.html" if path == "/" else Path(path).name)
        if not f.exists(): return self.send({"error": "not found"}, code=404)
        self.send(f.read_bytes(), {".html": "text/html; charset=utf-8", ".woff2": "font/woff2"}.get(f.suffix, "text/plain"))

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            with lock, torch.inference_mode(): self.send(dict(decompose=decompose, compose=compose)[self.path.strip("/")](q))
        except Exception as e:
            self.send({"error": str(e)}, code=400)


print(f"ready on http://localhost:{args.port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
