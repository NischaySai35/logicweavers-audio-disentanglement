"""Inference API: decompose a recording into four latents, edit any of them, put it back together."""
from dataclasses import dataclass, replace
import numpy as np
import torch

from .audio import log_mel, normalise, prosody
from .backbones import SpeakerBackbone, content_backbone, vocoder
from .config import EMOTION_WORDS, ROOT, SCENES
from .model import FMAD
from .rooms import apply_room


@dataclass
class Latents:
    codes: torch.Tensor      # Z_sem    (T50,) long
    spk: torch.Tensor        # Z_spk    (64,)
    style: torch.Tensor      # Z_style  (8, T25)
    bg_code: int             # Z_bg     scene index
    bg_res: torch.Tensor     #          (8,)

    def with_(self, **kw):
        return replace(self, **kw)

    # --- interpretable edits
    def pitch_shift(self, semitones):
        s = self.style.clone(); s[0] += 4 * np.log(2) / 12 * semitones
        return self.with_(style=s)

    def expressiveness(self, k):
        s = self.style.clone(); s[:2] = s[:2].mean(-1, keepdim=True) + k * (s[:2] - s[:2].mean(-1, keepdim=True))
        return self.with_(style=s)


def load_model(ckpt=None, device="cpu"):
    d = torch.load(ckpt or ROOT / "checkpoints" / "fmad.pt", map_location=device, weights_only=True)
    m = FMAD(**d["cfg"]).to(device); m.load_state_dict(d["model"])
    return m.eval().requires_grad_(False)


class Decomposer:
    def __init__(self, ckpt=None, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = load_model(ckpt, self.dev)
        self.hub, self.spk, self.voc = content_backbone(self.dev), SpeakerBackbone(self.dev), vocoder(self.dev)
        r = ROOT / "checkpoints" / "readout.npz"
        self.readout = dict(np.load(r)) if r.exists() else None

    # ------------------------------------------------------------- analysis
    @torch.inference_mode()
    def decompose(self, wav):
        wav = normalise(np.asarray(wav, "float32"))
        wav = wav[: len(wav) // 320 * 320]
        w = torch.from_numpy(wav).to(self.dev)
        mel = log_mel(w)
        pros = torch.from_numpy(np.stack(prosody(wav, mel.shape[-1])))[None].to(self.dev)
        return self.from_features(self.hub.units(w[None, None])[:, : len(wav) // 320], mel, pros, self.spk.frames(wav)[None])

    @torch.inference_mode()
    def from_features(self, units, mel, pros, frames):
        mask = torch.ones(frames.shape[:2], dtype=torch.bool, device=frames.device)
        e = self.net.encode(units.float(), mel.float(), pros.float(), frames.float(), mask)
        return Latents(e["codes"][0], e["spk"][0], e["style"][0], int(e["bg_logits"][0].argmax()), e["bg_res"][0])

    # ------------------------------------------------------------- synthesis
    @torch.inference_mode()
    def mel(self, z: Latents):
        return self.net.decode(self.net.sem.vq.lookup(z.codes)[None], z.spk[None], z.style[None])

    @torch.inference_mode()
    def speech(self, z: Latents):
        """Dry speech from (Z_sem, Z_spk, Z_style)."""
        return normalise(self.voc(self.mel(z))[0, 0].cpu().numpy())

    @torch.inference_mode()
    def room(self, z: Latents):
        """Z_bg -> physical parameters (DRR, T60 per band, tail level per band, noise per band)."""
        c = torch.tensor([z.bg_code], device=self.dev)
        return self.net.bg.params(c, z.bg_res[None].to(self.dev))[0].cpu().numpy()

    def in_scene(self, z: Latents, scene):
        """Pick a place straight from the codebook, with that scene's typical residual."""
        i = scene if isinstance(scene, int) else SCENES.index(scene)
        r = torch.zeros(8) if self.readout is None else torch.tensor(self.readout["scene_residual"][i], dtype=torch.float32)
        return z.with_(bg_code=i, bg_res=r.to(self.dev))

    def compose(self, z: Latents, dry=None):
        return apply_room(self.speech(z) if dry is None else dry, self.room(z))

    # ------------------------------------------------------------- reading the latents
    def vectors(self, z: Latents):
        """Fixed-length summaries of each latent, used by every probe."""
        h = torch.bincount(z.codes, minlength=256).float(); h = h / h.sum()
        s = torch.cat([z.style.mean(-1), z.style.std(-1)])
        b = torch.cat([torch.eye(len(SCENES))[z.bg_code].to(z.bg_res.device), z.bg_res])
        return dict(sem=(h * 16).sqrt().cpu().numpy(), spk=z.spk.cpu().numpy() * 8, style=s.cpu().numpy(), bg=b.cpu().numpy())

    def _read(self, name, x):
        """Linear read-out: [(label, probability), ...], most likely first."""
        r = self.readout
        s = r[f"{name}_W"] @ ((x - r[f"{name}_mu"]) / r[f"{name}_sd"]) + r[f"{name}_b"]
        if len(s) == 2: s = s / 2                                   # binary weights are stored as (-w, +w)
        q = np.exp(s - s.max()); q = q / q.sum()
        return [(str(r[f"{name}_classes"][i]), float(q[i])) for i in np.argsort(-q)]

    @torch.inference_mode()
    def describe(self, z: Latents, text=None):
        """Structured description read directly off the latents."""
        v, p = self.vectors(z), self.room(z)
        g = self._read("gender", v["spk"])[0][0]; emo = self._read("emotion", v["style"])
        scene, t60 = SCENES[z.bg_code], float(np.exp(p[3]))
        d = dict(gender=g, emotion=EMOTION_WORDS[emo[0][0]], emotion_guesses=[(EMOTION_WORDS[k], round(q, 2)) for k, q in emo[:2]], scene=scene, t60=t60,
                 pitch_hz=float(torch.exp(self.net.spk.pitch(z.spk[None].to(self.dev)))[0]))
        d["caption"] = caption(g, d["emotion"], scene, text)
        return d


PLACE = dict(studio="a dry studio", room="a small room", hall="a large hall", street="a noisy street")


def caption(gender, emotion, scene, text=None):
    said = f"saying '{text}'" if text else "speaking"
    return f"A {gender} speaker {said} in {'an' if emotion[0] in 'aeiou' else 'a'} {emotion} tone in {PLACE[scene]}."
