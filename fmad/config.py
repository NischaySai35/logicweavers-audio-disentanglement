"""Single source of truth for sizes, labels and splits."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("FMAD_DATA", ROOT / "data"))
PRETRAINED = Path(os.environ.get("FMAD_PRETRAINED", ROOT / "pretrained"))

SR = 16000
HOP = 160            # 100 Hz mel frames
N_MELS = 128
UNIT_HOP = 320       # 50 Hz HuBERT frames
STYLE_POOL = 4       # mel frames per style frame -> 25 Hz (slowest rate that still places harmonics correctly)

# latent sizes
N_CODES = 256        # Z_sem codebook
D_SEM = 64
D_SPK = 64
N_SPEC = 16          # coarse spectrum bands used for the speaker's resting timbre
D_STYLE = 8          # channel 0 = pitch deviation, 1 = energy, 2..7 = learned residual
D_BG = 8             # continuous residual next to the discrete scene code

SCENES = ["studio", "room", "hall", "street"]
EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
EMOTION_WORDS = dict(ANG="angry", DIS="disgusted", FEA="fearful", HAP="happy", NEU="neutral", SAD="sad")

SENTENCES = {
    "IEO": "it's eleven o'clock",
    "TIE": "that is exactly what happened",
    "IOM": "i'm on my way to the meeting",
    "IWW": "i wonder what this is about",
    "TAI": "the airplane is almost full",
    "MTI": "maybe tomorrow it will be cold",
    "IWL": "i would like a new alarm clock",
    "ITH": "i think i have a doctor's appointment",
    "DFA": "don't forget a jacket",
    "ITS": "i think i've seen this before",
    "TSI": "the surface is slick",
    "WSI": "we'll stop in a couple of minutes",
}
SENT_IDS = list(SENTENCES)
HELD_OUT_SENTENCES = ["DFA", "WSI"]   # never seen in training

T60_BANDS = [250, 500, 1000, 2000, 4000]
N_NOISE_BANDS = 16
N_ROOM_PARAMS = 1 + 2 * len(T60_BANDS) + N_NOISE_BANDS  # DRR, T60 x5, tail level x5, noise x16

URLS = {
    "hubert-soft-0d54a1f4.pt": "https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt",
    "hifigan-67926ec6.pt": "https://github.com/bshall/hifigan/releases/download/v0.1/hifigan-67926ec6.pt",
}
