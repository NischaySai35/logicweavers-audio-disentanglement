# One voice note, four separate tracks

**Team LogicWeavers, SIC AI Hackathon Round 2, Problem Statement 3**

A recording blends what is said, who says it, how it is said and where it was recorded. This project splits a clip into four separate latents that you can inspect, swap and play back.

![The demo app](docs/figures/app.jpg)

| Track | Latent | Form |
|---|---|---|
| Words | `Z_sem` | discrete: one of 256 learned codes every 20 ms |
| Voice | `Z_spk` | continuous: one 64-d unit vector |
| Expression | `Z_style` | continuous: 8 slow channels, measured relative to the speaker's own resting pitch and tone |
| Place | `Z_bg` | hybrid: a scene code plus a residual, decoded into real room parameters such as echo time |

**Jump to:** [Run the demo](#run-the-demo) | [Command line](#command-line) | [Results](#results-on-unseen-speakers-and-rooms) | [How it works](#how-it-works) | [Train it yourself](#train-it-yourself) | [Repository](#repository)

**Round 2 deliverables:** [presentation](presentation/LogicWeavers_Round2.pptx) | [demo video](presentation/LogicWeavers_Demo.mp4) | [technical report](docs/TECHNICAL_REPORT.md) | [trained weights](checkpoints/fmad.pt) | [all metrics](results/metrics.json) | [sound samples](docs/samples)

## Run the demo

Needs Python 3.10 to 3.13. It runs on an ordinary laptop; no GPU needed.

**1. Download the project**

```bash
git clone https://github.com/NischaySai35/logicweavers-audio-disentanglement.git && cd logicweavers-audio-disentanglement
```

**2. Install and start**

Windows (Command Prompt or PowerShell):

```bat
cmd /c "python -m venv .venv && .venv\Scripts\python -m pip install -r requirements.txt && .venv\Scripts\python app\server.py"
```

Linux or macOS:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && python app/server.py
```

To start it again later, run only `.venv\Scripts\python app\server.py` (Windows) or `.venv/bin/python app/server.py` (Linux or macOS).

**3. Open http://localhost:7860**

The first start downloads HuBERT and HiFi-GAN (about 435 MB). To also show the recognised words on screen, run `python scripts/get_judges.py` once inside the environment (about 240 MB).

Pick two recordings, or record your own, then choose each track from A or B.

## Command line

If you used the steps above, activate the environment first: `.venv\Scripts\activate` on Windows, `. .venv/bin/activate` on Linux or macOS.

```bash
python scripts/infer.py decompose my.wav --out latents.npz
python scripts/infer.py swap a.wav b.wav --take voice --out mix.wav
python scripts/infer.py room my.wav --scene hall --out hall.wav
python scripts/infer.py interpolate a.wav b.wav --take voice --out morph.wav
```

## Results on unseen speakers and rooms

| Check | Result | Reference |
|---|---|---|
| Sentence read from the words track | **99%** | guess 24% |
| Gender read from the voice track | **93%** | guess 50% |
| Scene read from the place track | **95%** | guess 27% |
| Emotion read from the expression track | **37%** | guess 18%, human listeners 40.9% |
| Echo time error | **0.12 s** | average-room baseline 0.61 s |
| Word error after rebuilding a dry clip | **7%** | original 8% |

**Does each latent hold only its own factor?** Linear-probe accuracy. Bold is the intended owner; everything else should sit near the guess row.

| Read from | Sentence (10) | Speaker (16) | Gender (2) | Emotion (6) | Scene (4) |
|---|---|---|---|---|---|
| `Z_sem` words | **99%** | 21% | 59% | 32% | 35% |
| `Z_spk` voice | 26% | **58%** | **93%** | 23% | 37% |
| `Z_style` expression | 33% | 30% | 66% | **37%** | 46% |
| `Z_bg` place | 24% | 9% | 53% | 19% | **95%** |
| undivided features (reference) | 98% | 92% | 90% | 49% | 88% |
| majority guess | 24% | 6% | 50% | 18% | 27% |

**Does a swap change only what it should?** Share of edited clips where each attribute follows the donor.

| We swap | Words follow donor | Voice | Expression | Place |
|---|---|---|---|---|
| nothing (control) | 4% | 7% | 2% | 2% |
| words | **91%** | 29% | 13% | 5% |
| voice | 2% | **59%** | 6% | 1% |
| expression | 8% | 27% | **83%** | 5% |
| place | 2% | 9% | 5% | **89%** |

Every other metric in the problem statement (WER, CER, RIR NMSE, T60, EDR, PESQ, STOI, MCD, SI-SNR, BLEU, MIG, SAP) is in the [technical report](docs/TECHNICAL_REPORT.md).

## Known limits

- A swapped voice is similar to the donor, not a clone.
- Emotion is only partly separated: 37% in expression, 32% in words.
- Strong echo costs words: 27% word error from room clips, 7% from dry ones.
- Rooms are simulated, and noise is rebuilt as steady noise.
- Use recordings only with the speaker's consent.

## How it works

```mermaid
flowchart LR
    A[Recording] --> B[HuBERT-Soft, frozen] --> W[Z_sem: words]
    A --> C[GE2E speaker net, frozen] --> V[Z_spk: voice]
    A --> D[Pitch, energy, spectrum] --> E[Z_style: expression]
    A --> F[Room encoder] --> P[Z_bg: place]
    W --> G[Speech decoder]
    V --> G
    E --> G
    G --> H[HiFi-GAN, frozen] --> I[Dry speech]
    I --> J[Add echo and noise]
    P --> J
    J --> K[Output]
```

Frozen backbones feed four small encoders, each built for its factor. Words, voice and expression are decoded into dry speech. The place is applied afterwards by a physical renderer, `output = speech * echo + noise`, so changing the room cannot touch the speech decoder.

Training uses **no gender, emotion or transcript labels**. It only needs to know which clips share a speaker, plus the settings of rooms we simulated. Leakage is suppressed with gradient-reversal adversaries, distance correlation and a swap cycle.

## Train it yourself

```bash
pip install -r requirements-train.txt
export FMAD_DATA=$PWD/data                                   # Windows PowerShell: $env:FMAD_DATA="$PWD\data"
# 1. put CREMA-D's AudioWAV files in data/crema and the ESC-50 zip at data/esc50.zip
python scripts/make_phonetic_corpus.py --tts <piper en_US-libritts_r-medium folder> --text <nltk gutenberg folder> --out data/phonetic
python scripts/make_phonetic_corpus.py --tts <same> --text <same> --out data/phonetic --first-voice 300 --voices 604 -n 1208
python scripts/preprocess.py                                 # features + simulated rooms
python scripts/train.py --steps 12000                        # 1: encoders + decoder, no factor labels
python scripts/train_place.py                                # 2: Z_bg alone, on 1,200 more environments
python scripts/train_decoder.py --steps 12000 && mv checkpoints/fmad_dec.pt checkpoints/fmad.pt   # 3: decoder alone, encoders frozen
python scripts/train.py --steps 6000 --no-disentangle --gan-from 1 --decode 8 --out checkpoints/ablation.pt
python scripts/fit_readout.py && python scripts/get_judges.py
python scripts/evaluate.py && python scripts/evaluate_gender_swap.py   # writes results/metrics.json
python scripts/evaluate.py --ckpt checkpoints/ablation.pt --probes-only --out results/ablation.json
python scripts/make_figures.py
```

On a GPU, try a larger model with `--dim 384 --depth 10 --decode 48 --steps 40000`. We have not run that configuration.

## Repository

| Path | Contents |
|---|---|
| `fmad/` | model, losses, rooms, metrics, inference API |
| `scripts/` | preprocess, train, evaluate, infer, figures |
| `app/` | the interactive demo |
| `tests/` | quick checks: `python -m pytest -q` |
| `checkpoints/` | trained model, read-outs, GE2E speaker weights |
| `docs/` | technical report, figures, sound samples |
| `presentation/` | Round 2 slides and demo video |

## Credits

Pretrained and frozen: [HuBERT-Soft](https://github.com/bshall/hubert) and [HiFi-GAN](https://github.com/bshall/hifigan) (MIT), [Resemblyzer](https://github.com/resemble-ai/Resemblyzer) (Apache-2.0). Evaluation only: Whisper base.en and CAM++ through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Data: [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (ODbL), [ESC-50](https://github.com/karolpiczak/ESC-50) (CC BY-NC), Piper LibriTTS-R voices (CC BY 4.0). ESC-50 is non-commercial, so these weights are for research and education. Font: Schibsted Grotesk (OFL). Licences of bundled third-party code are in `fmad/third_party/`.

The code was developed with AI assistance (Claude). The narration in the demo video is a synthetic voice.
