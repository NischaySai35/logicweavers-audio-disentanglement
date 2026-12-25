# Factor-Matched Asymmetric Disentanglement of Audio

Technical report, SIC AI Hackathon Round 2, Problem Statement 3. Team LogicWeavers.

**In short.** On 16 speakers, rooms and noises never used in training, a linear probe reads the sentence from `Z_sem` with 99% accuracy, gender from `Z_spk` with 93% and the scene from `Z_bg` with 95%. Echo time decoded from `Z_bg` is off by 0.12 s on average. Speech rebuilt from the latents of dry clips keeps a word error rate of 7%, against 8% for the originals. Two results are weaker: a swapped voice is judged closer to the donor in only 59% of clips, and emotion is only partly separated from the words. Training used no gender, emotion or transcript labels.

## 1. What the system does

Input: a mono WAV recording (resampled to 16 kHz). Output: four latents that can be inspected, swapped or edited, and a decoder that turns any combination of them back into audio.

| Latent | Captures | Form | Size |
|---|---|---|---|
| `Z_sem` | words | discrete | one of 256 codes every 20 ms |
| `Z_spk` | speaker identity, gender | continuous | one 64-d unit vector per clip |
| `Z_style` | expression, prosody | continuous, time-varying | 8 channels at 25 Hz |
| `Z_bg` | room and noise | hybrid | 1 of 4 scene codes + 8-d residual |

## 2. Architecture and why each factor has its form

**Words are categorical, so `Z_sem` is discrete.** Frozen HuBERT-Soft units pass through a small convolutional encoder and a 256-entry cosine codebook (EMA updates, dead-code revival). A codebook entry cannot carry a continuous pitch value or a reverberation tail. The codebook is trained only to reproduce the backbone's *clean* units. The decoder's gradient is cut before the codebook, so the decoder has no way to ask for pitch or voice information through the words channel.

**Identity is constant within a clip, so `Z_spk` is one vector.** Attentive pooling runs over the frame states of a frozen GE2E speaker network and projects to a 64-d unit sphere. A head on `Z_spk` predicts the speaker's *resting pitch* and *resting timbre*.

**Expression is movement around that baseline, so `Z_style` is a slow residual.** Pitch and spectrum enter the style encoder only after the resting values predicted from `Z_spk` are subtracted. Channel 0 is the pitch deviation, channel 1 is energy, and channels 2 to 7 are learned and must explain vocal effort. One value every 40 ms is the slowest rate we found that still places the harmonics correctly.

**A room is physics, so `Z_bg` is decoded into physics.** A scene code (studio, room, hall, street) plus a residual is mapped to 27 readable parameters: direct-to-reverberant ratio, T60 and tail level in five octave bands, and noise level in 16 bands. A renderer turns these into an impulse response and shaped noise, then applies `output = speech * RIR + noise`. The speech decoder never sees `Z_bg`, so swapping the place cannot change the voice or words inside the decoder.

**Decoder.** `Z_sem`, `Z_style` and the absolute pitch (resting pitch from `Z_spk` plus deviation from `Z_style`) feed seven ConvNeXt blocks whose normalisation is conditioned on `Z_spk`. The blocks predict a spectral envelope and, for every band, a voicing gate. The gate adds the harmonic pattern of a pulse train at exactly the requested pitch, so pitch follows the latent instead of being guessed by the vocoder. The output is a dry log-mel, which a frozen HiFi-GAN converts to a waveform.

### Pretrained components (all frozen)

| Component | Role | Licence |
|---|---|---|
| [HuBERT-Soft](https://github.com/bshall/hubert), van Niekerk et al. 2022 | content backbone | MIT |
| [HiFi-GAN 16 kHz](https://github.com/bshall/hifigan) | vocoder | MIT |
| [Resemblyzer](https://github.com/resemble-ai/Resemblyzer) GE2E d-vector (weights included) | speaker backbone | Apache-2.0 |
| Whisper base.en, CAM++ (WeSpeaker) via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | **evaluation only** | see upstream |

## 3. Training without factor labels

The training code never reads a gender, emotion or transcript label. It may use two things: which clips come from the same (anonymous) speaker, and the parameters of the rooms we simulated ourselves. Every clip is encoded twice, dry and inside a simulated environment.

| Objective | What it enforces |
|---|---|
| Unit reconstruction, commitment | `Z_sem` keeps the words |
| Same code in the room as when dry | `Z_sem` ignores the room |
| Same-speaker contrastive, across both views | `Z_spk` keeps identity and ignores the room |
| Resting pitch and timbre regression | gives style a speaker-relative zero point |
| Pitch, energy and vocal-effort regression to the dry clip | `Z_style` keeps expression, denoised |
| Scene code + parameter regression on simulated rooms | `Z_bg` keeps the environment |
| Mel L1, harmonic fine-structure L1, patch-GAN and feature matching | nothing is lost, output stays sharp |
| 10 gradient-reversal adversaries | each latent is penalised if other factors can be predicted from it. Targets are other latents or measured signal statistics |
| Bias-corrected distance correlation on 11 pairs | statistical independence, including nonlinear dependence |
| Swap cycle | exchange voice or style inside a batch, decode, re-encode with critics trained on real speech: the swapped latent must match the donor and the others must stay |

Training runs in three stages:

1. **Joint** (`scripts/train.py`): all encoders and the decoder, with every objective above. About 11,800 steps in total, continued across several restarts while we fixed problems found by early probe tests.
2. **Place only** (`scripts/train_place.py`): 4,000 steps on 9,000 clips placed in 1,200 fresh simulated environments. The background branch shares no weights with the speech branches, so this cannot disturb words, voice or expression.
3. **Decoder only** (`scripts/train_decoder.py`): 12,000 steps with all encoders frozen, so the latents and every probe score stay fixed while the sound improves. It adds a discriminator that also sees `Z_spk` and a speaker critic.

### What early tests changed

- Emotion could be read from `Z_spk`. The decoder now takes the voice from *another* clip of the same speaker, so `Z_spk` can only keep what the two clips share.
- The first pitch tracker (DIO) found pitch in only 27% of loud speech frames on a 20-clip sample. Harvest finds 72%. We re-measured pitch for the whole dataset.
- The vocoder buzzed at its 100 Hz frame rate on smooth mels. The harmonic guide in the decoder and stage 3 removed the audible symptom in our measurements. We also tried fine-tuning the vocoder with a multi-scale STFT loss; it fixed pitch but moved the voice away from the target speaker, so we did not ship it.

**Changes from our Round 1 plan.**
- The reconstruction loss is on mel spectra with an adversarial term. We dropped the planned multi-scale STFT and SI-SNR losses because the vocoder is frozen: it does not reproduce phase, so SI-SNR carries no usable signal. We still report it.
- `Z_bg` is applied after the vocoder by a physical renderer, not by the neural decoder. This gives stronger exclusivity and a readable room.
- We trained on CREMA-D instead of IEMOCAP or RAVDESS. It has the same 12 sentences spoken by 91 actors in six emotions, so words, voice and expression vary independently.

## 4. Data and splits

| Source | Use | Licence |
|---|---|---|
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D): 91 actors, 12 sentences, 6 emotions | training and all evaluation | ODbL |
| 3,308 public-domain sentences read by 904 voices of Piper's open LibriTTS-R model | training only, for phonetic and voice coverage | model CC BY 4.0 |
| 160 rooms and halls simulated with pyroomacoustics (image source + ray tracing) and 80 street responses; a further 1,200 environments for stage 2 | environments | our own |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | noise | CC BY-NC |

Held out from training: 16 speakers (8 female, 8 male), every test room, ESC-50 fold 5, and two sentences ("don't forget a jacket", "we'll stop in a couple of minutes"). Six more speakers form a validation set.

## 5. Results

All numbers are on the 16 held-out speakers in held-out rooms with held-out noise, and come from [`results/metrics.json`](../results/metrics.json). Words are judged by Whisper base.en and voices by CAM++, neither of which was used in training.

### 5.1 Does each latent hold its own factor, and only that?

Linear classifiers are trained on latents of the training and validation actors and tested on the 16 unseen actors (speaker ID uses 5-fold cross-validation within the test speakers). Accuracy; bold marks the intended owner.

| Read from | Sentence (10) | Speaker (16) | Gender (2) | Emotion (6) | Scene (4) |
|---|---|---|---|---|---|
| `Z_sem` words | **99%** | 21% | 59% | 32% | 35% |
| `Z_spk` voice | 26% | **58%** | **93%** | 23% | 37% |
| `Z_style` expression | 33% | 30% | 66% | **37%** | 46% |
| `Z_bg` place | 24% | 9% | 53% | 19% | **95%** |
| undivided features (reference) | 98% | 92% | 90% | 49% | 88% |
| majority guess | 24% | 6% | 50% | 18% | 27% |

![Probe matrix](figures/probe_matrix.png)

Macro F1:

| Read from | Sentence (10) | Speaker (16) | Gender (2) | Emotion (6) | Scene (4) |
|---|---|---|---|---|---|
| `Z_sem` words | **90%** | 21% | 59% | 32% | 35% |
| `Z_spk` voice | 14% | **57%** | **93%** | 22% | 37% |
| `Z_style` expression | 29% | 29% | 66% | **37%** | 45% |
| `Z_bg` place | 6% | 8% | 46% | 17% | **95%** |
| undivided features (reference) | 89% | 92% | 90% | 48% | 88% |

Words, voice and place are held by their intended latent, and most other cells sit close to the guess row. The remaining leaks:

- **Emotion** is read from `Z_style` at 37% but also from `Z_sem` at 32%. `Z_sem` keeps the timing of every sound, so speaking rate and pauses travel with the words. For scale, human listeners identify the intended emotion in CREMA-D from audio alone 40.9% of the time ([Cao et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618)).
- **Expression** is the least clean latent. `Z_style` still reveals some of the scene (46%, guess 27%), gender (66%, guess 50%) and speaker (30%, guess 6%).
- **Speaker ID** falls from 92% in the undivided features to 58% in `Z_spk`. That is the price of removing everything that changes between clips of one person.

### 5.2 MIG, SAP and independence

MIG and SAP are computed over the four latent blocks. Mutual information is estimated as `H(y) - cross-entropy` of the linear probe, normalised by `H(y)`. The gap is the intended owner minus the best other latent, so it goes negative when another latent wins.

| | content | speaker | gender | emotion | scene | mean |
|---|---|---|---|---|---|---|
| MIG, ours | 0.84 | 0.35 | 0.47 | 0.12 | 0.73 | **0.50** |
| MIG, no suppression | 0.45 | 0.36 | 0.18 | 0.07 | 0.51 | **0.31** |
| SAP, ours | 0.66 | 0.27 | 0.27 | 0.05 | 0.50 | **0.35** |
| SAP, no suppression | 0.34 | 0.31 | 0.10 | 0.01 | 0.37 | **0.23** |

Bias-corrected distance correlation between latents (0 means independent):

| Pair | Ours | No suppression |
|---|---|---|
| sem and spk | 0.021 | 0.030 |
| sem and style | 0.019 | 0.078 |
| sem and bg | 0.007 | 0.013 |
| spk and style | 0.044 | 0.097 |
| spk and bg | 0.002 | 0.012 |
| style and bg | 0.063 | 0.060 |

### 5.3 What the suppression buys

The ablation uses the same network and data without adversaries, distance correlation, swap cycle or cross-clip voice, and without the adversarial mel loss. It was trained from scratch for 6,000 steps, fewer than the main model, and did not get stages 2 and 3. Treat the comparison as indicative.

| Factor found in the wrong latent | No suppression | Ours | Guess |
|---|---|---|---|
| content in `Z_spk` voice | 29% | 26% | 24% |
| content in `Z_style` expression | 65% | 33% | 24% |
| content in `Z_bg` place | 23% | 24% | 24% |
| speaker in `Z_sem` words | 26% | 21% | 6% |
| speaker in `Z_style` expression | 36% | 30% | 6% |
| speaker in `Z_bg` place | 12% | 9% | 6% |
| gender in `Z_sem` words | 61% | 59% | 50% |
| gender in `Z_style` expression | 84% | 66% | 50% |
| gender in `Z_bg` place | 54% | 53% | 50% |
| emotion in `Z_sem` words | 38% | 32% | 18% |
| emotion in `Z_spk` voice | 35% | 23% | 18% |
| emotion in `Z_bg` place | 22% | 19% | 18% |
| scene in `Z_sem` words | 37% | 35% | 27% |
| scene in `Z_spk` voice | 44% | 37% | 27% |
| scene in `Z_style` expression | 55% | 46% | 27% |

![Leakage](figures/leakage_ablation.png)

Mean MIG rises from 0.31 to 0.50 and mean SAP from 0.23 to 0.35. The largest gain is in `Z_style`: without suppression it reveals the sentence 65% of the time and the speaker's gender 84%; with it, 33% and 66%. The words and place latents change much less, which suggests that their matched form already does most of the work there.

### 5.4 Swaps

128 test clips, each paired with a donor that differs in speaker, sentence and scene. Each cell is the share of edited clips where that attribute ends up closer to the donor than to the source. The ideal is 100% on the diagonal and 0% elsewhere.

| We swap | Words follow donor | Voice | Expression | Place |
|---|---|---|---|---|
| nothing (control) | 4% | 7% | 2% | 2% |
| words | **91%** | 29% | 13% | 5% |
| voice | 2% | **59%** | 6% | 1% |
| expression | 8% | 27% | **83%** | 5% |
| place | 2% | 9% | 5% | **89%** |

![Swap matrix](figures/swap_matrix.png)

The row "nothing" is a control: the clip is rebuilt with no swap, so its values are the noise floor of the judges. Words (91%), expression (83%) and place (89%) follow the donor reliably. Voice follows in 59% of clips (56% for same-gender pairs, 62% for cross-gender pairs), up from 7% with no swap. An external gender classifier hears the donor's gender in 92% of 100 cross-gender swaps. Swapping words or expression also moves the voice judge (29% and 27%), so part of how a person sounds still travels with those tracks.

### 5.5 Words

| Audio | WER | CER | clips |
|---|---|---|---|
| original (dry) | 8% | 5% | 128 |
| original (in room) | 19% | 12% | 128 |
| reconstruction (dry input) | 7% | 4% | 128 |
| reconstruction (in-room input) | 27% | 18% | 128 |
| after speaker swap | 27% | 18% | 128 |
| after style swap | 34% | 23% | 128 |
| after background swap | 44% | 32% | 128 |
| full reconstruction (room re-rendered) | 38% | 25% | 128 |
| reconstruction, unseen sentence | 14% | 7% | 22 |

Rebuilding a dry clip costs no measurable intelligibility for this recogniser. Echo and noise do: word error is 19% on the original with echo only, and 27% when we rebuild from the clip with echo and noise. The "after swap" rows start from in-room clips, so compare them with 27%. Swapping the place adds a new room on top of dereverberated speech, which is hard for the recogniser. Whisper sometimes loops on short clips ("don don don"); three or more immediate repeats are collapsed to one in every row, originals included. All transcripts are in `results/metrics.json`.

### 5.6 Room impulse response

| Metric (unseen rooms and halls) | From `Z_bg` | Constant average room (baseline) |
|---|---|---|
| T60 error, 1 kHz | 0.12 s (14%) | 0.61 s |
| T60 correlation | 0.96 | 0 |
| Energy decay curve NMSE | -13.2 dB | -0.0 dB |
| Energy decay curve error | 3.2 dB | 35.9 dB |
| Energy decay relief error | 1.2 dB | 7.3 dB |
| Raw waveform NMSE | 2.4 dB | 0.9 dB |
| Direct-to-reverberant ratio error | 2.4 dB | |

![T60](figures/t60.png)

The decoded impulse response matches the true energy decay closely. The raw waveform NMSE is not meaningful for this kind of model and is worse than the baseline: we predict how energy decays, not the exact position of every reflection, so sample-level error stays above 0 dB. T60 figures cover rooms and halls; the street has no enclosed decay.

### 5.7 Reconstruction

| Metric | Ours (4 latents) | HiFi-GAN from the true mel (upper bound) |
|---|---|---|
| PESQ (wideband) | 1.18 | 1.98 |
| STOI | 0.54 | 0.79 |
| MCD (dB, lower is better) | 3.56 | 1.41 |
| SI-SNR (dB) | -33.8 | -23.9 |
| F0 correlation | 0.58 | |

PESQ and SI-SNR are low, and we expected that. Both reward closeness to the original waveform, while the decoder resynthesises speech from four compact latents with new phase; even the vocoder driven by the true mel scores -24 dB SI-SNR. Intelligibility (word error above) is the fairer measure, but the gap in STOI and MCD to the upper bound is real and audible as some loss of naturalness.

### 5.8 Description

Captions are generated from the latents: words by running ASR on the reconstruction, gender and emotion by linear read-outs, scene from the code itself. BLEU-4 **75.2**, gender correct 88%, emotion 40%, scene 96%. BERTScore is supported by the script but needs a Hugging Face model we could not download on the training machine, so it is not reported.

- reference: A male speaker saying 'the surface is slick' in a disgusted tone in a small room.
  - ours: A male speaker saying 'math surfaces slick' in a sad tone in a small room.
- reference: A female speaker saying 'i think i have a doctor's appointment' in a neutral tone in a noisy street.
  - ours: A female speaker saying 'i think i have a doctor's appointment' in a neutral tone in a noisy street.
- reference: A male speaker saying 'i'm on my way to the meeting' in a neutral tone in a small room.
  - ours: A male speaker saying 'i'm on my way to the meeting' in a disgusted tone in a small room.
- reference: A male speaker saying 'the surface is slick' in a disgusted tone in a large hall.
  - ours: A male speaker saying 'the surface is slick' in a disgusted tone in a large hall.

## 6. Qualitative examples

All files are in [`docs/samples`](samples). They come from two test actors in simulated test rooms and were picked as clear examples, so judge average quality by the tables above.

| File | What to listen for |
|---|---|
| `00`, `01` | the two source recordings, A and B |
| `02`, `03` | A rebuilt from its latents, with and without its room |
| `04` | A's words, expression and room with B's voice |
| `05` | A with B's expression |
| `06` | A in B's place |
| `07` | A's voice saying B's words. The words come out damaged here, because B was recorded in a very echoey hall |
| `08` to `11` | A in each scene of the codebook |
| `12` | voice interpolated from A to B in five steps |

## 7. Limitations

- **A swapped voice is similar to the donor, not a clone.** Next: train on many real speakers (LibriTTS, VCTK) and a larger decoder on a GPU.
- **Emotion is only partly separated: 37% in expression, 32% in words.** Next: model speaking rate as its own latent, since timing now travels with the words.
- **Strong echo costs words: 27% word error from room clips, 7% from dry ones.** Next: longer context and more room-augmented speech for the words encoder.
- **Rooms are simulated, and noise is rebuilt as steady noise.** Next: test on measured rooms (BUT ReverbDB) and add time-varying noise.
- English only, and evaluated on acted speech from one dataset.
- Because voices can be swapped, use recordings only with the speaker's consent.

## 8. Related work

- FACodec in [NaturalSpeech 3](https://arxiv.org/abs/2403.03100) factorises speech into content, prosody, timbre and acoustic detail. It has no separate, readable room.
- [Disentangling speech from surroundings](https://arxiv.org/abs/2203.15578) and [Acoustic teleportation](https://arxiv.org/abs/2510.13221) separate speech from its environment in a neural codec, but do not split the speech itself into words, voice and style.
- Our contribution is the combination: four factors at once, a different representation type for each, speaker-relative style, and a room latent decoded into physical parameters.
- CREMA-D: Cao et al., [IEEE Trans. Affective Computing, 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618).

## 9. Reproduce

See the [README](../README.md#train-it-yourself). Training used a 2-core CPU machine without a GPU.
