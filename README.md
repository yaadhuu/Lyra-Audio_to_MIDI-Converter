# Lyra: piano audio to MIDI

[![CI](https://github.com/yaadhuu/Lyra-Audio_to_MIDI-Converter/actions/workflows/ci.yml/badge.svg)](https://github.com/yaadhuu/Lyra-Audio_to_MIDI-Converter/actions/workflows/ci.yml)

Lyra transcribes solo piano recordings into MIDI. It turns audio into a constant-Q spectrogram, predicts note onsets and active notes for all 88 keys with a CNN + BiGRU network, and decodes those predictions into notes.

It started as a four-person course project at VIT-AP (Midhun Raj, Praneeth G, Aanandh Raja, Yeadhu Krishna P). This repository is version 2: I audited the original pipeline, found the bugs listed under [What v2 fixes](#what-v2-fixes), and rebuilt training, evaluation and inference around them.

```
audio ──► CQT (264 bins, 3 per semitone, from A0) ──► CNN ──► BiGRU ──► onset head ─┐
                                                             │                     ▼
                                                             └──► BiGRU ◄── onset probs
                                                                    │
                                                                    ▼
                                                               frame head ──► onset-gated decoding ──► MIDI
```

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (use bin/activate on macOS/Linux)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python smoke_test.py      # synthetic audio -> prepare -> train -> evaluate -> MIDI, a few minutes on CPU
pytest                    # unit tests
```

Transcribe a recording with a trained checkpoint:

```bash
python transcribe.py song.wav --ckpt runs/lyra/best.pt --out song.mid --plot song.png
```

Run the web demo (upload audio, download MIDI, see the piano roll):

```bash
pip install gradio
python app.py --ckpt runs/lyra/best.pt
```

## Training on OMAPS

The [OMAPS dataset](https://github.com/itec-hust/OMAPS) has 106 recordings (80 train, 26 test, about 216 minutes) of a Yamaha P-115 with MIDI-aligned labels. The labels are in [`data/OMAPS-labels`](data/OMAPS-labels); the audio is about 2.8 GB, so it is downloaded rather than committed.

The easiest route is the notebook [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb), which runs everything on a free Colab or Kaggle GPU. Locally:

```bash
git clone --depth 1 https://github.com/itec-hust/OMAPS data/OMAPS
python prepare_data.py --data-root data/OMAPS --out processed_v2
python train.py --data processed_v2 --size base --epochs 80      # GPU
python train.py --data processed_v2 --size small --epochs 40     # CPU
python evaluate.py --ckpt runs/lyra/best.pt --data processed_v2/test
```

`train.py` holds out 10% of the training files for validation, selects the checkpoint and tunes the decoding thresholds on that split, and only then scores the test set once. Results land in `runs/lyra/results.json`.

## Pretrained baseline and fine-tuning

OMAPS has about 3.5 hours of audio, which limits any model trained on it alone. As a comparison point, Lyra also wraps the high-resolution piano model of Kong et al., trained on MAESTRO (about 200 hours), in [`lyra/pretrained.py`](lyra/pretrained.py):

```bash
python pretrained_eval.py --data data/OMAPS --split test              # MAESTRO model, unchanged
python finetune_pretrained.py --data data/OMAPS --out runs/finetune   # fine-tune on OMAPS train
python pretrained_eval.py --ckpt runs/finetune/best.pth --split test
```

Fine-tuning uses the same rules as `train.py`: the checkpoint and thresholds are chosen on a validation split of the training files, the untouched pretrained model (epoch 0) is one of the candidates, and the test split is scored once. Targets follow the original model: onset and offset regression targets that peak at the exact event time and fall to zero 50 ms away. BatchNorm statistics stay frozen, and the velocity head is not trained because OMAPS has no velocity labels.

## Design

| Part | Choice | Why |
| --- | --- | --- |
| Features (`lyra/features.py`) | Log-magnitude CQT, 264 bins with each key centred in its 3-bin group, fixed −60 to +40 dB range | Each piano key maps to exactly 3 bins, and the same normalisation is used everywhere |
| Model (`lyra/model.py`) | CNN front end that pools frequency to one column per key, then two BiGRU stacks | Onset and frame heads as in *Onsets and Frames*; the frame stack sees the onset predictions |
| Labels (`lyra/data.py`) | Frame targets plus 2-frame onset targets | Lets the decoder split repeated notes on the same key |
| Training (`train.py`) | Random crops, AdamW + OneCycle, EMA weights, mixed precision on GPU | Pitch-shift, gain, noise and SpecAugment-style masking |
| Decoding (`lyra/decode.py`) | A note starts at an onset peak and lasts while frame probability stays above the threshold | Thresholds are tuned on validation, never on test |
| Metrics (`lyra/metrics.py`) | `mir_eval` note F1 (50 ms onset tolerance), note-with-offset F1, frame F1 | Note-level F1 is the standard transcription metric; frame accuracy is about 98% even for an empty prediction |

Model sizes:

| Size | Parameters | Use |
| --- | --- | --- |
| small | 0.85 M | CPU training and inference |
| base | 1.9 M | Single consumer GPU |
| large | 3.9 M | Best accuracy |

The v1 model had 26.7 M parameters.

## Results

**v1 (course project).** Frame-level on the OMAPS test split: precision 0.72, recall 0.55, F1 0.62 in the project report; the best notebook run reached precision 0.71, recall 0.60, F1 0.65. Both numbers are optimistic, because v1 chose its checkpoint and its 0.96 threshold on that same test split.

**v2.** Run the notebook and fill in this table from the three result files. Every row is note-level `mir_eval` F1 on the OMAPS test split, scored once.

| Model | Note-onset F1 | Note + offset F1 | Frame F1 |
| --- | --- | --- | --- |
| Lyra v2, trained on OMAPS only | | | |
| Kong et al. MAESTRO model, no fine-tuning | | | |
| Kong et al. MAESTRO model, fine-tuned on OMAPS | | | |

## What v2 fixes

| Problem in v1 | Effect | Fix in v2 |
| --- | --- | --- |
| CQT started at C1 (MIDI 24) with 84 bins | The 3 lowest keys were invisible and bins did not line up with the 88 label columns | 264 bins from A0, 3 per key |
| Spectrograms min-max normalised per file in training, raw dB in `predict.py` | The model saw different inputs at test time | One shared feature function with a fixed dB range |
| `predict.py` imported three modules that were not in the repo | Inference did not run | `transcribe.py` writes MIDI and a piano roll |
| Frame-only output | Repeated notes merged into one long note | Onset head and onset-gated decoding |
| Checkpoint and threshold chosen on the test set | Reported scores were inflated | Validation split for selection, test scored once |
| Frame accuracy as the headline metric | Near 98% even when nothing is predicted | `mir_eval` note-level and frame-level precision, recall, F1 |
| 4× time pooling, then interpolation back | Lost onset timing | Full time resolution |
| Hard-coded local data path and W&B account | Ran only on one machine | Command-line arguments |
| A README table claiming about 93% F1 | Not supported by any evaluation output | Removed; numbers above come from the notebooks and report |

The v1 code is kept in [`legacy/`](legacy) for reference.

## Project layout

```
lyra/                  package: features, data, model, decoding, metrics, inference, EMA, plotting
train.py               training, validation-based selection, threshold tuning, single test run
evaluate.py            score a checkpoint on a prepared split
transcribe.py          audio file -> MIDI (+ piano-roll PNG)
pretrained_eval.py     score the MAESTRO-pretrained (or fine-tuned) model on OMAPS
finetune_pretrained.py fine-tune the MAESTRO-pretrained model on OMAPS
prepare_data.py        audio + labels -> cached CQT features and targets
app.py                 Gradio demo
smoke_test.py          end-to-end run on synthetic audio
tests/                 unit tests (feature alignment, labels, decoding, metrics, model shapes)
notebooks/             Colab/Kaggle training notebook
data/OMAPS-labels/     OMAPS annotations (onset, offset, MIDI pitch)
legacy/                original v1 code
```

## References

- C. Hawthorne et al., *Onsets and Frames: Dual-Objective Piano Transcription*, ISMIR 2018.
- Q. Kong et al., *High-resolution Piano Transcription with Pedals by Regressing Onset and Offset Times*, IEEE/ACM TASLP 2021.
- C. Schörkhuber and A. Klapuri, *Constant-Q Transform Toolbox for Music Processing*, SMC 2010.
- OMAPS dataset, [itec-hust/OMAPS](https://github.com/itec-hust/OMAPS).
