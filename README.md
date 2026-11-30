# TidyLang2026

Few-shot spoken language recognition for the [TidyLang 2026 challenge](https://tidylang2026.github.io/).

This repository is a clean, from-scratch implementation of the system
described in:

> Y. Jelassi, R. Duroselle, P. Serrano, J.-F. Bonastre, **"Few-shot spoken
> language recognition under the TidyLang challenge"**, IEEE Spoken Language
> Technology Workshop (SLT), Palermo, Italy, 2026.

It covers both challenge tasks end to end -- **training**, **inference**
(embedding extraction + scoring) and **evaluation** -- for:

- **Task 1 -- Language identification**: closed-set classification across the
  35 training languages.
- **Task 2 -- Unseen language recognition**: open-set, few-shot verification,
  where a target language is represented by only 20-65 seconds of enrollment
  speech from a language never seen during training.

> **Note on scope.** This is an independent reimplementation written for a
> clean public release, built from the paper's equations and architecture
> description rather than copied from the original (internal, experiment-sprawl)
> research codebase. It aims to be methodologically faithful -- the model,
> backends and metrics match the paper's Sections III-V -- but exact numbers
> will vary with hyperparameters, data splits and hardware, and have not been
> benchmarked against Table I-IV here.

## Architecture

Three modules, matching the paper (Fig. 1):

1. **Frozen SSL encoder** (`tidylang/encoder.py`) -- any HuggingFace speech
   model (wav2vec2, WavLM, XLS-R, MMS, ...) exposing per-layer hidden states.
   Entirely frozen; only produces frame-level features.
2. **MHFA classification head** (`tidylang/mhfa.py`) -- Multi-Head Factorized
   Attention pooling ([Peng et al., SLT 2022](https://github.com/JunyiPeng00/SLT22_MultiHead-Factorized-Attentive-Pooling))
   that learns a layer-wise combination of the frozen encoder's hidden states
   and attends over time to produce one utterance embedding, trained with an
   **Additive Angular Margin (AAM / ArcFace)** loss (`tidylang/losses.py`).
   Optionally followed by a **Binary AutoEncoder** (`tidylang/bae.py`) that
   turns embeddings into binary "attribute activation vectors" for the BA-LR
   backend.
3. **Scoring backend** (`tidylang/backends/`) -- three interchangeable
   backends, all exposing the same `fit` / `enroll` / `log_likelihoods` /
   `verification_score` / `score_matrix` interface:
   - **Cosine** (`cosine.py`): similarity to a class centroid. No background
     model to estimate -- this is exactly the trained classifier's row
     vectors for Task 1.
   - **PLDA** (`plda.py`): two-covariance Gaussian PLDA (Ioffe, 2006) on
     PCA-reduced, length-normalized embeddings.
   - **BA-LR** (`balr.py`): Binary Attribute Likelihood Ratio, a
     Beta-Bernoulli model over the BAE's binary codes, fit with Minka's
     fixed-point algorithm; same mechanism used in e.g. Ben-Amor & Bonastre's
     explainable speaker verification work.

For PLDA and BA-LR, `fit()` estimates the shared background parameters from
the training languages, and a separate `enroll()` projects a handful of
utterances for a *new, unseen* language through that frozen background --
matching the paper's two-step protocol (Fig. 2) and the challenge's few-shot
setting for Task 2.

## Installation

```bash
git clone <this-repo> && cd TidyLang2026
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Requires Python >= 3.10. See `pyproject.toml` / `requirements.txt` for exact
dependency versions (PyTorch >= 2.8, Transformers >= 4.52, ...).

## Data

Not included in this repo -- see [`data/README.md`](data/README.md) for the
expected file layout and formats, and https://tidylang2026.github.io/ for how
to obtain the TidyLang / TidyVoice data.

## Quick start

All scripts are run directly (`python scripts/<name>.py ...`) from the repo
root after `pip install -e .`; pass `--help` to any of them for the full
argument list.

### 1. Train the classification head

Two-stage recipe (Section IV-B): a fixed-length warmup, then a
variable-length fine-tune. The SSL encoder stays frozen throughout --
`scripts/train.py` only updates the MHFA head and the AAM classifier.

```bash
# Stage 1: fixed 3s segments
python scripts/train.py \
  --unified_manifest data/manifests/training_manifest.txt \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --out_dir checkpoints/stage1 \
  --ssl_model microsoft/wavlm-large \
  --stage 1 --segment_seconds 3.0 \
  --batch_size 70 --num_epochs 15

# Stage 2: variable-length (1-10s) fine-tune from the stage-1 checkpoint
python scripts/train.py \
  --unified_manifest data/manifests/training_manifest.txt \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --out_dir checkpoints/stage2 \
  --ssl_model microsoft/wavlm-large \
  --stage 2 --segment_seconds_min 1.0 --segment_seconds_max 10.0 \
  --init_checkpoint checkpoints/stage1/best_checkpoint.pt \
  --learning_rate 1e-5 --batch_size 70 --num_epochs 10
```

See `configs/train_stage1.sh` / `configs/train_stage2.sh` for ready-to-edit
wrapper scripts.

### 2. Evaluate Task 1 (identification)

The cosine backend needs no fitting -- it's exactly the trained classifier:

```bash
python scripts/evaluate_task1.py \
  --checkpoint_dir checkpoints/stage2 \
  --manifest_file data/manifests/training_manifest.txt --split_flag 2 \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --backend cosine
```

For PLDA or BA-LR, fit the backend on the training manifest first:

```bash
python scripts/fit_backend.py --backend plda \
  --checkpoint_dir checkpoints/stage2 \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --manifest_file data/manifests/training_manifest.txt \
  --output checkpoints/plda_background.pkl

python scripts/evaluate_task1.py \
  --checkpoint_dir checkpoints/stage2 --backend plda \
  --backend_path checkpoints/plda_background.pkl \
  --manifest_file data/manifests/training_manifest.txt --split_flag 2 \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev
```

BA-LR additionally needs a pretrained Binary AutoEncoder:

```bash
python scripts/train_bae.py \
  --checkpoint_dir checkpoints/stage2 \
  --manifest_file data/manifests/training_manifest.txt \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --output checkpoints/bae.pt

python scripts/fit_backend.py --backend balr \
  --checkpoint_dir checkpoints/stage2 --bae_checkpoint checkpoints/bae.pt \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --manifest_file data/manifests/training_manifest.txt \
  --output checkpoints/balr_background.pkl
```

### 3. Evaluate Task 2 (few-shot verification)

Enroll the (unseen) dev languages into the background backend, then score
the trial list and report EER / minDCF:

```bash
python scripts/fit_backend.py --backend plda \
  --checkpoint_dir checkpoints/stage2 \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --enrollment_manifest data/trials/enrollment_manifest.tsv \
  --init_backend checkpoints/plda_background.pkl \
  --output checkpoints/plda_dev_enrolled.pkl

python scripts/evaluate_task2.py \
  --checkpoint_dir checkpoints/stage2 --backend plda \
  --backend_path checkpoints/plda_dev_enrolled.pkl \
  --trials_file data/trials/trials_Dev.txt \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev
```

(Cosine needs no background fit -- pass `--backend cosine` and omit
`--init_backend` in the `fit_backend.py` call.)

See `configs/fit_and_evaluate.sh` for the full pipeline in one script.

### 4. Produce a Codabench submission

```bash
python scripts/predict_submission.py \
  --checkpoint_dir checkpoints/stage2 \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --lid_file_list /path/to/tl26_lid.txt \
  --enroll_manifest /path/to/tl26_enroll.tsv \
  --pairs_file /path/to/tl26_pairs.txt \
  --task1_backend cosine \
  --task2_backend plda --task2_background_backend checkpoints/plda_background.pkl \
  --zip_path submission.zip
```

This writes `tl26_lid.txt` and `tl26_pairs.txt` (one prediction per line, in
the input order) and zips them at the archive root, ready to upload.

## Repository structure

```
tidylang/              # library
├── encoder.py          # Module 1: frozen SSL encoder
├── mhfa.py              # Module 2: MHFA pooling head
├── losses.py            # Module 2: AAM / ArcFace classifier
├── bae.py                # Module 2: Binary AutoEncoder (for BA-LR)
├── model.py              # end-to-end LanguageRecognitionModel
├── backends/             # Module 3: cosine / PLDA / BA-LR
├── data.py                # manifest / enrollment / trial readers
├── audio.py                # waveform I/O, cropping, batch segment sampling
├── embeddings.py            # batched embedding extraction (+ caching)
├── metrics.py                 # micro/macro accuracy, EER, minDCF
└── submission.py                # Codabench output writers

scripts/                # CLI entry points (train / fit / evaluate / predict)
configs/                 # example shell scripts for the two-stage recipe
tests/                    # unit tests (metrics, backends, model components)
data/                      # not versioned -- see data/README.md
```

## Testing

```bash
pip install -e .
python -m unittest discover -s tests -v
```

The test suite covers metrics (EER/minDCF correctness), all three backends
(fit/enroll/score consistency, save/load round-trips, few-shot verification
sanity on synthetic Gaussian/binary data) and the model components (MHFA,
AAM classifier, Binary AutoEncoder) -- all offline, no audio or network
access required.

## Citation

```bibtex
@inproceedings{jelassi2026tidylang,
  title     = {Few-shot spoken language recognition under the {TidyLang} challenge},
  author    = {Jelassi, Yosra and Duroselle, Rapha{\"e}l and Serrano, Pierre and Bonastre, Jean-Fran{\c{c}}ois},
  booktitle = {IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026}
}
```

The TidyLang challenge is built on the TidyVoice dataset:

```bibtex
@misc{farhadipour2026tidyvoice,
  title         = {TidyVoice: A Curated Multilingual Dataset for Speaker Verification Derived from Common Voice},
  author        = {Farhadipour, Aref and Marquenie, Jan and Madikeri, Srikanth and Chodroff, Eleanor},
  year          = {2026},
  eprint        = {2601.16358},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS}
}
```

## License

MIT -- see [LICENSE](LICENSE).
