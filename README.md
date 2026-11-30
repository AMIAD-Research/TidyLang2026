# TidyLang2026

Few-shot spoken language recognition for the [TidyLang 2026 challenge](https://tidylang2026.github.io/).

The system is
described in:

> Y. Jelassi, R. Duroselle, P. Serrano, J.-F. Bonastre, **"Few-shot spoken
> language recognition under the TidyLang challenge"**, IEEE Spoken Language
> Technology Workshop (SLT), Palermo, Italy, 2026.

<p align="center">
  <img src="2248967.png" width="40" alt="2nd place">
  &nbsp;<strong>Our system ranked 2nd.</strong>
</p>

The challenge tasks :

- **Task 1 (Language identification)**: closed-set classification across the
  35 training languages.
- **Task 2 (Unseen language recognition)**: few-shot language recognition,
  where a target language is represented by only 20-65 seconds of enrollment
  speech from a language unseen during training.



## Architecture

![TidyLang 2026 system architecture](pipeline_architecture.png)

*A frozen SSL encoder (1) feeds an MHFA head that pools its
frame-level embeddings into one utterance embedding, trained with an AAM objective.
An optional Binary
AutoEncoder is used(2). A scoring backend (3) then scores the embeddings for
both closed-set language identification (Task 1) and few-shot language
recognition (Task 2).*

## Installation

```bash
git clone <this-repo> && cd TidyLang2026
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Requires Python >= 3.10. See `pyproject.toml` / `requirements.txt` for exact
dependency versions (PyTorch >= 2.8, Transformers >= 4.52, ...).

## Data

Please see [`data/README.md`](data/README.md) for the
expected file layout and formats, and https://tidylang2026.github.io/ for how
to obtain the TidyLang / TidyVoice data.


### 1. Train the classification head


```bash
# Stage 1: fixed 3s segments
python scripts/train.py \
  --unified_manifest data/manifests/training_manifest.txt \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --out_dir checkpoints/stage1 \
  --ssl_model microsoft/wavlm-large \
  --stage 1 --segment_seconds 3.0 \
  --batch_size 70 --num_epochs 15

# Stage 2: variable-length fine-tune from the stage-1 checkpoint
python scripts/train.py \
  --unified_manifest data/manifests/training_manifest.txt \
  --dataset_roots /path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev \
  --out_dir checkpoints/stage2 \
  --ssl_model microsoft/wavlm-large \
  --stage 2 --segment_seconds_min 1.0 --segment_seconds_max 10.0 \
  --init_checkpoint checkpoints/stage1/best_checkpoint.pt \
  --learning_rate 1e-5 --batch_size 70 --num_epochs 10
```


### 2. Evaluate Task 1 (identification)

The cosine backend :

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

BA-LR additionally needs to train Binary AutoEncoder:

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

## License

MIT -- see [LICENSE](LICENSE).
