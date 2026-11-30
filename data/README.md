# Data

This directory is not versioned (see `.gitignore`): the TidyLang data is
distributed by the challenge organizers, not redistributed in this repo. See
https://tidylang2026.github.io/ for registration and download instructions,
and the TidyVoice paper (Farhadipour et al., 2026,
https://arxiv.org/abs/2601.16358) for the underlying dataset.

Expected layout (paths used by default in `configs/*.sh` and the examples in
the main README):

```
data/
├── manifests/
│   └── training_manifest.txt      # training + dev manifest, flags 1/2/3
└── trials/
    ├── enrollment_manifest.tsv    # dev few-shot enrollment sets (5 unseen languages)
    └── trials_Dev.txt             # dev trial pairs with ground-truth labels
```

For the final (unlabeled) Codabench evaluation round, place the official
files anywhere and point `scripts/predict_submission.py` at them directly
(they are not expected under `data/`):

```
tl26_lid.txt      # file list for Task 1 identification
tl26_enroll.tsv   # enrollment sets for the 40 unseen evaluation languages
tl26_pairs.txt    # (enrollment_id, test_file) pairs for Task 2 scoring
```

## File formats

- **`manifests/training_manifest.txt`** -- tab-separated, one utterance per
  line: `flag<TAB>relative_path<TAB>language`.
  - `flag=1`: training data (new speakers, all 35 languages).
  - `flag=2`: validation, new speakers, same 35 languages.
  - `flag=3`: validation, known speakers, different (cross-lingual) language.
  - `relative_path` is resolved against every directory passed to
    `--dataset_roots` (first match wins), so it works whether your audio
    lives in one folder or is split across a `_Train` / `_Dev` pair.

- **`trials/enrollment_manifest.tsv`** -- tab-separated, one *enrollment
  identity* per line: `enrollment_id<TAB>file_1<TAB>...<TAB>file_n`. The
  files listed for one identity total 20-65 seconds of speech and define the
  few-shot representation of one target language (Task 2).

- **`trials/trials_Dev.txt`** -- whitespace-separated, one trial per line:
  `label enrollment_id test_utterance`, with `label` 1 = target (the test
  utterance's language matches the enrollment identity's) or 0 = non-target.

- **`tl26_enroll.tsv`** / **`tl26_pairs.txt`** / **`tl26_lid.txt`** -- same
  shapes as above but without ground-truth labels (`tl26_pairs.txt` omits
  the leading `label` column); these are what `predict_submission.py`
  consumes to produce a Codabench submission.
