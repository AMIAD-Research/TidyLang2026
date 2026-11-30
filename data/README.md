# Data

This directory is not versioned (see `.gitignore`): the TidyLang data is
distributed by the challenge organizers, not redistributed in this repo. See
https://tidylang2026.github.io/ for download instructions,
and the TidyVoice paper (Farhadipour et al., 2026,
https://arxiv.org/abs/2601.16358) for the underlying dataset.

Expected layout :

```
data/
├── manifests/
│   └── training_manifest.txt      # training + dev manifest, flags 1/2/3
└── trials/
    ├── enrollment_manifest.tsv    # dev few-shot enrollment sets (5 unseen languages)
    └── trials_Dev.txt             # dev trial pairs with ground-truth labels
```

For the final (unlabeled) Codabench evaluation, `scripts/predict_submission.py` at them directly :

```
tl26_lid.txt      # file list for Task 1 identification
tl26_enroll.tsv   # enrollment sets for the 40 unseen evaluation languages
tl26_pairs.txt    # (enrollment_id, test_file) pairs for Task 2 scoring
```


