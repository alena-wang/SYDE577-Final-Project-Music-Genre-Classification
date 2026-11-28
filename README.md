# SYDE 577 · Music Genre Classification

This project compares three fully connected classifiers on 71 GTZAN audio features. `deep-matched` has three hidden layers and the same number of trainable parameters as the shallow model.

| Model | Architecture | Trainable parameters | Validation accuracy | Held-out test accuracy |
|---|---|---:|---:|---:|
| `shallow` | 71 → 64 → 10 | 5,258 | 68.27% ± 1.53 pp | 68.27% ± 4.28 pp |
| `deep` | 71 → 128 → 64 → 32 → 10 | 19,882 | 69.73% ± 3.42 pp | 66.13% ± 2.33 pp |
| `deep-matched` | 71 → 48 → 26 → 14 → 10 | 5,258 | 65.33% ± 3.16 pp | 63.47% ± 4.04 pp |

Accuracies are mean ± sample standard deviation across seeds 577–581; pp means percentage points. On this fixed split, the matched deep model averaged 4.80 pp below the shallow model on held-out accuracy.

The duplicate-aware split uses seed 577 and contains 699 training, 150 validation, and 150 test recordings. All three models use training-only feature standardization, ReLU, Adam at 0.001, cross-entropy, batch size 32, at most 100 epochs, patience 12, and zero dropout.

### Three-model results and figures

- [Validation vs. test accuracy](runs/deep-matched-study/evaluation/validation-vs-test.png)
- [Training and validation accuracy and loss curves](runs/deep-matched-study/evaluation/learning-curves.png)
- [Training–validation accuracy gaps](runs/deep-matched-study/evaluation/generalization-gaps.png)
- [Held-out confusion matrices](runs/deep-matched-study/evaluation/test-confusion-matrices.png)
- Overall metrics: [five-seed summary](runs/deep-matched-study/evaluation/combined-comparison.csv) · [per-seed CSV](runs/deep-matched-study/evaluation/combined-per-run.csv)
- Per-genre precision, recall, and F1: [five-seed summary](runs/deep-matched-study/evaluation/test-per-genre.csv) · [per-seed CSV](runs/deep-matched-study/evaluation/test-per-genre-per-run.csv)

See [the full report](PARAMETER_MATCHED_RESULTS.md) for the parameter calculations, complete metric tables, confusion-count CSVs, and limitations.

## Setup

From the project root, use a fresh virtual environment. This clean run extracted only code, tests, and documentation from the submission ZIP. The raw WAVs were read through a local symbolic link. The feature cache, dataset, checkpoints, tables, and figures were generated here. The local virtual environment uses the installed dependency versions from the submission environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For a clean run, obtain the [GTZAN WAV mirror](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) and place or link `genres_original` under `data/raw/`. Start with an empty processed directory.

```sh
python -m genre.preprocess --raw data/raw --output data/processed --split-seed 577
```

## Training and validation

The default grid selects **shallow and deep across five seeds**. The existing `runs/training/` directory contains the six-configuration reproducibility run. Use a fresh output path for a two-baseline run. A matching plan in the same directory resumes completed runs.

```sh
python -m genre.experiments --dry-run
python -m genre.experiments --output runs/baseline-training
```

The optional experiments use the deep model. Select the deep baseline alongside the variants to compare learning rates (0.0001, 0.001, 0.01) or dropout (0, 0.2, 0.5) on validation:

```sh
python -m genre.experiments --configs deep deep-lr-0.0001 deep-lr-0.01 --output runs/learning-rate
python -m genre.experiments --configs deep deep-dropout-0.2 deep-dropout-0.5 --output runs/dropout
```

For one training run, use `python -m genre.train --model shallow --seed 577 --output runs/shallow-example` or change `--model` to `deep` and specify a new output directory. Each full run saves the first checkpoint with the highest validation accuracy, a CSV history, learning curves, and run metadata.

## Original baseline evaluation

The 30 original checkpoints in `runs/training/` were trained from the freshly rebuilt data. The baseline-only held-out evaluation follows the [original evaluation plan](evaluation-plan.md). The [project guide](PROJECT_GUIDE.md) provides background on the submitted study.

The complete grid and evaluation were run with the following commands in a clean output location. To score the saved checkpoints again here, substitute a fresh evaluation directory for `runs/evaluation` in the setup commands and pass it to both evaluator stages with `--output`:

```sh
python -m genre.experiments --configs shallow deep deep-lr-0.0001 deep-lr-0.01 deep-dropout-0.2 deep-dropout-0.5 --output runs/training
mkdir runs/evaluation
cp evaluation-plan.md runs/evaluation/
python -m genre.evaluate audit --source runs/training
python -m genre.evaluate test --source runs/training
```

See [the original validation comparison](runs/training/comparison.csv), [the baseline test comparison](runs/evaluation/test-comparison.csv), and [the baseline per-seed test metrics](runs/evaluation/test-per-run.csv). Regenerated feature and split files matched the original study's hashes.

Evaluation checks the fixed dataset hash, verifies checkpoint architecture and normalization against the data, and reproduces validation metrics before test scoring. Test results include cross-entropy, accuracy, macro precision, recall, and F1. In `test-confusion-matrices.png`, rows are actual genres and columns are predicted genres. The diagonal counts correct predictions. Each panel sums five seeds scoring the same 150 recordings. The plots show sample standard deviations across the five seeds on the same split. Test results are for final reporting. Use validation for architecture or hyperparameter selection.

## Reproduce the parameter-matched experiment

These commands use the checked-in feature archive and the original shallow and deep checkpoints. They train only `deep-matched`, then audit all 15 checkpoints on training and validation before scoring the holdout. See the [held-out protocol](parameter-matched-evaluation-plan.md) for checkpoint selection and scoring details. Use fresh output paths as shown below.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
python -m genre.experiments --configs deep-matched --seeds 577 578 579 580 581 \
  --output runs/deep-matched-reproduction/training
python -m genre.matched_study audit --matched-source runs/deep-matched-reproduction/training \
  --output runs/deep-matched-reproduction/evaluation
python -m genre.matched_study test --matched-source runs/deep-matched-reproduction/training \
  --output runs/deep-matched-reproduction/evaluation
```
