# Parameter-matched depth experiment

At the same **5,258 trainable parameters**, the original shallow model averaged **68.27%** held-out accuracy and the parameter-matched deep model averaged **63.47%**. The original, wider deep model averaged **66.13%**. These are descriptive comparisons across five training seeds on one fixed split.

## Experimental design

| Configuration | Architecture | Hidden layers | Trainable parameters (weights + biases) |
|---|---|---:|---|
| `shallow` | 71 → 64 → 10 | 1 | 72×64 + 65×10 = **5,258** |
| `deep` | 71 → 128 → 64 → 32 → 10 | 3 | 72×128 + 129×64 + 65×32 + 33×10 = **19,882** |
| `deep-matched` | 71 → 48 → 26 → 14 → 10 | 3 | 72×48 + 49×26 + 27×14 + 15×10 = 3,456 + 1,274 + 378 + 150 = **5,258** |

Each affine layer contributes `(input width + 1) × output width`; ReLU adds no trainable parameters. All runs used ReLU after each hidden layer, no dropout, Adam at 0.001, cross-entropy, batch size 32, at most 100 epochs, and patience 12. The first epoch with the highest validation accuracy supplied the checkpoint. Seeds 577–581 were used for all architectures; only `deep-matched` was newly trained.

The [held-out protocol](parameter-matched-evaluation-plan.md) was written before scoring the new checkpoints. The audit matched the feature archive and split manifest hashes to the archived inputs, verified the fixed 699/150/150 partitions and feature order, recomputed the saved scaler from the 699 training rows, and reproduced validation accuracy and loss at each selected checkpoint. All 15 checkpoints were scored with frozen weights in evaluation mode. The learning curves use the epoch logs, whose training metrics are collected while weights update; the table and gap plot instead use frozen-checkpoint training metrics.

## Overall performance

Entries are mean ± **sample standard deviation** across five seeds (accuracy means in %, accuracy SDs and gaps in percentage points). Loss is mean cross-entropy per recording. Macro metrics are measured on the test set and weight genres equally. Test macro recall equals test accuracy here because every genre has the same test support.

| Metric | Shallow | Deep | Deep-matched |
|---|---:|---:|---:|
| Training accuracy (%) | 92.90 ± 9.42 | 97.77 ± 2.42 | 93.53 ± 5.77 |
| Training loss | 0.3139 ± 0.2920 | 0.1165 ± 0.0951 | 0.2540 ± 0.1802 |
| Validation accuracy (%) | 68.27 ± 1.53 | 69.73 ± 3.42 | 65.33 ± 3.16 |
| Validation loss | 1.0472 ± 0.0690 | 1.2877 ± 0.1737 | 1.4517 ± 0.4352 |
| Held-out test accuracy (%) | 68.27 ± 4.28 | 66.13 ± 2.33 | 63.47 ± 4.04 |
| Held-out test loss | 1.0636 ± 0.0633 | 1.3350 ± 0.1637 | 1.4645 ± 0.3869 |
| Training − validation accuracy (pp) | 24.64 ± 8.43 | 28.03 ± 3.03 | 28.20 ± 5.37 |
| Test macro precision | 0.6865 ± 0.0573 | 0.6793 ± 0.0213 | 0.6372 ± 0.0458 |
| Test macro recall | 0.6827 ± 0.0428 | 0.6613 ± 0.0233 | 0.6347 ± 0.0404 |
| Test macro F1 | 0.6769 ± 0.0517 | 0.6608 ± 0.0242 | 0.6267 ± 0.0422 |
| Selected epoch | 35.80 ± 17.70 | 24.00 ± 7.21 | 37.80 ± 17.48 |
| Trainable parameters | 5,258 ± 0 | 19,882 ± 0 | 5,258 ± 0 |

## Held-out per-genre performance

Cells list **precision / recall / F1**, each as mean ± sample SD. The metrics are computed separately per seed before averaging. Each genre has 15 unique test recordings; the confusion matrices pool five predictions per recording, not five independent test sets.

| Genre | Shallow (P / R / F1) | Deep (P / R / F1) | Deep-matched (P / R / F1) |
|---|---|---|---|
| blues | 0.792 ± 0.133 / 0.773 ± 0.037 / 0.778 ± 0.077 | 0.821 ± 0.060 / 0.760 ± 0.060 / 0.786 ± 0.014 | 0.695 ± 0.058 / 0.760 ± 0.076 / 0.726 ± 0.063 |
| classical | 0.973 ± 0.037 / 0.933 ± 0.047 / 0.952 ± 0.031 | 0.882 ± 0.106 / 0.893 ± 0.076 / 0.883 ± 0.062 | 0.917 ± 0.072 / 0.867 ± 0.067 / 0.891 ± 0.065 |
| country | 0.568 ± 0.107 / 0.467 ± 0.125 / 0.510 ± 0.119 | 0.679 ± 0.167 / 0.560 ± 0.112 / 0.605 ± 0.109 | 0.566 ± 0.131 / 0.453 ± 0.073 / 0.502 ± 0.095 |
| disco | 0.394 ± 0.136 / 0.267 ± 0.149 / 0.314 ± 0.152 | 0.448 ± 0.091 / 0.320 ± 0.056 / 0.367 ± 0.045 | 0.292 ± 0.126 / 0.173 ± 0.101 / 0.215 ± 0.108 |
| hiphop | 0.713 ± 0.053 / 0.653 ± 0.030 / 0.681 ± 0.032 | 0.646 ± 0.045 / 0.613 ± 0.119 / 0.625 ± 0.083 | 0.596 ± 0.105 / 0.653 ± 0.030 / 0.620 ± 0.068 |
| jazz | 0.765 ± 0.053 / 0.853 ± 0.030 / 0.806 ± 0.035 | 0.716 ± 0.088 / 0.800 ± 0.047 / 0.752 ± 0.041 | 0.694 ± 0.079 / 0.853 ± 0.056 / 0.763 ± 0.058 |
| metal | 0.815 ± 0.122 / 0.707 ± 0.037 / 0.755 ± 0.074 | 0.763 ± 0.020 / 0.600 ± 0.094 / 0.668 ± 0.064 | 0.864 ± 0.089 / 0.613 ± 0.056 / 0.713 ± 0.020 |
| pop | 0.708 ± 0.087 / 0.920 ± 0.073 / 0.800 ± 0.082 | 0.719 ± 0.026 / 0.853 ± 0.087 / 0.779 ± 0.041 | 0.681 ± 0.051 / 0.813 ± 0.030 / 0.740 ± 0.032 |
| reggae | 0.737 ± 0.045 / 0.667 ± 0.067 / 0.698 ± 0.045 | 0.758 ± 0.085 / 0.680 ± 0.073 / 0.713 ± 0.058 | 0.687 ± 0.088 / 0.627 ± 0.060 / 0.653 ± 0.061 |
| rock | 0.400 ± 0.045 / 0.587 ± 0.087 / 0.475 ± 0.057 | 0.361 ± 0.034 / 0.533 ± 0.082 / 0.429 ± 0.043 | 0.380 ± 0.112 / 0.533 ± 0.205 / 0.443 ± 0.147 |

Disco had the lowest recall for all three models. The matched model predicted hiphop more often than disco for true disco recordings (20.0% versus 17.3%). Country and rock were confused in both directions across all three architectures.

## Interpretation

**Equal parameter count (deep-matched − shallow).** Same-seed differences averaged −2.93 ± 4.13 pp on validation and −4.80 ± 7.95 pp on test. The matched network had slightly higher mean training accuracy, but lower mean validation and test accuracy and higher held-out loss. Its test accuracy exceeded shallow in two of five seeds. At this parameter budget and with these width choices, additional depth did not improve average held-out performance.

**Equal depth (deep − deep-matched).** The wider deep model averaged +4.40 ± 1.01 pp on validation and +2.67 ± 4.14 pp on test. It was ahead in all five validation comparisons and four of five test comparisons. It also had higher mean training accuracy and lower validation and test losses. Reducing the parameter count at this depth did not yield better generalisation in this experiment.

**Overfitting and variability.** All three architectures had substantial positive training–validation gaps (24.64–28.20 pp). The two deep models had nearly the same mean gap despite different training and validation accuracy levels. The curves for the deep models show several runs with rising validation loss while training loss keeps falling. For example, deep-matched seed 577 reached 99.43% training accuracy at its selected epoch but 67.33% accuracy on both validation and test, with test loss 2.0804. Selecting on validation accuracy does not ensure low cross-entropy. The wider deep network had the smallest test accuracy SD (2.33 pp versus 4.04 matched and 4.28 shallow), but the matched network had the largest test loss SD (0.3869). Paired differences and the ranges of selected epochs show why a single run would not reflect the full comparison.

**Limitations.** Equal parameter count controls model size by one measure, but changes layer widths, bottlenecks, and how weights are distributed. Fixed training settings make the comparison consistent but need not be optimal for each architecture. There is one fixed GTZAN split with 150 test recordings and one handcrafted feature representation. Seed SD measures run-to-run variability on that split, not confidence about other splits or datasets. Baseline results on this holdout were already known; no test scores were used to adjust the new model. No statistical significance or causal effect of depth is claimed.

## Figures and data

| Artifact | Path |
|---|---|
| Validation vs. test accuracy with sample SD | [validation-vs-test.png](runs/deep-matched-study/evaluation/validation-vs-test.png) |
| Training and validation accuracy/loss curves | [learning-curves.png](runs/deep-matched-study/evaluation/learning-curves.png) |
| Frozen training–validation accuracy gaps | [generalization-gaps.png](runs/deep-matched-study/evaluation/generalization-gaps.png) |
| Held-out confusion matrices (row percentages) | [test-confusion-matrices.png](runs/deep-matched-study/evaluation/test-confusion-matrices.png) |
| Combined overall mean/SD and individual seed metrics | [combined-comparison.csv](runs/deep-matched-study/evaluation/combined-comparison.csv), [combined-per-run.csv](runs/deep-matched-study/evaluation/combined-per-run.csv) |
| Held-out per-genre means/SDs and seed metrics | [test-per-genre.csv](runs/deep-matched-study/evaluation/test-per-genre.csv), [test-per-genre-per-run.csv](runs/deep-matched-study/evaluation/test-per-genre-per-run.csv) |
| Held-out confusion counts | [shallow](runs/deep-matched-study/evaluation/test-confusion-matrix-shallow.csv), [deep](runs/deep-matched-study/evaluation/test-confusion-matrix-deep.csv), [deep-matched](runs/deep-matched-study/evaluation/test-confusion-matrix-deep-matched.csv) |
| Pre-test train/validation checkpoint metrics | [audited-train-validation.csv](runs/deep-matched-study/evaluation/audited-train-validation.csv), [audit.json](runs/deep-matched-study/evaluation/audit.json) |
| Matched-only training grid outputs | [plan.json](runs/deep-matched-study/training/plan.json), [per-run.csv](runs/deep-matched-study/training/per-run.csv), [comparison.csv](runs/deep-matched-study/training/comparison.csv), [learning curves](runs/deep-matched-study/training/learning-curves.png), [validation accuracy](runs/deep-matched-study/training/validation-accuracy.png) |
| Per-seed checkpoints, history CSVs and curve PNGs | [577](runs/deep-matched-study/training/deep-matched/seed-577/), [578](runs/deep-matched-study/training/deep-matched/seed-578/), [579](runs/deep-matched-study/training/deep-matched/seed-579/), [580](runs/deep-matched-study/training/deep-matched/seed-580/), [581](runs/deep-matched-study/training/deep-matched/seed-581/) |

## Reproduction and checks

From the repository root, install `requirements.txt`. The published run used these commands on macOS arm64 with Python 3.9.6 and CPU PyTorch 2.8.0. To evaluate again, pass the same fresh `--output` path to both evaluator stages. To retrain the matched model, give the grid a fresh `--output` and pass that training directory as `--matched-source` to both evaluator stages.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
python -m unittest discover -s tests -v
python -m genre.experiments --configs deep-matched --seeds 577 578 579 580 581 \
  --output runs/deep-matched-study/training
python -m genre.matched_study audit
python -m genre.matched_study test
```

All 17 automated tests passed. Re-scoring the ten archived baseline checkpoints exactly reproduced their original test metrics and confusion counts. Each of the three matrices contains 750 predictions (150 recordings × 5 seeds). No baseline was retrained, and the original training, evaluation, learning-rate, and dropout artifacts were preserved. Matplotlib emitted non-blocking pyparsing deprecation warnings during unit testing.
