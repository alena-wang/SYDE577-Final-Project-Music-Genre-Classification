"""Audit and evaluate the three architectures in the parameter-matched study."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .dataset import GENRES, digest
from .evaluate import (BASELINE_CONFIGS, FIXED_DATASET_SHA256, audit_records,
                       baseline_settings, read_csv, require, score_test)
from .experiments import CONFIGURATIONS, SEEDS, write_csv
from .scaling import standardization

MATCHED = next(config for config in CONFIGURATIONS if config.name == "deep-matched")
PARAMETERS = {"shallow": 5258, "deep": 19882, "deep-matched": 5258}
SPLITS_SHA256 = "93769b8915e1f768707b96752a037420adb53a0e483d65d7221043510fbb8ceb"
PROTOCOL = Path("parameter-matched-evaluation-plan.md")
METRICS = ("train_accuracy", "train_loss", "validation_accuracy", "validation_loss",
           "test_accuracy", "test_loss", "accuracy_gap_pp", "macro_precision", "macro_recall",
           "macro_f1", "best_epoch", "parameter_count")
GENRE_METRICS = ("precision", "recall", "f1")


def summarize(rows, keys):
    require(sorted(int(row["seed"]) for row in rows) == list(SEEDS),
            "Expected exactly one result for each of the five seeds")
    summary = {"runs": len(rows)}
    for key in keys:
        values = [float(row[key]) for row in rows]
        summary[f"mean_{key}"] = mean(values)
        summary[f"sd_{key}"] = stdev(values)
    return summary


def verify_inputs(dataset_path, cohort):
    dataset_hash = digest(dataset_path)
    splits_hash = digest(dataset_path.with_name("splits.csv"))
    require(dataset_hash == FIXED_DATASET_SHA256 and splits_hash == SPLITS_SHA256,
            "The feature archive or split manifest differs from the archived baseline input")
    fingerprint = dict(dataset=dataset_hash, splits=splits_hash, protocol=digest(PROTOCOL),
                       training_plans={}, runs={})
    for config, source in cohort:
        plan_path = source / "plan.json"
        plan = json.loads(plan_path.read_text())
        settings = baseline_settings(plan, (config,))
        require(plan["dataset_sha256"] == dataset_hash, f"{source}: dataset mismatch")
        require(plan["torch_version"] == str(torch.__version__) == "2.8.0"
                and plan["torch_threads"] == torch.get_num_threads() == 4,
                "Expected PyTorch 2.8.0 and four intra-op threads for both training and evaluation")
        fingerprint["training_plans"][config.name] = digest(plan_path)
        for seed in SEEDS:
            run = source / config.name / f"seed-{seed}"
            fingerprint["runs"][f"{config.name}/seed-{seed}"] = {
                name: digest(run / name) for name in ("best.pt", "history.csv", "run.json")
            }
    return settings, fingerprint


def write_results(dataset, cohort, audited, output):
    from .matched_plots import write_figures

    by_run = {(row["configuration"], int(row["seed"])): row for row in audited}
    records, genre_records = [], []
    matrices = {config.name: np.zeros((len(GENRES), len(GENRES)), dtype=int)
                for config, _ in cohort}
    for test, scores, matrix in score_test(dataset, cohort):
        name, seed = test["configuration"], test["seed"]
        train_val = by_run[name, seed]
        test_metrics = dict(test, test_accuracy=test["accuracy"])
        records.append(dict(configuration=name, seed=seed, **{
            key: test_metrics[key] if key in test_metrics else float(train_val[key])
            for key in METRICS
        }))
        matrices[name] += matrix
        for index, genre in enumerate(GENRES):
            genre_records.append(dict(configuration=name, seed=seed, genre=genre,
                                      support_recordings=int(matrix[index].sum()), **{
                key: float(values[index]) for key, values in zip(GENRE_METRICS, scores)
            }))

    summaries, genre_summaries = [], []
    for name, matrix in matrices.items():
        summaries.append(dict(configuration=name, **summarize(
            [row for row in records if row["configuration"] == name], METRICS)))
        for index, genre in enumerate(GENRES):
            group = [row for row in genre_records
                     if row["configuration"] == name and row["genre"] == genre]
            genre_summaries.append(dict(configuration=name, genre=genre,
                                        support_recordings=int(matrix[index].sum()) // len(SEEDS),
                                        **summarize(group, GENRE_METRICS)))
        with (output / f"test-confusion-matrix-{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual / predicted (five-seed count sum)", *GENRES])
            writer.writerows(zip(GENRES, *matrix.T))

    write_csv(output / "combined-per-run.csv", records)
    write_csv(output / "combined-comparison.csv", summaries)
    write_csv(output / "test-per-genre-per-run.csv", genre_records)
    write_csv(output / "test-per-genre.csv", genre_summaries)
    write_figures(output, cohort, records, summaries, matrices)


def run_study(stage, dataset_path, baseline_source, matched_source, output):
    for source in (baseline_source, matched_source, Path("runs/evaluation")):
        source_path, output_path = source.resolve(), output.resolve()
        require(not (source_path.is_relative_to(output_path)
                     or output_path.is_relative_to(source_path)),
                "Use an output directory separate from training and baseline evaluation artifacts")
    cohort = [(config, baseline_source) for config in BASELINE_CONFIGS] + [(MATCHED, matched_source)]
    settings, fingerprint = verify_inputs(dataset_path, cohort)
    marker, audited_csv = output / "audit.json", output / "audited-train-validation.csv"
    with np.load(dataset_path, allow_pickle=False) as dataset:
        if stage == "audit":
            train_features = dataset["features"][dataset["split"] == "train"]
            for key, values in zip(("mean", "scale"), standardization(train_features)):
                require(np.allclose(dataset[key], values, rtol=1e-12, atol=1e-12),
                        f"Saved {key} does not match training-only standardisation")
            records = audit_records(dataset, cohort, settings)
            require(all(row["parameter_count"] == PARAMETERS[row["configuration"]] for row in records),
                    "Unexpected trainable parameter count")
            output.mkdir(parents=True, exist_ok=False)
            write_csv(audited_csv, records)
            fingerprint["audited_metrics"] = digest(audited_csv)
            marker.write_text(json.dumps(fingerprint, indent=2) + "\n")
            print(f"Audited {len(records)} checkpoints on training and validation only.")
        else:
            fingerprint["audited_metrics"] = digest(audited_csv)
            require(json.loads(marker.read_text()) == fingerprint, "Inputs changed after audit")
            attempt = output / "test-attempt.json"
            with attempt.open("x") as stream:
                json.dump({"status": "started"}, stream)
            try:
                with TemporaryDirectory(dir=output) as folder:
                    staged = Path(folder)
                    write_results(dataset, cohort, read_csv(audited_csv), staged)
                    for artifact in staged.iterdir():
                        artifact.rename(output / artifact.name)
            except Exception:
                attempt.write_text('{"status": "failed"}\n')
                raise
            attempt.write_text('{"status": "complete"}\n')
            print(f"Scored all 15 frozen checkpoints; results in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "test"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/dataset.npz"))
    parser.add_argument("--baseline-source", type=Path, default=Path("runs/training"))
    parser.add_argument("--matched-source", type=Path, default=Path("runs/deep-matched-study/training"))
    parser.add_argument("--output", type=Path, default=Path("runs/deep-matched-study/evaluation"))
    args = parser.parse_args()
    run_study(args.stage, args.dataset, args.baseline_source, args.matched_source, args.output)


if __name__ == "__main__":
    main()
