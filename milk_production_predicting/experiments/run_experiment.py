"""Run baselines, the LightGBM benchmark or a network configuration on both validation folds
(2021-2022 -> 2023 and 2021-2023 -> 2024) and append one row per fold to experiments/results.csv.

Examples (from the project folder):
    python experiments/run_experiment.py benchmarks
    python experiments/run_experiment.py nn --name base --config '{"hidden": [256, 256, 128]}'
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import milk_nn_lib as lib  # noqa: E402

PROJECT = HERE.parent
RESULTS = HERE / "results.csv"
FOLDS = ["val2023", "val2024"]


def load_fold(fold):
    read = lambda part: pd.read_csv(PROJECT / "processed_v2" / f"{fold}_{part}.csv", dtype={"breed": str})
    return read("train"), read("valid")


FEATURES_VERSION = "history_v2"  # history from earlier calendar years only, lactation count capped at 2
COLUMNS = ["time", "name", "kind", "fold", "features", "score", "MAE milk kg", "bias milk kg", "MAE fat %", "bias fat %",
           "MAE protein %", "bias protein %", "trees", "seeds", "mean_single_score", "seconds", "config"]


def log_result(name, kind, fold, config, metrics, score, extra):
    row = {"time": time.strftime("%Y-%m-%d %H:%M"), "name": name, "kind": kind, "fold": fold,
           "features": FEATURES_VERSION, "score": round(score, 5)}
    for label in ["milk kg", "fat %", "protein %"]:
        row[f"MAE {label}"] = round(metrics.loc[label, "MAE"], 4)
        row[f"bias {label}"] = round(metrics.loc[label, "bias"], 4)
    row.update(extra)
    row["config"] = json.dumps(config, sort_keys=True)
    pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)
    return row


def run_benchmarks():
    for fold in FOLDS:
        train, valid = load_fold(fold)
        ref_std = train[lib.MODEL_TARGETS].std()
        metrics, score = lib.evaluate(valid, lib.baseline_predictions(valid), ref_std)
        print(fold, "baseline", round(score, 5))
        log_result("baseline", "baseline", fold, {}, metrics, score, {})
        start = time.time()
        models, best_iterations, categories = lib.fit_lgbm(train, valid)
        preds = lib.predict_lgbm(models, categories, valid)
        metrics, score = lib.evaluate(valid, preds, ref_std)
        print(fold, "lightgbm", round(score, 5), best_iterations)
        print(metrics.round(4))
        log_result("lightgbm", "lightgbm", fold, lib.LGBM_PARAMS, metrics, score,
                   {"trees": json.dumps(best_iterations), "seconds": round(time.time() - start)})
        np.save(HERE / "histories" / f"lightgbm_{fold}_preds.npy", preds)


def run_nn(name, config, seeds):
    summary = []
    for fold in FOLDS:
        train, valid = load_fold(fold)
        ref_std = train[lib.MODEL_TARGETS].std()
        start = time.time()
        prep, models, histories = lib.train_ensemble(config, train, seeds, watch_frame=valid)
        single = [lib.evaluate(valid, lib.predict_network(m, prep, valid), ref_std)[1] for m in models]
        preds = lib.predict_ensemble(prep, models, valid)
        metrics, score = lib.evaluate(valid, preds, ref_std)
        histories.to_csv(HERE / "histories" / f"{name}_{fold}.csv", index=False)
        np.save(HERE / "histories" / f"{name}_{fold}_preds.npy", preds)
        log_result(name, "nn", fold, {**lib.DEFAULT_CONFIG, **config}, metrics, score, {
            "seeds": len(seeds), "mean_single_score": round(float(np.mean(single)), 5),
            "seconds": round(time.time() - start)})
        summary.append((fold, score, np.mean(single), metrics))
    line = " | ".join(f"{f}: {s:.5f} (single {ss:.5f}, milk {m.loc['milk kg', 'MAE']:.0f} bias {m.loc['milk kg', 'bias']:+.0f}, "
                      f"fat {m.loc['fat %', 'MAE']:.4f}, prot {m.loc['protein %', 'MAE']:.4f})" for f, s, ss, m in summary)
    print(f"{name:28s} mean {np.mean([s for _, s, _, _ in summary]):.5f} || {line}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["benchmarks", "nn"])
    parser.add_argument("--name", default="nn")
    parser.add_argument("--config", default="{}")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    (HERE / "histories").mkdir(exist_ok=True)
    if args.what == "benchmarks":
        run_benchmarks()
    else:
        run_nn(args.name, json.loads(args.config), args.seeds)
