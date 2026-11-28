"""Distillation test: train the network on a mix of the real targets and LightGBM out-of-fold predictions.

LightGBM out-of-fold predictions for the training rows come from 5 cow-grouped folds, so no training row
is predicted by a model that saw that cow. Tree counts are those found by early stopping on each fold
(read from results.csv). Usage: python experiments/distill_experiment.py <name> '<config json>'
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import milk_nn_lib as lib  # noqa: E402
import run_experiment as runner  # noqa: E402


if __name__ == "__main__":
    name, config = sys.argv[1], json.loads(sys.argv[2])
    results = pd.read_csv(HERE / "results.csv")
    summary = []
    for fold in runner.FOLDS:
        train, valid = runner.load_fold(fold)
        lgbm_row = results[(results["kind"] == "lightgbm") & (results["fold"] == fold) & (results["features"] == runner.FEATURES_VERSION)].iloc[-1]
        trees = json.loads(lgbm_row["trees"])
        cache = HERE / "histories" / f"lightgbm_oof_{fold}_{runner.FEATURES_VERSION}.npy"
        if cache.exists():
            oof = np.load(cache)
        else:
            oof = lib.lightgbm_oof(train, trees)
            np.save(cache, oof)
        ref_std = train[lib.MODEL_TARGETS].std()
        print(fold, "LightGBM out-of-fold score on training rows:", round(lib.evaluate(train, oof, ref_std)[1], 5))
        prep, models, _ = lib.train_ensemble(config, train, [0, 1, 2, 3, 4], teacher=oof)
        preds = lib.predict_ensemble(prep, models, valid)
        metrics, score = lib.evaluate(valid, preds, ref_std)
        np.save(HERE / "histories" / f"{name}_{fold}_preds.npy", preds)
        runner.log_result(name, "nn", fold, {**lib.DEFAULT_CONFIG, **config}, metrics, score, {"seeds": 5})
        summary.append((fold, score, metrics))
    print(f"{name:28s} mean {np.mean([s for _, s, _ in summary]):.5f} || " + " | ".join(
        f"{f}: {s:.5f} milk {m.loc['milk kg', 'MAE']:.0f} bias {m.loc['milk kg', 'bias']:+.0f}, fat {m.loc['fat %', 'MAE']:.4f}, prot {m.loc['protein %', 'MAE']:.4f}"
        for f, s, m in summary))
