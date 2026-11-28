"""Tree-model comparison on the two validation folds (2023, 2024): tuned LightGBM, CatBoost, XGBoost, and
simple averages with the saved network predictions. Uses validation folds only; the 2025 test is not touched.

Usage: python experiments/tree_bakeoff.py [lightgbm|catboost|xgboost|ensembles]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import milk_nn_lib as lib  # noqa: E402
import run_experiment as runner  # noqa: E402

FEATURES = lib.CONTINUOUS_FEATURES + lib.BINARY_FEATURES + lib.CATEGORICAL_FEATURES
HIST = HERE / "histories"


def save_and_log(name, kind, fold, config, train, valid, preds, extra):
    metrics, score = lib.evaluate(valid, preds, train[lib.MODEL_TARGETS].std())
    np.save(HIST / f"{name}_{fold}_preds.npy", preds)
    runner.log_result(name, kind, fold, config, metrics, score, extra)
    return score, metrics


def run_lightgbm():
    variants = {
        "lgbm_slow": dict(learning_rate=0.02, num_leaves=127, min_child_samples=100, colsample_bytree=0.6, reg_lambda=5.0),
        "lgbm_big": dict(learning_rate=0.02, num_leaves=255, min_child_samples=200, colsample_bytree=0.6, reg_lambda=10.0),
        "lgbm_small": dict(learning_rate=0.03, num_leaves=31, min_child_samples=100, colsample_bytree=0.7, reg_lambda=1.0),
    }
    base = dict(lib.LGBM_PARAMS)
    for name, change in variants.items():
        lib.LGBM_PARAMS = {**base, **change}
        scores = []
        for fold in runner.FOLDS:
            train, valid = runner.load_fold(fold)
            start = time.time()
            models, trees, categories = lib.fit_lgbm(train, valid)
            preds = lib.predict_lgbm(models, categories, valid)
            score, _ = save_and_log(name, "lightgbm", fold, lib.LGBM_PARAMS, train, valid, preds,
                                    {"trees": json.dumps(trees), "seconds": round(time.time() - start)})
            scores.append(score)
        print(f"{name:14s} {scores[0]:.5f} / {scores[1]:.5f}  mean {np.mean(scores):.5f}", flush=True)
    lib.LGBM_PARAMS = base


def run_catboost():
    from catboost import CatBoostRegressor, Pool

    for loss in ["MAE", "RMSE"]:
        name = f"catboost_{loss.lower()}"
        scores = []
        for fold in runner.FOLDS:
            train, valid = runner.load_fold(fold)
            X_train, X_valid = train[FEATURES].copy(), valid[FEATURES].copy()
            for X in (X_train, X_valid):
                X["herd_id"] = X["herd_id"].astype(str)
            start = time.time()
            preds, iters = [], {}
            for target in lib.MODEL_TARGETS:
                params = dict(loss_function=loss, eval_metric="MAE", iterations=6000, learning_rate=0.06, depth=8,
                              l2_leaf_reg=3, od_type="Iter", od_wait=300, random_seed=0, verbose=False,
                              task_type="GPU" if loss == "RMSE" else "CPU", thread_count=-1)
                model = CatBoostRegressor(**params)
                model.fit(Pool(X_train, train[target], cat_features=lib.CATEGORICAL_FEATURES),
                          eval_set=Pool(X_valid, valid[target], cat_features=lib.CATEGORICAL_FEATURES),
                          use_best_model=True)
                iters[target] = int(model.get_best_iteration())
                preds.append(model.predict(X_valid))
            score, _ = save_and_log(name, "catboost", fold, params, train, valid, np.column_stack(preds),
                                    {"trees": json.dumps(iters), "seconds": round(time.time() - start)})
            scores.append(score)
        print(f"{name:14s} {scores[0]:.5f} / {scores[1]:.5f}  mean {np.mean(scores):.5f}", flush=True)


def run_xgboost():
    import xgboost as xgb

    name, scores = "xgboost_l1", []
    for fold in runner.FOLDS:
        train, valid = runner.load_fold(fold)
        X_train = lib.lgbm_frame(train)
        categories = {c: X_train[c].cat.categories for c in lib.CATEGORICAL_FEATURES}
        X_valid = lib.lgbm_frame(valid, categories)
        start = time.time()
        preds, iters = [], {}
        for target in lib.MODEL_TARGETS:
            params = dict(objective="reg:absoluteerror", n_estimators=6000, learning_rate=0.03, max_depth=8,
                          min_child_weight=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                          tree_method="hist", device="cuda", enable_categorical=True, max_cat_to_onehot=1,
                          early_stopping_rounds=200, eval_metric="mae", random_state=0)
            model = xgb.XGBRegressor(**params)
            model.fit(X_train, train[target], eval_set=[(X_valid, valid[target])], verbose=False)
            iters[target] = int(model.best_iteration)
            preds.append(model.predict(X_valid, iteration_range=(0, model.best_iteration + 1)))
        score, _ = save_and_log(name, "xgboost", fold, params, train, valid, np.column_stack(preds),
                                {"trees": json.dumps(iters), "seconds": round(time.time() - start)})
        scores.append(score)
    print(f"{name:14s} {scores[0]:.5f} / {scores[1]:.5f}  mean {np.mean(scores):.5f}", flush=True)


def run_ensembles():
    members = ["r3_distill0.5", "r3_best_r2", "lightgbm", "lgbm_slow", "lgbm_big", "lgbm_small",
               "catboost_mae", "catboost_rmse", "xgboost_l1"]
    data = {}
    for fold in runner.FOLDS:
        train, valid = runner.load_fold(fold)
        preds = {m: np.load(HIST / f"{m}_{fold}_preds.npy") for m in members if (HIST / f"{m}_{fold}_preds.npy").exists()}
        data[fold] = (train[lib.MODEL_TARGETS].std(), valid, preds)
    available = [m for m in members if all(m in data[f][2] for f in runner.FOLDS)]

    def score(combo):
        return [lib.evaluate(v, np.mean([p[m] for m in combo], 0), s)[1] for s, v, p in data.values()]

    rows = [(m,) for m in available]
    trees = [m for m in available if not m.startswith("r3_")]
    best_tree = min(trees, key=lambda m: np.mean(score((m,))))
    other_trees = [m for m in trees if m != best_tree and m != "lightgbm"]
    rows += [("r3_best_r2", "lightgbm"), ("r3_best_r2", best_tree), ("r3_distill0.5", best_tree)]
    rows += [("r3_best_r2", best_tree, t) for t in other_trees]
    rows += [tuple(["r3_best_r2"] + trees)]
    print(f"\n{'combination (equal-weight average)':80s} 2023     2024     mean")
    for combo in rows:
        s = score(combo)
        print(f"{' + '.join(combo):80s} {s[0]:.5f}  {s[1]:.5f}  {np.mean(s):.5f}")


if __name__ == "__main__":
    {"lightgbm": run_lightgbm, "catboost": run_catboost, "xgboost": run_xgboost, "ensembles": run_ensembles}[sys.argv[1]]()
