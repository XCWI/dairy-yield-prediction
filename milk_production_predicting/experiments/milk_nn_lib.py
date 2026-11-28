# %% [markdown]
# ## Modeling setup
#
# Shared by the benchmarks and the neural network:
#
# - **Inputs.** The numeric features from part 1, plus `herd_id` and `breed` as categories.
# - **Preprocessing,** fit on training rows only:
#   - Herd counts are log-transformed.
#   - Continuous inputs are standardized, and remaining gaps become 0, which is the training mean.
#     The `has_prev_lact`, `has_ebv` and `hist_*_available` flags tell the network which values are
#     structural gaps.
#   - Herds and breeds become indices for embeddings. Index 0 means "unseen".
# - **Targets.** Milk kg, fat % and protein %, each standardized with training mean and standard deviation.
#   Optionally they are predicted relative to the herd's average milk, fat % and protein %.
# - **Metrics.** MAE, RMSE, R² and bias (mean of predicted minus actual) per target in original units.
#   The selection `score` is the mean of MAE ÷ training standard deviation over the three targets; lower
#   is better.

# %%
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

CATEGORICAL_FEATURES = ["herd_id", "breed"]
BINARY_FEATURES = [
    "has_prev_lact", "prev_milk_305_missing", "has_ebv",
    "flag_prev_milk_zero", "flag_herd_no_milking_cows", "flag_age_over_180mo",
    "hist_prev_available", "hist_prev2_available",
]
CONTINUOUS_FEATURES = [
    "parity", "age_at_calving_mo", "month_sin", "month_cos",
    "prev_milk_305", "prev_fat_pct", "prev_protein_pct",
    "prev_calving_interval", "prev_dry_days", "prev_peak_milk",
    "herd_avg_milk_305", "herd_avg_fat_pct", "herd_avg_protein_pct",
    "herd_n_milking_cows", "herd_avg_parity", "herd_n_cows_total",
    "spav", "spav_reliability", "reliability_with_spav",
    "hist_n_lactations", "hist_mean_milk", "hist_mean_fat_pct", "hist_mean_protein_pct",
    "hist_prev_milk", "hist_prev_fat_pct", "hist_prev_protein_pct",
    "hist_prev2_milk", "hist_prev2_fat_pct", "hist_prev2_protein_pct",
]
LOG_FEATURES = ["herd_n_milking_cows", "herd_n_cows_total"]
MODEL_TARGETS = ["target_milk_305_kg", "target_fat_pct", "target_protein_pct"]
HERD_BASELINES = ["herd_avg_milk_305", "herd_avg_fat_pct", "herd_avg_protein_pct"]
TARGET_LABELS = {"target_milk_305_kg": "milk kg", "target_fat_pct": "fat %", "target_protein_pct": "protein %"}


class Preprocessor:
    """Scaling, gap filling and category indices learned from the training rows only."""

    def __init__(self, relative_targets=False):
        self.relative_targets = relative_targets

    def fit(self, frame):
        cont = self._continuous(frame)
        self.mean, self.std = cont.mean(), cont.std().replace(0, 1)
        self.herd_index = {h: i + 1 for i, h in enumerate(sorted(frame["herd_id"].unique()))}
        self.breed_index = {b: i + 1 for i, b in enumerate(sorted(frame["breed"].unique()))}
        raw = self._raw_targets(frame)
        self.target_mean, self.target_std = raw.mean(0), raw.std(0)
        return self

    @staticmethod
    def _continuous(frame):
        cont = frame[CONTINUOUS_FEATURES].astype(float).copy()
        for col in LOG_FEATURES:
            cont[col] = np.log1p(cont[col].clip(lower=0))
        return cont

    def _offsets(self, frame):
        if not self.relative_targets:
            return np.zeros((len(frame), len(MODEL_TARGETS)))
        return frame[HERD_BASELINES].to_numpy(float)

    def _raw_targets(self, frame):
        return frame[MODEL_TARGETS].to_numpy(float) - self._offsets(frame)

    def transform(self, frame):
        cont = ((self._continuous(frame) - self.mean) / self.std).fillna(0.0)
        binary = frame[BINARY_FEATURES].astype(float).fillna(0.0)
        return {
            "num": np.hstack([cont.to_numpy(), binary.to_numpy()]).astype(np.float32),
            "herd": frame["herd_id"].map(self.herd_index).fillna(0).to_numpy(np.int64),
            "breed": frame["breed"].map(self.breed_index).fillna(0).to_numpy(np.int64),
        }

    def scale_targets(self, frame):
        return ((self._raw_targets(frame) - self.target_mean) / self.target_std).astype(np.float32)

    def unscale_targets(self, scaled, frame):
        return scaled * self.target_std + self.target_mean + self._offsets(frame)


def evaluate(frame, predictions, reference_std):
    """Metrics per target in original units plus the selection score. predictions: (n, 3) array."""
    rows, normalized = {}, []

    def row(p, y):
        err = p - y
        return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
                "R2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum(), "bias": err.mean()}

    for j, target in enumerate(MODEL_TARGETS):
        rows[TARGET_LABELS[target]] = row(predictions[:, j], frame[target].to_numpy())
        normalized.append(rows[TARGET_LABELS[target]]["MAE"] / reference_std[target])
    # kg values implied by the predicted milk and percentages, for reference
    for label, j, kg_col in [("fat kg (derived)", 1, "target_fat_305_kg"), ("protein kg (derived)", 2, "target_protein_305_kg")]:
        rows[label] = row(predictions[:, 0] * predictions[:, j] / 100, frame[kg_col].to_numpy())
    return pd.DataFrame(rows).T, float(np.mean(normalized))

# %% [markdown]
# ### Simple baselines and gradient-boosted trees benchmark
#
# - **Baseline:** predict milk with the herd's average milk. Predict fat % and protein % with the cow's
#   previous lactation where she has one, otherwise the herd's average.
# - **LightGBM:** one gradient-boosted trees model per target on the same inputs, with gaps left as they
#   are and herd and breed as categorical features. It uses an absolute-error objective, to match the
#   MAE-based score, and stops early on the validation year. A reviewer checked that stopping early
#   there does not flatter it: tree counts chosen on an inner fold score the same. It sets the bar the
#   network has to clear.

# %%
def baseline_predictions(frame):
    has_prev = frame["prev_milk_305_missing"].eq(0)
    return np.column_stack([
        frame["herd_avg_milk_305"].to_numpy(),
        np.where(has_prev, frame["prev_fat_pct"], frame["herd_avg_fat_pct"]),
        np.where(has_prev, frame["prev_protein_pct"], frame["herd_avg_protein_pct"]),
    ])


LGBM_PARAMS = dict(
    objective="l1", n_estimators=5000, learning_rate=0.03, num_leaves=63, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    cat_smooth=20, verbose=-1, random_state=0,
)


def lgbm_frame(frame, categories=None):
    """Feature frame for LightGBM. With `categories`, herds or breeds not seen in training become missing."""
    X = frame[CONTINUOUS_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        if categories is None:
            X[col] = pd.Categorical(X[col])
        else:
            X[col] = pd.Categorical(X[col].where(X[col].isin(categories[col])), categories=categories[col])
    return X


def fit_lgbm(train, valid=None, n_estimators=None):
    """One LightGBM per target. With `valid`, stop early on it; with `n_estimators`, train that many trees."""
    import lightgbm as lgb

    X_train = lgbm_frame(train)
    categories = {col: X_train[col].cat.categories for col in CATEGORICAL_FEATURES}
    models, best_iterations = {}, {}
    for target in MODEL_TARGETS:
        params = dict(LGBM_PARAMS)
        if n_estimators is not None:
            params["n_estimators"] = n_estimators[target]
        model = lgb.LGBMRegressor(**params)
        if valid is not None:
            model.fit(X_train, train[target], eval_set=[(lgbm_frame(valid, categories), valid[target])],
                      eval_metric="l1", callbacks=[lgb.early_stopping(200, verbose=False)])
            best_iterations[target] = int(model.best_iteration_)
        else:
            model.fit(X_train, train[target])
        models[target] = model
    return models, best_iterations, categories


def predict_lgbm(models, categories, frame):
    X = lgbm_frame(frame, categories)
    return np.column_stack([models[t].predict(X) for t in MODEL_TARGETS])


def lightgbm_oof(train, n_estimators, n_splits=5, seed=0):
    """Out-of-fold LightGBM predictions for the training rows, used as the network's distillation teacher.

    Cows are split into `n_splits` groups; each group is predicted by a model trained on the other groups,
    so no row is predicted by a model that saw that cow. Validation and test rows are never used.
    """
    cows = train["id"].unique()
    group_of_cow = dict(zip(cows, np.random.default_rng(seed).integers(0, n_splits, len(cows))))
    group = train["id"].map(group_of_cow).to_numpy()
    oof = np.zeros((len(train), len(MODEL_TARGETS)))
    for k in range(n_splits):
        models, _, categories = fit_lgbm(train[group != k], n_estimators=n_estimators)
        oof[group == k] = predict_lgbm(models, categories, train[group == k])
    return oof

# %% [markdown]
# ### Neural network
#
# A multi-output network (`MilkNet`):
#
# - **Inputs:** herd and breed embeddings joined to the numeric inputs. Continuous inputs can optionally
#   go through periodic embeddings, which learn a small sine/cosine encoding per feature.
# - **Body:** a stack of fully connected blocks (Linear → LayerNorm → SiLU → Dropout), with optional
#   residual connections.
# - **Outputs:** milk, fat % and protein %, from one shared output layer or a small head per target.
#
# Training details:
#
# - **Loss:** Huber on the standardized targets, with optional weights per target and per calving year.
# - **Optimizer:** AdamW with a one-cycle learning-rate schedule. The schedule always runs to the end,
#   and the last state is kept. Validation is only watched, never used to pick an epoch, so validation
#   scores stay unbiased and the final refit uses exactly the same schedule.
# - **Category dropout:** during training a small share of herd and breed indices is replaced by
#   "unseen", so the unseen vector learns an average herd and breed.
# - **Distillation (optional):** the loss mixes the real targets with LightGBM's out-of-fold predictions
#   for the training rows, weighted by `distill_weight`. Those predictions come from models that never saw
#   the cow in question. The network learns some of the trees' structure this way, but at prediction time
#   it runs on its own.
# - **Seeds:** several networks with different seeds are averaged.

# %%
DEFAULT_CONFIG = dict(
    hidden=[256, 256, 128], dropout=0.1, residual=False, herd_dim=8, breed_dim=4,
    heads="shared", num_embedding="none", n_frequencies=16, embedding_dim=16, frequency_sigma=0.1,
    relative_targets=False, recency_decay=1.0,
    lr=2e-3, weight_decay=1e-4, batch_size=1024, epochs=12,
    huber_delta=1.0, target_weights=[1.0, 1.0, 1.0], cat_dropout=0.02, distill_weight=0.0,
)


class Block(nn.Module):
    def __init__(self, d_in, d_out, dropout, residual):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.SiLU(), nn.Dropout(dropout))
        self.residual = residual and d_in == d_out

    def forward(self, x):
        return x + self.net(x) if self.residual else self.net(x)


class PeriodicEmbedding(nn.Module):
    """Per-feature encoding x -> ReLU(W [cos(2πcx), sin(2πcx)] + b) with learned frequencies c."""

    def __init__(self, n_features, n_frequencies, d_out, sigma):
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.weight = nn.Parameter(torch.randn(n_features, 2 * n_frequencies, d_out) / math.sqrt(2 * n_frequencies))
        self.bias = nn.Parameter(torch.zeros(n_features, d_out))

    def forward(self, x):
        angles = 2 * math.pi * self.frequencies[None] * x[..., None]
        encoded = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        return torch.relu(torch.einsum("bfk,fkd->bfd", encoded, self.weight) + self.bias).flatten(1)


class MilkNet(nn.Module):
    def __init__(self, n_continuous, n_binary, n_herds, n_breeds, cfg):
        super().__init__()
        self.n_continuous = n_continuous
        self.herd_emb = nn.Embedding(n_herds + 1, cfg["herd_dim"])
        self.breed_emb = nn.Embedding(n_breeds + 1, cfg["breed_dim"])
        if cfg["num_embedding"] == "periodic":
            self.num_emb = PeriodicEmbedding(n_continuous, cfg["n_frequencies"], cfg["embedding_dim"], cfg["frequency_sigma"])
            d_cont = n_continuous * cfg["embedding_dim"]
        else:
            self.num_emb, d_cont = None, n_continuous
        dims = [d_cont + n_binary + cfg["herd_dim"] + cfg["breed_dim"]] + list(cfg["hidden"])
        self.body = nn.Sequential(*[Block(a, b, cfg["dropout"], cfg["residual"]) for a, b in zip(dims[:-1], dims[1:])])
        if cfg["heads"] == "separate":
            self.heads = nn.ModuleList([nn.Sequential(nn.Linear(dims[-1], 64), nn.SiLU(), nn.Linear(64, 1))
                                        for _ in MODEL_TARGETS])
        else:
            self.heads = nn.ModuleList([nn.Linear(dims[-1], len(MODEL_TARGETS))])

    def forward(self, num, herd, breed):
        cont, binary = num[:, :self.n_continuous], num[:, self.n_continuous:]
        if self.num_emb is not None:
            cont = self.num_emb(cont)
        x = self.body(torch.cat([cont, binary, self.herd_emb(herd), self.breed_emb(breed)], dim=1))
        return torch.cat([head(x) for head in self.heads], dim=1)


def to_device(arrays, device):
    return {k: torch.tensor(v, device=device) for k, v in arrays.items()}


@torch.no_grad()
def predict_scaled(model, data, batch_size=65536):
    model.eval()
    n = data["num"].shape[0]
    out = [model(data["num"][i:i + batch_size], data["herd"][i:i + batch_size], data["breed"][i:i + batch_size])
           for i in range(0, n, batch_size)]
    return torch.cat(out).float().cpu().numpy()


def train_network(cfg, prep, train_frame, seed=0, watch_frame=None, teacher=None, device="cuda"):
    """Train MilkNet for the full schedule and return the last state.

    `watch_frame` (optional) is scored after every epoch for the learning curve only.
    `teacher` (optional, n x 3 predictions for the training rows) adds a distillation term to the loss,
    weighted by cfg["distill_weight"].
    """
    cfg = {**DEFAULT_CONFIG, **cfg}
    torch.manual_seed(seed)
    np.random.seed(seed)
    reference_std = train_frame[MODEL_TARGETS].std()

    train = to_device(prep.transform(train_frame), device)
    y_train = torch.tensor(prep.scale_targets(train_frame), device=device)
    if teacher is not None:
        teacher_frame = train_frame.copy()
        teacher_frame[MODEL_TARGETS] = teacher
        y_teacher = torch.tensor(prep.scale_targets(teacher_frame), device=device)
    years = train_frame["calving_year"].to_numpy()
    sample_weight = torch.tensor(cfg["recency_decay"] ** (years.max() - years), device=device, dtype=torch.float32)
    sample_weight = sample_weight / sample_weight.mean()
    watch = to_device(prep.transform(watch_frame), device) if watch_frame is not None else None

    n_binary = len(BINARY_FEATURES)
    model = MilkNet(train["num"].shape[1] - n_binary, n_binary, len(prep.herd_index), len(prep.breed_index), cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n = y_train.shape[0]
    steps_per_epoch = math.ceil(n / cfg["batch_size"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["lr"], total_steps=cfg["epochs"] * steps_per_epoch, pct_start=0.15)
    loss_fn = nn.HuberLoss(delta=cfg["huber_delta"], reduction="none")
    target_weight = torch.tensor(cfg["target_weights"], device=device, dtype=torch.float32)

    history = []
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            herd, breed = train["herd"][idx], train["breed"][idx]
            if cfg["cat_dropout"] > 0:
                herd = torch.where(torch.rand(herd.shape, device=device) < cfg["cat_dropout"], 0, herd)
                breed = torch.where(torch.rand(breed.shape, device=device) < cfg["cat_dropout"], 0, breed)
            pred = model(train["num"][idx], herd, breed)
            loss = (loss_fn(pred, y_train[idx]) * target_weight).mean(dim=1)
            if teacher is not None:
                soft = (loss_fn(pred, y_teacher[idx]) * target_weight).mean(dim=1)
                loss = (1 - cfg["distill_weight"]) * loss + cfg["distill_weight"] * soft
            loss = (loss * sample_weight[idx]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        record = {"epoch": epoch, "train_loss": total / n}
        if watch is not None:
            preds = prep.unscale_targets(predict_scaled(model, watch), watch_frame)
            metrics, score = evaluate(watch_frame, preds, reference_std)
            record.update(score=score, **{f"MAE {k}": metrics.loc[k, "MAE"] for k in ["milk kg", "fat %", "protein %"]})
        history.append(record)
    return model, pd.DataFrame(history), time.time() - start


def predict_network(model, prep, frame, device="cuda"):
    return prep.unscale_targets(predict_scaled(model, to_device(prep.transform(frame), device)), frame)


def train_ensemble(cfg, train_frame, seeds, watch_frame=None, teacher=None, device="cuda"):
    """Fit the preprocessor and one network per seed. Returns (prep, models, histories)."""
    cfg = {**DEFAULT_CONFIG, **cfg}
    prep = Preprocessor(relative_targets=cfg["relative_targets"]).fit(train_frame)
    models, histories = [], []
    for seed in seeds:
        model, history, _ = train_network(cfg, prep, train_frame, seed=seed, watch_frame=watch_frame,
                                          teacher=teacher, device=device)
        models.append(model)
        histories.append(history.assign(seed=seed))
    return prep, models, pd.concat(histories, ignore_index=True)


def predict_ensemble(prep, models, frame, device="cuda"):
    return np.mean([predict_network(m, prep, frame, device) for m in models], axis=0)
