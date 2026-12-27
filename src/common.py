"""Shared data foundation and evaluation protocol of team Vehicles (FEE308).

Both members import this module, so cleaning, split, folds, encoding and metrics
are identical for every model that is compared.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.20
N_JOBS = int(os.environ.get("FEE308_N_JOBS", "4"))

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "vehicles.csv"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(exist_ok=True)

PRICE_MIN, PRICE_MAX = 500, 150_000
YEAR_MIN, YEAR_MAX = 1985, 2027      # 2027 model-year cars were already on sale in autumn 2026
ODO_MAX = 500_000                    # miles
TARGET = "price"

RAW_USED = ["id", "price", "year", "odometer", "manufacturer", "model", "condition",
            "cylinders", "fuel", "title_status", "transmission", "drive", "type",
            "paint_color", "state", "lat", "long", "seller_type", "image_count",
            "delivery_available", "odometer_broken", "odometer_rolled_over",
            "VIN", "posting_date"]

NUMERIC = ["age", "age_sq", "odometer", "miles_per_year", "cylinders_n",
           "condition_rank", "lat", "long", "image_count"]
BINARY = ["delivery_available", "odometer_broken", "odometer_rolled_over", "has_vin"]
CATEGORICAL = ["manufacturer", "fuel", "title_status", "transmission", "drive",
               "type", "paint_color", "state", "seller_type"]
HIGH_CARD = ["model"]
FEATURES = NUMERIC + BINARY + CATEGORICAL + HIGH_CARD

CONDITION_ORDER = {"salvage": 0, "fair": 1, "good": 2, "excellent": 3, "like new": 4, "new": 5}


# ---------------------------------------------------------------- loading / cleaning
def load_raw(usecols=RAW_USED) -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            "vehicles.csv not found. Download it from "
            "https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data "
            "and put it in the project root (see README).")
    df = pd.read_csv(RAW_CSV, usecols=usecols, low_memory=False)
    df["price"] = df["price"].astype(float)      # one absurd entry (1e24) blocks integer parsing
    return df


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed, rule-based cleaning. No statistic is learned from the data here."""
    log = [("raw listings", len(raw))]
    df = raw.copy()

    df = df[df["price"].between(PRICE_MIN, PRICE_MAX)]
    log.append((f"price within ${PRICE_MIN:,}-${PRICE_MAX:,}", len(df)))
    df = df[df["year"].between(YEAR_MIN, YEAR_MAX)].copy()
    log.append((f"model year {YEAR_MIN}-{YEAR_MAX}", len(df)))

    for c in ["manufacturer", "model", "condition", "cylinders", "fuel", "title_status",
              "transmission", "drive", "type", "paint_color", "state", "seller_type"]:
        df[c] = df[c].str.strip().str.lower()

    # Implausible odometer readings become missing (imputed later, inside the folds).
    age = YEAR_MAX - df["year"]
    bad = (df["odometer"] > ODO_MAX) | ((df["odometer"] < 1000) & (age >= 4))
    df.loc[bad, "odometer"] = np.nan

    # De-duplication: the same car is re-posted in many regions. Keep the newest post.
    df["posting_date"] = pd.to_datetime(df["posting_date"], utc=True)
    df = df.sort_values(["posting_date", "id"], ascending=False)
    vin = df["VIN"].str.strip().str.upper()
    df["has_vin"] = vin.notna().astype(int)
    df = df[~(vin.notna() & vin.duplicated())]
    log.append(("one listing per VIN", len(df)))
    # Listings without a usable VIN match: same year, odometer, make and model = same car.
    key = ["year", "odometer", "manufacturer", "model"]
    df = df.sort_values("has_vin", ascending=False, kind="stable")   # prefer the VIN copy
    dup = df.duplicated(key) & (df["has_vin"].eq(0)) & df["odometer"].notna()
    df = df[~dup]
    log.append(("same year + odometer + make + model", len(df)))
    key2 = ["year", "price", "manufacturer", "model", "state"]
    dup2 = df.duplicated(key2) & df["odometer"].isna()
    df = df[~dup2]
    log.append(("no odometer: same year + price + make + model + state", len(df)))

    df = df.sort_values("id").reset_index(drop=True)
    steps = pd.DataFrame(log, columns=["step", "rows"])
    steps["removed"] = (-steps["rows"].diff()).fillna(0).astype(int)
    return df, steps


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise feature construction (uses only values of the same row)."""
    out = df[["id", TARGET]].copy()
    out["age"] = (YEAR_MAX - df["year"]).astype(float)
    out["age_sq"] = out["age"] ** 2
    out["odometer"] = df["odometer"].astype(float)
    out["miles_per_year"] = out["odometer"] / (out["age"] + 1)
    out["cylinders_n"] = pd.to_numeric(df["cylinders"].str.extract(r"(\d+)")[0], errors="coerce")
    out["condition_rank"] = df["condition"].map(CONDITION_ORDER)
    for c in ["lat", "long", "image_count"] + BINARY:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in CATEGORICAL + HIGH_CARD:
        out[c] = df[c].fillna("missing").astype(str)
    return out


# ---------------------------------------------------------------- split and folds
def price_bins(y, q=10):
    return pd.qcut(np.asarray(y, dtype=float), q=q, labels=False, duplicates="drop")


def make_split(data: pd.DataFrame) -> pd.DataFrame:
    """80/20 split stratified by price decile; 5 stratified folds in the training part."""
    tr, te = train_test_split(np.arange(len(data)), test_size=TEST_SIZE,
                              random_state=SEED, stratify=price_bins(data[TARGET]))
    fold = np.full(len(data), -1)          # -1 = test set
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    tr = np.sort(tr)
    for k, (_, va) in enumerate(skf.split(tr, price_bins(data[TARGET].iloc[tr]))):
        fold[tr[va]] = k
    return pd.DataFrame({"id": data["id"].to_numpy(), "fold": fold})


def load_train_test():
    data = pd.read_parquet(DATA_DIR / "clean.parquet")
    split = pd.read_csv(DATA_DIR / "split_indices.csv.gz")
    assert (data["id"].to_numpy() == split["id"].to_numpy()).all()
    is_test = split["fold"].eq(-1).to_numpy()
    train, test = data[~is_test].reset_index(drop=True), data[is_test].reset_index(drop=True)
    folds = split.loc[~is_test, "fold"].to_numpy()
    cv = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(N_SPLITS)]
    return train[FEATURES], train[TARGET], test[FEATURES], test[TARGET], cv


# ---------------------------------------------------------------- shared encoding
def make_preprocessor() -> ColumnTransformer:
    """Identical for all members; always fitted inside the training fold."""
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler())])
    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200,
                        sparse_output=False, dtype=np.float32)
    # Models with few listings are shrunk towards the mean; out-of-fold values in training.
    tgt = Pipeline([("target", TargetEncoder(target_type="continuous", smooth=20,
                                             cv=5, random_state=SEED)),
                    ("scale", StandardScaler())])
    return ColumnTransformer([("num", num, NUMERIC), ("bin", "passthrough", BINARY),
                              ("cat", ohe, CATEGORICAL), ("model", tgt, HIGH_CARD)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


class MutualInfoSelector(TransformerMixin, BaseEstimator):
    """Filter: keep the k features with the highest mutual information with the target.

    MI is estimated on a fixed-seed subsample of the training fold to keep it fast.
    """

    def __init__(self, k=40, n_sample=15_000, random_state=SEED):
        self.k, self.n_sample, self.random_state = k, n_sample, random_state

    def fit(self, X, y):
        y = np.asarray(y)
        idx = np.random.RandomState(self.random_state).permutation(len(y))[: self.n_sample]
        Xs = X.iloc[idx]
        discrete = np.array([Xs[c].nunique() <= 2 for c in Xs.columns])
        self.scores_ = mutual_info_regression(Xs.to_numpy(), y[idx], discrete_features=discrete,
                                              random_state=self.random_state, n_jobs=N_JOBS)
        self.feature_names_in_ = np.asarray(X.columns)
        self.support_ = np.zeros(X.shape[1], bool)
        self.support_[np.argsort(-self.scores_, kind="stable")[: self.k]] = True
        return self

    def transform(self, X):
        return X.loc[:, self.support_]

    def get_support(self):
        return self.support_

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.support_]


def _to_price(z):
    """Inverse of log1p, limited to the price range that defines the task."""
    return np.expm1(np.clip(z, np.log1p(PRICE_MIN), np.log1p(PRICE_MAX)))


def make_pipeline(model, selector=None, log_target=True, memory=None):
    """preprocess -> (select) -> model, learning log(price) and predicting dollars.

    The target is transformed outside the pipeline, so encoder, selector and model all
    see the same training-fold log prices.
    """
    steps = [("prep", make_preprocessor())]
    if selector is not None:
        steps.append(("select", clone(selector)))
    pipe = Pipeline(steps + [("model", model)], memory=memory)
    if not log_target:
        return pipe
    return TransformedTargetRegressor(pipe, func=np.log1p, inverse_func=_to_price,
                                      check_inverse=False)


# ---------------------------------------------------------------- metrics and evaluation
METRICS = ["MAE", "RMSE", "R2", "MAPE"]      # MAE is the primary metric


def score(y, p) -> dict:
    return {"MAE": mean_absolute_error(y, p), "RMSE": root_mean_squared_error(y, p),
            "R2": r2_score(y, p), "MAPE": 100 * mean_absolute_percentage_error(y, p)}


def n_features_of(est) -> int:
    pipe = getattr(est, "regressor_", est)
    if not isinstance(pipe, Pipeline):
        return 0
    return len(pipe[:-1].get_feature_names_out())


def cross_validate_model(est, X, y, cv, verbose=True, name=""):
    """Same folds for everyone. Returns the per-fold validation and training scores."""
    rows = []
    for k, (tr, va) in enumerate(cv):
        e = clone(est)
        t = time.perf_counter()
        e.fit(X.iloc[tr], y.iloc[tr])
        fit_s = time.perf_counter() - t
        rows.append({"fold": k, **score(y.iloc[va], e.predict(X.iloc[va])),
                     "train_MAE": mean_absolute_error(y.iloc[tr], e.predict(X.iloc[tr])),
                     "fit_s": fit_s, "n_features": n_features_of(e)})
    out = pd.DataFrame(rows)
    if verbose:
        print(f"{name:<38} MAE {out.MAE.mean():7,.0f} ± {out.MAE.std():4,.0f}   "
              f"R2 {out.R2.mean():.3f}   {out.fit_s.mean():5.1f} s/fold", flush=True)
    return out


def tuning_sample(X, y, n=30_000):
    """Fixed random part of the training set used for the randomised searches."""
    idx = np.random.RandomState(SEED).permutation(len(y))[:n]
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def comparison_table(cv_results: dict, meta: dict, test_scores: dict) -> pd.DataFrame:
    rows = []
    for name, r in cv_results.items():
        row = {"model": name, "subset": meta[name], "n_features": int(round(r.n_features.mean()))}
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_sd"] = r[m].mean(), r[m].std()
        row["train_MAE"] = r.train_MAE.mean()
        row["fit_s"] = r.fit_s.mean()
        row.update({f"test_{m}": v for m, v in test_scores[name].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def show_table(t: pd.DataFrame):
    """Formatted view; the best value per metric is marked with *."""
    f = {"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R2": "{:.3f}", "MAPE": "{:.1f}"}
    v = t[["model", "subset", "n_features"]].copy()
    for m in METRICS:
        best = t[f"{m}_mean"].idxmax() if m == "R2" else t[f"{m}_mean"].idxmin()
        v[f"{m} (CV)"] = [f[m].format(a) + " ± " + f[m].format(b) + (" *" if i == best else "")
                          for i, a, b in zip(t.index, t[f"{m}_mean"], t[f"{m}_sd"])]
    v["train MAE"] = t["train_MAE"].map("{:,.0f}".format)
    for m in METRICS:
        v[f"{m} (test)"] = t[f"test_{m}"].map(f[m].format)
    v["fit time (s)"] = t["fit_s"].map("{:.1f}".format)
    return v


def save_json(obj, name):
    (RESULTS_DIR / name).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


# ---------------------------------------------------------------- plotting style
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def set_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False})
