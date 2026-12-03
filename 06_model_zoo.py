"""Predict the TCS final grade from the first 8 weeks of Moodle activity.

Usage
-----
    python 06_model_zoo.py

Needs the private `tcs_dataset/` folder next to this file
(`tcs_dataset/data/<year>/...`).  Builds the features, evaluates four models with
leave-one-year-out cross-validation, scores the held-out cohorts 2025 and 2026,
and writes `model_zoo_results.csv`, `model_zoo_test.csv` and `model_zoo.png`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "modeling"))

from features import ALL_YEARS, build, data_dir  # noqa: E402

DEV_YEARS = [2019, 2021, 2022, 2023, 2024]
TEST_YEARS = [2025, 2026]
CLIP = (0.0, 110.0)


def load_table() -> pd.DataFrame:
    frames = [build(year)[0] for year in ALL_YEARS]
    df = pd.concat(frames, ignore_index=True)
    return df.dropna(subset=["target"]).sort_values(["year", "actor_id"]).reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    prefixes = ("act_", "hw", "rel_")
    extra = ("course_views", "course_module_views")
    return [c for c in df.columns if c.startswith(prefixes) or c in extra]


def cohort_z(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Z-score every feature inside its cohort (no labels involved)."""
    X = df[cols].replace([np.inf, -np.inf], np.nan)
    grouped = X.groupby(df["year"])
    X = (X - grouped.transform("mean")) / grouped.transform("std").replace(0, np.nan)
    return X.values


def build_models() -> dict:
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "ridge": Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=300.0)),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", RandomForestRegressor(n_estimators=500, max_features=0.3,
                                            min_samples_leaf=3, n_jobs=-1, random_state=42)),
        ]),
        "lightgbm": LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15,
                                  min_child_samples=10, colsample_bytree=0.7, reg_lambda=1.0,
                                  objective="quantile", alpha=0.5, n_jobs=4, verbose=-1,
                                  random_state=42),
        "catboost": CatBoostRegressor(iterations=800, learning_rate=0.03, depth=4,
                                      loss_function="MAE", l2_leaf_reg=3.0, random_seed=42,
                                      thread_count=4, verbose=0, allow_writing_files=False),
    }


def main() -> None:
    print(f"dataset: {data_dir()}")
    df = load_table()
    cols = feature_columns(df)
    X = cohort_z(df, cols)
    y = df["target"].values
    years = df["year"].values
    train_mask = np.isin(years, DEV_YEARS)
    print(f"features: {len(cols)}   train: {train_mask.sum()}   test: {(~train_mask).sum()}")

    models = build_models()
    X_dev, y_dev, years_dev = X[train_mask], y[train_mask], years[train_mask]
    rows = []
    for name, model in models.items():
        oof = np.zeros(len(y_dev))
        for year in DEV_YEARS:
            train, holdout = years_dev != year, years_dev == year
            oof[holdout] = np.clip(model.fit(X_dev[train], y_dev[train]).predict(X_dev[holdout]),
                                   *CLIP)
        cv_mae = float(np.mean(np.abs(y_dev - oof)))

        model.fit(X_dev, y_dev)
        year_mae = {}
        for year in TEST_YEARS:
            mask = years == year
            pred = np.clip(model.predict(X[mask]), *CLIP)
            year_mae[year] = float(np.mean(np.abs(y[mask] - pred)))
        rows.append({"model": name, "cv_MAE": cv_mae,
                     "test_MAE_2025": year_mae[2025], "test_MAE_2026": year_mae[2026]})
        print(f"{name:14s} CV {cv_mae:6.2f}   test {year_mae[2025]:6.2f} / {year_mae[2026]:6.2f}")

    table = pd.DataFrame(rows).sort_values("cv_MAE").reset_index(drop=True)
    table.to_csv(ROOT / "model_zoo_results.csv", index=False)

    mean_grade = float(y[train_mask].mean())
    test_rows = []
    for year in TEST_YEARS:
        mask = years == year
        test_rows.append({"year": year, "students": int(mask.sum()),
                          "MAE_baseline": float(np.mean(np.abs(y[mask] - mean_grade)))})
    pd.DataFrame(test_rows).to_csv(ROOT / "model_zoo_test.csv", index=False)

    best_name = table.iloc[0]["model"]
    print(f"\nbaseline (train mean {mean_grade:.1f}): "
          f"{test_rows[0]['MAE_baseline']:.2f} / {test_rows[1]['MAE_baseline']:.2f}")
    print(f"best model: {best_name}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    plot = table.sort_values("cv_MAE", ascending=False)
    axes[0].barh(plot["model"], plot["cv_MAE"], color="#4c78a8")
    axes[0].set_xlabel("leave-one-year-out MAE")
    axes[0].set_title("Cross-validation")

    x = np.arange(len(table))
    axes[1].bar(x - 0.2, table["test_MAE_2025"], width=0.4, label="2025", color="#4c78a8")
    axes[1].bar(x + 0.2, table["test_MAE_2026"], width=0.4, label="2026", color="#e45756")
    axes[1].axhline(np.mean([r["MAE_baseline"] for r in test_rows]), color="k", ls="--",
                    lw=1, label="baseline")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(table["model"], rotation=20)
    axes[1].set_ylabel("MAE")
    axes[1].set_title("Held-out cohorts")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "model_zoo.png", dpi=140)

    print(f"written: model_zoo_results.csv, model_zoo_test.csv, model_zoo.png")


if __name__ == "__main__":
    main()
