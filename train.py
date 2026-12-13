import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import BASE, CATEGORICAL, encode_specs, engineer

ROOT = Path(__file__).resolve().parent
SOURCE = "https://huggingface.co/datasets/bitsnaps/laptops_specs"
REVISION = "a3b2ad1e5c4c324f4f49c2f55cb72f01b22654f8"
PRICE = "actual_price"


def prepare(path):
    columns = ["title", "price_da", *BASE]
    frame = pd.read_parquet(path, columns=columns) if path.suffix == ".parquet" else pd.read_csv(path)
    raw_count = len(frame)
    frame = frame[columns].rename(columns={"price_da": PRICE})
    frame[PRICE] = pd.to_numeric(frame[PRICE], errors="coerce")
    frame["group"] = (
        frame["title"].astype("string").str.normalize("NFKC").str.casefold()
        .str.replace(r"[^\w]|_", "", regex=True)
    )
    valid = frame[PRICE].between(5_000, 2_000_000) & frame["group"].fillna("").ne("")
    frame = frame.loc[valid].copy()
    frame[BASE] = encode_specs(frame)
    deduplicated = frame.drop_duplicates(["group", PRICE, *BASE]).reset_index(drop=True)
    deduplicated["listing_id"] = np.arange(1, len(deduplicated) + 1)
    audit = {
        "source": SOURCE, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "raw_rows": raw_count, "invalid_price_or_title": raw_count - len(frame),
        "duplicates_removed": len(frame) - len(deduplicated), "clean_rows": len(deduplicated),
        "title_groups": int(deduplicated["group"].nunique()),
        "currency": "DZD", "price_floor": 5000, "price_ceiling": 2000000,
    }
    return deduplicated, audit


def split(frame):
    development, test = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=31)
                             .split(frame, groups=frame["group"]))
    remaining = frame.iloc[development]
    fit, calibration = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=71)
                            .split(remaining, groups=remaining["group"]))
    return development[fit], development[calibration], test


def candidates():
    return {
        "Median baseline": (DummyRegressor(strategy="median"), {}),
        "Ridge": (Ridge(), {"ridge__alpha": [1, 10, 40]}),
        "K-nearest neighbors": (KNeighborsRegressor(weights="distance"), {
            "kneighborsregressor__n_neighbors": [8, 20]}),
        "Random forest": (RandomForestRegressor(n_estimators=100, random_state=31, n_jobs=3), {
            "randomforestregressor__min_samples_leaf": [2, 5]}),
        "Extra trees": (ExtraTreesRegressor(n_estimators=120, random_state=31, n_jobs=3), {
            "extratreesregressor__min_samples_leaf": [1, 3]}),
        "Histogram gradient boosting": (HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, early_stopping=False, random_state=31
        ), {"histgradientboostingregressor__max_leaf_nodes": [15, 31]}),
    }


def pipeline(estimator, columns):
    if isinstance(estimator, DummyRegressor):
        return make_pipeline(estimator)
    categorical = [c for c in columns if c in CATEGORICAL]
    numeric = [c for c in columns if c not in CATEGORICAL]
    dense = isinstance(estimator, HistGradientBoostingRegressor)
    preparation = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                      min_frequency=12, sparse_output=not dense), categorical),
    ])
    return make_pipeline(preparation, estimator)


def predict_prices(model, frame):
    return np.maximum(0, model.predict(frame))


def negative_mae(model, x, y):
    return -mean_absolute_error(y, predict_prices(model, x))


def run(source):
    output = ROOT / "data"
    tables = ROOT / "powerbi"
    output.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    frame, audit = prepare(source)
    fit, calibration, holdout = split(frame)
    audit.update(fit_rows=len(fit), calibration_rows=len(calibration), test_rows=len(holdout))
    folds = list(GroupKFold(n_splits=4).split(frame.iloc[fit], groups=frame["group"].iloc[fit]))
    y = frame[PRICE]
    x = engineer(frame)
    models = candidates()
    scores = []
    searches = {}
    for name, (estimator, params) in models.items():
        search = GridSearchCV(pipeline(estimator, x.columns), params, cv=folds, scoring=negative_mae,
                              error_score="raise")
        search.fit(x.iloc[fit], y.iloc[fit])
        searches[name] = search
        scores.append({
            "model": name, "cv_mae": -search.best_score_,
            "cv_mae_sd": search.cv_results_["std_test_score"][search.best_index_],
            "parameters": json.dumps(search.best_params_),
        })
        print(f"{name}: {-search.best_score_:,.0f} DZD CV MAE", flush=True)
    leaderboard = pd.DataFrame(scores).sort_values("cv_mae")
    winner = leaderboard.iloc[0]["model"]
    chosen = searches[winner].best_estimator_
    raw_x = encode_specs(frame)
    raw_search = GridSearchCV(pipeline(models[winner][0], raw_x.columns), models[winner][1],
                              cv=folds, scoring=negative_mae, error_score="raise")
    raw_search.fit(raw_x.iloc[fit], y.iloc[fit])
    leaderboard.assign(selected=leaderboard["model"].eq(winner)).to_csv(
        tables / "model_comparison.csv", index=False
    )
    pd.DataFrame([
        {"feature_set": "Raw normalized specs", "cv_mae": -raw_search.best_score_},
        {"feature_set": "Raw specs + engineered features", "cv_mae": -searches[winner].best_score_},
    ]).to_csv(tables / "feature_ablation.csv", index=False)

    residuals = np.abs(y.iloc[calibration] - predict_prices(chosen, x.iloc[calibration]))
    quantile_index = min(len(residuals), math.ceil(0.90 * (len(residuals) + 1))) - 1
    radius = float(np.sort(residuals)[quantile_index])
    actual = y.iloc[holdout]
    predicted = predict_prices(chosen, x.iloc[holdout])
    baseline = predict_prices(searches["Median baseline"].best_estimator_, x.iloc[holdout])
    listings = pd.concat([frame[["listing_id", "title", PRICE]], x], axis=1)
    listings["price_band"] = pd.cut(listings[PRICE], [0, 75_000, 150_000, np.inf],
                                    labels=["Budget", "Mid-range", "Premium"])
    listings.to_csv(tables / "listings.csv", index=False)
    report = listings.iloc[holdout].copy()
    report["predicted_price"] = predicted
    report["baseline_prediction"] = baseline
    report["signed_error"] = predicted - actual
    report["absolute_error"] = report["signed_error"].abs()
    report["baseline_absolute_error"] = (baseline - actual).abs()
    report["interval_low"] = np.maximum(0, predicted - radius)
    report["interval_high"] = predicted + radius
    report["interval_covered"] = actual.between(report["interval_low"], report["interval_high"])
    report.to_csv(tables / "test_predictions.csv", index=False)
    report.groupby("price_band", observed=True).agg(
        listings=("listing_id", "size"), mae=("absolute_error", "mean"),
        bias=("signed_error", "mean"), coverage=("interval_covered", "mean"),
    ).reset_index().to_csv(tables / "price_segment_errors.csv", index=False)
    report.nlargest(10, "absolute_error").to_csv(tables / "largest_misses.csv", index=False)

    importance = permutation_importance(chosen, x.iloc[holdout], actual, scoring=negative_mae,
                                        n_repeats=3, random_state=31)
    pd.DataFrame({"feature": x.columns, "mae_increase": importance.importances_mean,
                  "sd": importance.importances_std}).sort_values("mae_increase", ascending=False
    ).to_csv(tables / "feature_importance.csv", index=False)
    audit.update(
        model=winner, holdout_mae=mean_absolute_error(actual, predicted),
        baseline_mae=mean_absolute_error(actual, baseline), holdout_r2=r2_score(actual, predicted),
        holdout_rmse=root_mean_squared_error(actual, predicted), interval_radius=radius,
        interval_coverage=float(report["interval_covered"].mean()),
        engineered_cv_mae=-searches[winner].best_score_, raw_cv_mae=-raw_search.best_score_,
    )
    (output / "metrics.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    joblib.dump(chosen, output / "model.joblib", compress=3)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "laptops_specs.parquet")
    args = parser.parse_args()
    if not args.source.exists() and args.source == ROOT / "data" / "laptops_specs.parquet":
        args.source.parent.mkdir(exist_ok=True)
        urlretrieve(f"{SOURCE}/resolve/{REVISION}/laptops_specs.parquet", args.source)
    run(args.source)
