"""Refit the published first-round configurations and repeat feature pruning."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import GroupKFold, ParameterGrid
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42


def make_model(name):
    if name == "LR":
        return LogisticRegression(C=0.01, l1_ratio=1, solver="saga", max_iter=500,
                                  random_state=SEED)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=63,
                              min_child_samples=50, reg_lambda=0, verbosity=-1,
                              random_state=SEED, n_jobs=3)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, learning_rate=0.02, max_depth=7,
                             min_child_weight=30, reg_lambda=0.5, eval_metric="logloss",
                             random_state=SEED, n_jobs=3)
    raise ValueError(name)


def fit_predict(name, train, test, features, params=None):
    x = train[features].copy()
    y = test[features].copy()
    if name == "LR":
        if "up_purchase_trend" in x:
            x["up_purchase_trend"] = x.up_purchase_trend.clip(upper=10)
            y["up_purchase_trend"] = y.up_purchase_trend.clip(upper=10)
        numeric = [col for col in features if col != "o_gap_bin"]
        scaler = RobustScaler().fit(x[numeric])
        x = x.astype("float64")
        y = y.astype("float64")
        x[numeric] = scaler.transform(x[numeric])
        y[numeric] = scaler.transform(y[numeric])
    model = make_model(name).set_params(**(params or {})).fit(x, train.label)
    return model, model.predict_proba(y)[:, 1]


def evaluate(frame, scores, baskets):
    ranked = frame[["user_id", "label"]].assign(score=scores)
    # Stable tie order reproduces the notebook's rank(method='first') for fixed k.
    ranked = ranked.sort_values("score", ascending=False, kind="stable")
    groups = ranked.groupby("user_id", sort=False)
    rank = groups.cumcount() + 1
    row = {"roc_auc": roc_auc_score(frame.label, scores),
           "average_precision": average_precision_score(frame.label, scores)}
    for k in [5, 10]:
        top = ranked[rank <= k].groupby("user_id").label.agg(["size", "sum"])
        actual = baskets.loc[top.index]
        row[f"precision{k}"] = (top["sum"] / top["size"]).mean()
        row[f"repeat_recall{k}"] = (top["sum"] / actual.repeat_items.clip(lower=1)).mean()
        row[f"basket_recall{k}"] = (top["sum"] / actual.all_items).mean()
        row[f"repeat_f1_{k}"] = (2 * top["sum"] / (actual.repeat_items + top["size"])).mean()
    # Same expected-F1 approximation and empty-basket convention as upstream.
    adaptive = []
    for uid, original in frame[["user_id", "label"]].assign(score=scores).groupby("user_id"):
        # The published adaptive rule uses numpy's argsort, including its handling of ties.
        group = original.iloc[np.argsort(-original.score.to_numpy())]
        prob = group.score.to_numpy(dtype=np.float64)
        sizes = np.arange(1, len(prob) + 1)
        objective = 2 * prob.cumsum() / (sizes + prob.sum())
        none = np.exp(np.log1p(-np.clip(prob, 1e-15, 1-1e-15)).sum())
        best = int(np.argmax(np.r_[none, objective]))
        denominator = best + baskets.loc[uid, "repeat_items"]
        adaptive.append(2 * group.label.iloc[:best].sum() / denominator if denominator else 0)
    row["adaptive_repeat_f1"] = float(np.mean(adaptive))
    return row


def choose_parameters(name, fit, features, grid_search):
    # Default: verify published hyperparameters by the same three user-level folds.
    # --grid-search: choose the parameters afresh, scoring every original combination.
    grids = {
        "LR": {"C": [0.001, 0.005, 0.01],
               "class_weight": [None, {0: 1, 1: 5}, {0: 1, 1: 9}, {0: 1, 1: 15}]},
        "LightGBM": {"n_estimators": [300, 500], "learning_rate": [0.02, 0.05],
                     "num_leaves": [63, 127], "min_child_samples": [30, 50], "reg_lambda": [0, 0.5]},
        "XGBoost": {"n_estimators": [300, 500], "learning_rate": [0.02, 0.05],
                    "max_depth": [7, 9], "min_child_weight": [30, 50], "reg_lambda": [0, 0.5]},
    }
    parameters = ParameterGrid(grids[name]) if grid_search else [{}]
    folds = list(GroupKFold(3).split(fit, fit.label, groups=fit.user_id))
    best_score = -1
    history = []
    for params in parameters:
        fold_ap = []
        for train_idx, val_idx in folds:
            subtrain, val = fit.iloc[train_idx], fit.iloc[val_idx]
            assert not set(subtrain.user_id).intersection(val.user_id)
            _, scores = fit_predict(name, subtrain, val, features, params)
            fold_ap.append(average_precision_score(val.label, scores))
        mean = float(np.mean(fold_ap))
        applied = make_model(name).set_params(**params).get_params()
        history.append({"model": name, "parameters": {key: applied[key] for key in grids[name]},
                        "fold_ap": fold_ap, "mean_ap": mean})
        if mean > best_score:
            best_score, best = mean, params
    return best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-search", action="store_true", help="repeat all 228 CV fits")
    args = parser.parse_args()
    meta = json.loads((OUT / "sample.json").read_text())
    frame = pd.read_parquet(ROOT / "data/candidates.parquet")
    frame["o_gap_bin"] = pd.Categorical(frame.o_gap_bin,
                                        categories=meta["gap_categories"][0]).codes
    fit = frame.loc[~frame.test]
    test = frame.loc[frame.test]
    baskets = pd.read_csv(OUT / "test_baskets.csv", index_col="user_id")
    assert set(test.user_id) == set(baskets.index)
    freq = test.up_order_frequency
    all_features = ["o_gap_bin"] + meta["numeric"]
    metrics = [dict(model="Frequency", stage="baseline", features=1,
                    **evaluate(test, freq, baskets))]
    predictions = test[["user_id", "product_id", "label"]].assign(Frequency=freq)
    gains = {}
    selected = {}
    cv_history = []
    features = all_features
    for stage in ["full", "pruned"]:
        for name in ["LightGBM", "XGBoost", "LR"]:
            print(f"Fitting {name} / {stage} ({len(features)} features)", flush=True)
            if stage == "full":
                selected[name], history = choose_parameters(name, fit, features, args.grid_search)
                cv_history.extend(history)
                (OUT / "cross_validation.json").write_text(json.dumps(cv_history, indent=2))
            start = monotonic()
            model, prob = fit_predict(name, fit, test, features, selected[name])
            metrics.append(dict(model=name, stage=stage, features=len(features),
                                seconds=round(monotonic()-start, 2), **evaluate(test, prob, baskets)))
            predictions[f"{name}_{stage}"] = prob
            pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
            predictions.to_parquet(OUT / "predictions.parquet", index=False)
            if stage == "full" and name != "LR":
                gain = (model.booster_.feature_importance(importance_type="gain")
                        if name == "LightGBM" else model.feature_importances_)
                gains[name] = (100 * pd.Series(gain, index=features) / gain.sum()).round(2)
        if stage == "full":
            importance = pd.DataFrame(gains)
            protected = ["up_orders_since_last_purchase", "up_order_frequency", "up_purchase_count"]
            importance["dropped"] = ((importance.LightGBM <= 0.25) &
                                     (importance.XGBoost <= 0.5) &
                                     ~importance.index.isin(protected))
            importance.to_csv(OUT / "feature_importance.csv", index_label="feature")
            features = importance.index[~importance.dropped].tolist()
    focus = predictions[predictions.user_id == 124]
    if focus.empty:
        focus = predictions[predictions.user_id == predictions.user_id.min()]
    catalog = pd.read_csv(ROOT / "data/catalog.csv", usecols=["product_id", "product_name"])
    focus.nlargest(10, "LightGBM_full").merge(catalog, on="product_id").to_csv(
        OUT / "case_top10.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
