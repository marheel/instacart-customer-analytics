"""Verify held-out metrics independently, then compare with the upstream notebook."""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
# Printed in cell 97 of upstream/instacart_analysis.ipynb (commit recorded in README).
REFERENCE = [
    ("Frequency", "baseline", 1, None, None, .3210, .2832),
    ("LR", "full", 55, .8238, .3991, .3677, .3171),
    ("LR", "pruned", 47, .8203, .3900, .3574, .3121),
    ("LightGBM", "full", 55, .8300, .4153, .3782, .3198),
    ("LightGBM", "pruned", 47, .8300, .4153, .3787, .3210),
    ("XGBoost", "full", 55, .8294, .4133, .3782, .3180),
    ("XGBoost", "pruned", 47, .8293, .4134, .3777, .3196),
]


def main():
    sample = json.loads((OUT / "sample.json").read_text())["counts"]
    expected = {"sampled_users": 10310, "labeled_users": 6579, "candidate_rows": 426064,
                "fit_rows": 340174, "test_rows": 85890, "test_positives": 8177,
                "features": 55}
    for key, value in expected.items():
        assert sample[key] == value, (key, sample[key], value)
    pred = pd.read_parquet(OUT / "predictions.parquet")
    metrics = pd.read_csv(OUT / "metrics.csv")
    assert len(metrics) == len(REFERENCE)
    assert not pred.duplicated(["user_id", "product_id"]).any()
    assert len(pred) == sample["test_rows"]
    baskets = pd.read_csv(OUT / "test_baskets.csv").set_index("user_id")
    assert pred.groupby("user_id").label.sum().eq(baskets.repeat_items).all()
    rows = []
    for record in metrics.itertuples():
        score = record.model if record.stage == "baseline" else f"{record.model}_{record.stage}"
        prob = pred[score].to_numpy()
        assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
        assert np.isclose(average_precision_score(pred.label, prob), record.average_precision)
        assert np.isclose(roc_auc_score(pred.label, prob), record.roc_auc)
        hits = []
        for uid, group in pred.groupby("user_id"):
            chosen = group.nlargest(10, score)
            matched = chosen.label.sum()
            hits.append((matched / max(1, baskets.loc[uid, "repeat_items"]),
                         matched / baskets.loc[uid, "all_items"]))
        assert np.allclose(np.mean(hits, axis=0), [record.repeat_recall10, record.basket_recall10])
        source = next(row for row in REFERENCE if row[:2] == (record.model, record.stage))
        for key, original in zip(["features", "roc_auc", "average_precision",
                                  "adaptive_repeat_f1", "repeat_f1_5"], source[2:]):
            actual = getattr(record, key)
            rows.append(dict(model=record.model, stage=record.stage, metric=key,
                             upstream=original, local=actual,
                             difference=None if original is None else actual-original))
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
    versions = {pkg: version(pkg) for pkg in ["numpy", "pandas", "scikit-learn",
                                              "lightgbm", "xgboost", "pyarrow"]}
    (OUT / "versions.json").write_text(json.dumps(versions, indent=2))
    print("Verified upstream sample dimensions, held-out labels, AP, AUC and both Recall@10 metrics.")


if __name__ == "__main__":
    main()
