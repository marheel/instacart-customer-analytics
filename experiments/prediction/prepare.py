"""Read the Kaggle archive, profile all prior lines and reproduce the 5% sample."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from features import build_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 42


def main():
    RESULTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    archive = ROOT.parents[1] / "data" / "instacart.zip"
    with ZipFile(archive) as z:
        members = {Path(name).name: name for name in z.namelist()}

        def read(name, **options):
            with z.open(members[name]) as stream:
                return pd.read_csv(stream, **options)

        orders = read("orders.csv")
        products = read("products.csv")
        departments = read("departments.csv")
        population = orders.user_id.unique()
        counts = {"all_users": len(population), "all_orders": len(orders),
                  "catalog_products": len(products)}
        orders.days_since_prior_order.value_counts().sort_index().to_csv(
            RESULTS / "order_intervals.csv", header=["orders"])
        prior_orders = orders.loc[orders.eval_set == "prior", ["order_id", "user_id"]]
        n_order_slots = int(orders.order_id.max()) + 1
        items_by_order = np.zeros(n_order_slots, dtype=np.int32)
        repeats_by_order = np.zeros(n_order_slots, dtype=np.int32)
        orders.groupby(["eval_set", "order_dow"]).size().to_csv(
            RESULTS / "orders_by_weekday.csv", header=["orders"])
        sampled = np.random.RandomState(SEED).choice(
            population, int(len(population) * 0.05), replace=False)
        orders = orders[orders.user_id.isin(sampled)].copy()
        users = orders.loc[orders.eval_set == "train", "user_id"]
        order_ids = set(orders.order_id)
        detail = {}
        for phase in ["prior", "train"]:
            pieces = []
            total = repeats = 0
            product_counts = np.zeros(int(products.product_id.max()) + 1, dtype=np.int64)
            with z.open(members[f"order_products__{phase}.csv"]) as stream:
                for chunk in pd.read_csv(stream, chunksize=500_000):
                    total += len(chunk)
                    repeats += int(chunk.reordered.sum())
                    if phase == "prior":
                        product_counts += np.bincount(chunk.product_id, minlength=len(product_counts))
                        np.add.at(items_by_order, chunk.order_id, 1)
                        np.add.at(repeats_by_order, chunk.order_id, chunk.reordered)
                    pieces.append(chunk[chunk.order_id.isin(order_ids)].copy())
            if phase == "prior":
                size = items_by_order[prior_orders.order_id]
                repeated = repeats_by_order[prior_orders.order_id]
                assert (size > 0).all()
                pd.Series(size).value_counts().sort_index().to_csv(
                    RESULTS / "basket_sizes.csv", index_label="items", header=["orders"])
                counts["prior_orders"] = len(size)
                counts["prior_unique_user_product_pairs"] = int(total - repeats)
                counts["prior_all_new_baskets"] = int((repeated == 0).sum())
                counts["prior_all_repeat_baskets"] = int((repeated == size).sum())
                profile = products.assign(prior_lines=product_counts[products.product_id])
                profile.nlargest(20, "prior_lines").to_csv(RESULTS / "top_products.csv", index=False)
                profile.merge(departments, on="department_id").groupby("department").prior_lines.sum().sort_values(
                    ascending=False).to_csv(RESULTS / "departments.csv")
            detail[phase] = pd.concat(pieces, ignore_index=True)
            counts[f"all_{phase}_lines"] = total
            counts[f"all_{phase}_repeat_lines"] = repeats

    last_prior = orders[orders.eval_set == "prior"].groupby("user_id").order_number.max()
    targets = orders[orders.eval_set == "train"].set_index("user_id")
    assert (last_prior.loc[targets.index] + 1 == targets.order_number).all()
    assert targets.index.is_unique
    candidates, numeric, categories = build_features(
        orders, detail["prior"], detail["train"], products, users)
    fit_users, test_users = train_test_split(users.tolist(), test_size=0.2, random_state=SEED)
    assert set(fit_users).isdisjoint(test_users)
    candidates["test"] = candidates.user_id.isin(test_users)
    lines = detail["train"].merge(targets.reset_index()[["user_id", "order_id"]],
                                  on="order_id", validate="many_to_one")
    assert not lines.duplicated(["user_id", "product_id"]).any()
    basket = lines.groupby("user_id").agg(all_items=("product_id", "size"),
                                          repeat_items=("reordered", "sum"))
    labels = candidates.groupby("user_id").label.sum()
    assert labels.eq(basket.repeat_items.reindex(labels.index)).all()
    counts.update(sampled_users=len(sampled), sampled_orders=len(orders),
                  sampled_prior_lines=len(detail["prior"]), labeled_users=len(users),
                  fit_users=len(fit_users), test_users=len(test_users),
                  candidate_rows=len(candidates), fit_rows=int((~candidates.test).sum()),
                  test_rows=int(candidates.test.sum()), features=len(numeric)+1,
                  test_positives=int(candidates.loc[candidates.test, "label"].sum()))
    candidates.to_parquet(DATA / "candidates.parquet", index=False)
    basket.loc[test_users].to_csv(RESULTS / "test_baskets.csv")
    products.to_csv(DATA / "catalog.csv", index=False)
    with archive.open("rb") as stream:
        counts["archive_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = dict(counts=counts, numeric=numeric, gap_categories=categories, seed=SEED)
    (RESULTS / "sample.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
