"""Aggregate the public Instacart archive at order, customer and aisle-pair level."""
import json
import sqlite3
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MIN_SUPPORT = 0.01
SEGMENTS = ["3–5", "6–10", "11–20", "21+"]
SIZES = ["1–5", "6–10", "11–20", "21+"]


def complete_baskets(stream):
    """The source is sorted by order_id. Carry the last order across chunk boundaries."""
    pending = None
    for chunk in pd.read_csv(stream, chunksize=500_000, dtype="int32"):
        block = pd.concat([pending, chunk], ignore_index=True) if pending is not None else chunk
        if not block.order_id.is_monotonic_increasing:
            raise ValueError("Order lines must be sorted by order_id.")
        last = block.order_id.iat[-1]
        boundary = block.order_id.searchsorted(last)
        if boundary:
            yield block.iloc[:boundary]
        pending = block.iloc[boundary:].copy()
    if pending is not None:
        yield pending


def summarize_lines(stream, expected_orders, products, aisle_slots):
    size = np.zeros(int(expected_orders.max()) + 1, dtype=np.int32)
    repeat = np.zeros_like(size)
    product_items = np.zeros(int(products.product_id.max()) + 1, dtype=np.int64)
    product_repeats = np.zeros_like(product_items)
    lookup = np.full(len(product_items), -1, dtype=np.int32)
    lookup[products.product_id] = products.aisle_id
    co = np.zeros((aisle_slots, aisle_slots), dtype=np.int64)
    for lines in complete_baskets(stream):
        if lines.duplicated(["order_id", "product_id"]).any() or not lines.reordered.isin([0, 1]).all():
            raise ValueError("Invalid order-item key or reordered flag.")
        ids, inverse, counts = np.unique(lines.order_id.to_numpy(), return_inverse=True, return_counts=True)
        prod = lines.product_id.to_numpy()
        aisle = lookup[prod]
        assert (aisle >= 0).all() and not size[ids].any()
        size[ids] = counts
        repeat[ids] = np.bincount(inverse, weights=lines.reordered, minlength=len(ids))
        product_items += np.bincount(prod, minlength=len(product_items))
        product_repeats += np.bincount(prod[lines.reordered.to_numpy() == 1], minlength=len(product_items))
        present = csr_matrix((np.ones(len(lines), dtype=np.int64), (inverse, aisle)),
                             shape=(len(ids), aisle_slots))
        present.data.fill(1)  # each aisle contributes once per basket
        co += (present.T @ present).toarray()
    assert np.array_equal(np.flatnonzero(size), np.sort(expected_orders))
    assert size.sum() == product_items.sum() and repeat.sum() == product_repeats.sum()
    assert (repeat <= size).all() and np.array_equal(co, co.T)
    baskets = pd.DataFrame({"order_id": expected_orders, "items": size[expected_orders],
                            "repeats": repeat[expected_orders]})
    totals = products.assign(items=product_items[products.product_id], repeats=product_repeats[products.product_id])
    return baskets, totals, co


def pair_rules(prior, target, n_prior, n_target, aisles):
    """Choose pairs on historical orders, then measure those same pairs on labeled final orders."""
    a, b = np.triu_indices(len(prior), 1)
    keep = prior[a, b] >= MIN_SUPPORT * n_prior
    a, b = a[keep], b[keep]
    names = aisles.set_index("aisle_id").aisle
    rows = pd.DataFrame({"aisle_a": names.loc[a].to_numpy(), "aisle_b": names.loc[b].to_numpy()})
    for phase, co, n in [("prior", prior, n_prior), ("next", target, n_target)]:
        joint = co[a, b]
        count_a, count_b = co[a, a], co[b, b]
        assert (joint <= np.minimum(count_a, count_b)).all()
        rows[f"{phase}_orders_ab"] = joint
        rows[f"{phase}_orders_a"] = count_a
        rows[f"{phase}_orders_b"] = count_b
        rows[f"{phase}_support"] = joint / n
        rows[f"{phase}_confidence_b_given_a"] = joint / count_a
        rows[f"{phase}_confidence_a_given_b"] = joint / count_b
        rows[f"{phase}_lift"] = joint.astype(float) * n / (count_a.astype(float) * count_b)
    return rows.sort_values(["prior_lift", "prior_orders_ab"], ascending=False).reset_index(drop=True)


def last_three_repeats(z, hist, target):
    """For each labeled basket, count SKUs purchased in its three preceding orders."""
    terminal = target.set_index("user_id").order_number
    prior = hist.join(terminal.rename("terminal_number"), on="user_id", how="inner")
    distance = prior.terminal_number - prior.order_number
    recent = prior.loc[distance.between(1, 3), ["order_id", "user_id"]]
    assert len(recent) == 3 * len(target) and recent.groupby("user_id").size().eq(3).all()
    pieces = []
    with z.open("order_products__prior.csv") as stream:
        for lines in pd.read_csv(stream, usecols=["order_id", "product_id"], chunksize=500_000):
            matched = lines.merge(recent, on="order_id")
            pieces.append(matched[["user_id", "product_id"]])
    catalog = pd.concat(pieces, ignore_index=True).drop_duplicates()
    with z.open("order_products__train.csv") as stream:
        final = pd.read_csv(stream).merge(target[["order_id", "user_id"]], on="order_id",
                                          validate="many_to_one")
    final = final.merge(catalog.assign(in_last_three=1), how="left",
                        on=["user_id", "product_id"], validate="one_to_one")
    hits = final.in_last_three.fillna(0).astype(int)
    assert hits.le(final.reordered).all()
    return hits.groupby(final.order_id).sum().rename("recent_repeats")


def main():
    OUT.mkdir(exist_ok=True)
    archive = ROOT / "data/instacart.zip"
    if not archive.is_file():
        raise SystemExit("Download the public archive with ./run.sh --download first.")
    with ZipFile(archive) as z, sqlite3.connect(":memory:") as db:
        def read(name):
            with z.open(name + ".csv") as f:
                return pd.read_csv(f)

        orders = read("orders")
        products = read("products").merge(read("departments"), on="department_id", validate="many_to_one")
        aisles = read("aisles")
        assert orders.order_id.is_unique and products.product_id.is_unique
        hist = orders.loc[orders.eval_set == "prior"]
        target = orders.loc[orders.eval_set == "train"]
        users = hist.groupby("user_id").agg(history_orders=("order_id", "size"), last_number=("order_number", "max"))
        assert users.history_orders.eq(users.last_number).all() and target.user_id.is_unique
        matrices = {}
        for phase, meta in [("prior", hist), ("train", target)]:
            with z.open(f"order_products__{phase}.csv") as stream:
                baskets, product_totals, matrices[phase] = summarize_lines(
                    stream, meta.order_id.to_numpy(), products, int(aisles.aisle_id.max()) + 1)
            if phase == "prior":
                assert baskets.loc[meta.order_number.to_numpy() == 1, "repeats"].sum() == 0
                baskets[["items", "repeats"]].to_sql("prior_baskets", db, index=False)
                product_totals[["department", "items", "repeats"]].to_sql("product_totals", db, index=False)
            else:
                cohort = meta.merge(baskets, on="order_id", validate="one_to_one").join(users, on="user_id")
                assert cohort.history_orders.ge(3).all()
                assert cohort.order_number.eq(cohort.history_orders + 1).all()
                cohort = cohort.join(last_three_repeats(z, hist, target), on="order_id", validate="one_to_one")
                assert cohort.recent_repeats.between(0, cohort.repeats).all()
                same_window = cohort.history_orders.eq(3)
                assert cohort.loc[same_window, "recent_repeats"].eq(cohort.loc[same_window, "repeats"]).all()
                cohort.rename(columns={"days_since_prior_order": "gap_days"})[
                    ["history_orders", "gap_days", "items", "repeats", "recent_repeats"]].to_sql("next_baskets", db, index=False)
        tables = {}
        for name in ["segments", "basket_sizes", "department_repeats"]:
            query = (ROOT / "sql" / f"{name}.sql").read_text()
            tables[name] = pd.read_sql_query(query, db)
        seg, sizes, depts = tables.values()
        seg.insert(1, "history_orders", SEGMENTS)
        sizes.insert(1, "items_per_basket", SIZES)
        assert seg.users.sum() == len(target) and seg.next_items.sum() == int(cohort["items"].sum())
        assert sizes.orders.sum() == len(hist) and sizes["items"].sum() == depts["items"].sum()
        assert sizes.repeats.sum() == depts.repeats.sum()
        contrasts = []
        for window, count in [("all", "repeats"), ("last_three", "recent_repeats")]:
            share = cohort[count] / cohort["items"]
            high = share[cohort.history_orders >= 21]
            low = share[cohort.history_orders <= 5]
            interval = ttest_ind(high, low, equal_var=False).confidence_interval()
            contrasts.append({"window": window, "high_minus_low": high.mean() - low.mean(),
                              "lower_95": interval.low, "upper_95": interval.high})
        tables["window_contrast"] = pd.DataFrame(contrasts)
        tables["aisle_pairs"] = pair_rules(matrices["prior"], matrices["train"], len(hist), len(target), aisles)
        for name, frame in tables.items():
            frame.to_csv(OUT / f"{name}.csv", index=False)
        summary = {"orders": len(orders), "users": len(users), "prior_orders": len(hist),
                   "prior_items": int(sizes["items"].sum()), "prior_repeats": int(sizes.repeats.sum()),
                   "labeled_next_orders": len(target), "next_items": int(seg.next_items.sum()),
                   "unlabeled_next_orders": int((orders.eval_set == "test").sum()),
                   "distinct_aisles": len(aisles), "min_pair_support": MIN_SUPPORT,
                   "eligible_pairs": len(tables["aisle_pairs"])}
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)



if __name__ == "__main__":
    main()
