"""Render local measurements and highlight differences from the upstream report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"


def main():
    counts = json.loads((OUT / "sample.json").read_text())["counts"]
    m = pd.read_csv(OUT / "metrics.csv")
    cmp = pd.read_csv(OUT / "comparison.csv")
    cv = pd.read_json(OUT / "cross_validation.json")
    baskets = pd.read_csv(OUT / "test_baskets.csv")
    m["name"] = m.model + " (" + m.features.astype(str) + ")"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    intervals = pd.read_csv(OUT / "order_intervals.csv")
    axes[0, 0].bar(intervals.iloc[:, 0], intervals.orders / 1000, color="#32665e")
    axes[0, 0].set(xlabel="Days since previous order (30 includes longer gaps)",
                   ylabel="Orders (thousands)", title="Order intervals")
    sizes = pd.read_csv(OUT / "basket_sizes.csv").query("items <= 50")
    axes[0, 1].bar(sizes["items"], sizes.orders / 1000, color="#32665e")
    axes[0, 1].set(xlabel="Items per historical order (displayed up to 50)",
                   ylabel="Orders (thousands)", title="Basket sizes")
    for ax, metric, title in zip(axes[1], ["average_precision", "adaptive_repeat_f1"],
                                 ["Candidate average precision", "Adaptive basket F1"]):
        ax.barh(m.name, m[metric], color=["#86898d"] + ["#446591"] * 3 + ["#32665e"] * 3)
        ax.set_xlim(0, max(m[metric]) * 1.15)
        ax.set_title(title)
        ax.invert_yaxis()
        for i, value in enumerate(m[metric]):
            ax.text(value + .004, i, f"{value:.3f}", va="center", fontsize=8)
    fig.savefig(OUT / "overview.png", dpi=150)
    plt.close(fig)

    lines = ["# Instacart 本地复现结果", "",
             f"全量扫描 {counts['all_orders']:,} 笔订单、{counts['all_prior_lines']:,} 条历史商品明细。"
             f"固定种子 42 抽取 {counts['sampled_users']:,} 名用户，其中 {counts['labeled_users']:,} 人有下一单标签。",
             "",f"训练集 {counts['fit_users']:,} 人、{counts['fit_rows']:,} 个候选；"
             f"测试集 {counts['test_users']:,} 人、{counts['test_rows']:,} 个候选，"
             f"命中下一单复购标签的候选共 {counts['test_positives']:,} 个。", "",
             "![订单分布与本地模型对比](overview.png)", "",
             "| 模型（特征数） | ROC-AUC | AP | 自适应 F1 | F1@5 | 复购 Recall@10 | 整篮 Recall@10 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in m.itertuples():
        lines.append(f"| {r.name} | {r.roc_auc:.4f} | {r.average_precision:.4f} | "
                     f"{r.adaptive_repeat_f1:.4f} | {r.repeat_f1_5:.4f} | "
                     f"{r.repeat_recall10:.4f} | {r.basket_recall10:.4f} |")
    metric = "adaptive_repeat_f1"
    match = cmp[(cmp.model == "LightGBM") & (cmp.stage == "pruned") & (cmp.metric == metric)].iloc[0]
    coverage = (baskets.repeat_items / baskets.all_items).mean()
    empty = int((baskets.repeat_items == 0).sum())
    lines += ["", f"剪枝后 LightGBM 的自适应 F1 为 {match.local:.4f}，原 Notebook 报告 {match.upstream:.4f}，"
              f"差值 {match.difference:+.4f}。其余逐项差值见 [原结果对照](comparison.csv)。",
              "", f"历史购买候选对整篮商品的平均覆盖率为 {coverage:.2%}。"
              f"测试集中有 {empty} 笔订单全部为首次购买商品，复购 Recall 按原口径记为 0。",
              "", "## 按用户分组的交叉验证", ""]
    for name, group in cv.groupby("model"):
        best = group.loc[group.mean_ap.idxmax()]
        folds = "、".join(f"{v:.4f}" for v in best.fold_ap)
        lines.append(f"- {name} 三折 AP 分别为 {folds}，平均 {best.mean_ap:.4f}。")
    pred = pd.read_csv(OUT / "case_top10.csv")
    lines += ["", "## 一个测试用户的下一单", "",
              f"用户 {pred.user_id.iloc[0]} 的 LightGBM 全特征版前 {len(pred)} 个推荐里，"
              f"有 {pred.label.sum()} 个出现在下一单中。前五项如下。", "",
              "| 商品 | 预测分数 | 实际复购 |", "|---|---:|---|"]
    for r in pred.head().itertuples():
        lines.append(f"| {r.product_name} | {r.LightGBM_full:.3f} | {'是' if r.label else '否'} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
