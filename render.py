"""Draw portfolio figures and write the report from the aggregated CSV tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
TEAL, BLUE, GOLD = "#12685f", "#385a85", "#bb762c"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 11, "axes.titleweight": "bold", "axes.titlepad": 12,
                     "axes.axisbelow": True, "axes.edgecolor": "#adb9bb"})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    seg = pd.read_csv(OUT / "segments.csv")
    dep = pd.read_csv(OUT / "department_repeats.csv")
    sizes = pd.read_csv(OUT / "basket_sizes.csv")
    pairs = pd.read_csv(OUT / "aisle_pairs.csv")
    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    labels = [f"{r.history_orders}\n(n={r.users:,})" for r in seg.itertuples()]
    pos = np.arange(len(seg))
    for shift, col, legend, color in [(-.19, "mean_user_repeat_share", "Entire history", TEAL),
                                       (.19, "last_three_repeat_share", "Last 3 orders", BLUE)]:
        bars = ax.bar(pos + shift, seg[col], width=.36, color=color, label=legend)
        ax.bar_label(bars, labels=[f"{x:.1%}" for x in seg[col]], padding=3, fontsize=9)
    ax.set_xticks(pos, labels)
    ax.legend(loc="upper left", ncols=2)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(ylim=(0, 1), xlabel="Number of historical orders per customer",
           ylabel="Mean repeat-item share", title="Repeat purchases in the next basket")
    ax.grid(axis="y", alpha=.16)
    save(fig, "segments.png")

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for ax, column, title, color in zip(axs, ["item_share", "repeat_share"],
                                        ["Share of historical items", "Repeat share within department"],
                                        [BLUE, TEAL]):
        top = dep.head(7).iloc[::-1]
        bars = ax.barh(top.department, top[column], color=color)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in top[column]], padding=4, fontsize=9)
        ax.set_xlim(0, max(top[column])*1.23)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, fontsize=12)
    save(fig, "departments.png")

    fig, ax = plt.subplots(figsize=(9.6, 4.1), layout="constrained")
    top = pairs.head(5).iloc[::-1]
    y = np.arange(len(top))
    ax.hlines(y, top.prior_lift, top.next_lift, color="#839090", lw=2)
    ax.scatter(top.prior_lift, y, label="Historical orders", color=TEAL, s=64, zorder=3)
    ax.scatter(top.next_lift, y, label="Labeled next orders", color=GOLD, marker="D", s=45, zorder=3)
    ax.axvline(1, color="#889493", ls="--", lw=1)
    ax.set_yticks(y, top.aisle_a + "  +  " + top.aisle_b)
    ax.set(xlim=(.8, max(top.next_lift.max(), top.prior_lift.max())+.35),
           ylim=(-.65, len(y)-.35), xlabel="Lift (1 = independent occurrence)",
           title="Top aisle pairs with at least 1% historical support")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "pairs.png")

    low, high = seg.iloc[0], seg.iloc[-1]
    contrast = pd.read_csv(OUT / "window_contrast.csv").set_index("window") * 100
    first = pairs.iloc[0]
    report = [
        "# Instacart 用户分层、复购与购物篮分析", "",
        "## 谁的下一单更偏向补货？", "",
        f"共观察 {summary['labeled_next_orders']:,} 名有末单明细的用户，每人贡献一笔末单。按末单之前的历史订单数分层，分别计算每人末单中曾买过的商品占比，再在层内取平均。", "",
        "| 历史订单数 | 用户数 | 末单平均商品数 | 末单复购商品平均占比 | 整篮均为复购的用户占比 |",
        "|---|---:|---:|---:|---:|"]
    for row in seg.itertuples():
        report.append(f"| {row.history_orders} | {row.users:,} | {row.mean_basket_size:.2f} | {row.mean_user_repeat_share:.2%} | {row.all_repeat_basket_share:.2%} |")
    report += ["", f"两端人群相差 {(high.mean_user_repeat_share-low.mean_user_repeat_share)*100:.2f} 个百分点。历史订单更多也意味着有更多机会买过不同商品，分层差异同时受到观察长度和购物习惯的影响。", "",
               f"统一观察最近 3 笔订单后，最低、最高组的占比分别为 {low.last_three_repeat_share:.2%} 和 {high.last_three_repeat_share:.2%}，相差 {contrast.loc['last_three', 'high_minus_low']:.2f} 个百分点。按用户计算的 Welch 均值差 95% 置信区间为 [{contrast.loc['last_three', 'lower_95']:.2f}, {contrast.loc['last_three', 'upper_95']:.2f}] 个百分点。两种口径使用同一批用户和同一笔末单，区别是此前买过的商品按多长的订单历史定义。该比较未控制每篮商品数和日历时长。", "",
               "![各用户层的下一单复购商品占比](segments.png)", "", "## 哪些部门贡献大量复购明细？", "",
               f"在 {summary['prior_items']:,} 条历史商品明细中，{summary['prior_repeats']:,} 条标为复购，整体占比 {summary['prior_repeats']/summary['prior_items']:.2%}。果蔬和乳品蛋类合计占明细的 {dep.head(2).item_share.sum():.2%}，两部门内部的复购占比分别为 {dep.iloc[0].repeat_share:.2%} 和 {dep.iloc[1].repeat_share:.2%}。这些占比按商品行数计量。", "",
               "![七个主要部门的明细占比和复购占比](departments.png)", "", "## 小购物篮里装的是什么？", "",
               "| 每篮商品数 | 历史订单数 | 占历史订单 | 每篮平均复购商品占比 | 整篮均为复购的订单占比 |", "|---|---:|---:|---:|---:|"]
    for r in sizes.itertuples():
        report.append(f"| {r.items_per_basket} | {r.orders:,} | {r.orders/summary['prior_orders']:.2%} | {r.mean_basket_repeat_share:.2%} | {r.all_repeat_orders/r.orders:.2%} |")
    report += ["", "## 哪些品类经常同单出现？", "",
               f"按订单对细分类目（aisle）去重。在 {summary['prior_orders']:,} 笔历史订单里，保留共同出现比例至少 1% 的 {len(pairs)} 个组合，按历史提升度排序。选定组合后，在有明细的下一单中独立计数；两批订单可以来自同一用户。", "",
               f"历史排名第一的是 **{first.aisle_a} × {first.aisle_b}**。两者同现于 {int(first.prior_orders_ab):,} 笔历史订单，支持度 {first.prior_support:.2%}。含意面酱的订单中，{first.prior_confidence_b_given_a:.2%} 同时含干意面，相比所有订单中干意面的出现概率，提升度为 {first.prior_lift:.2f}。在末单中，两者同现 {int(first.next_orders_ab):,} 次，提升度为 {first.next_lift:.2f}。", "",
               "![历史提升度最高的五组品类及末单复核](pairs.png)", "",
               "## 可以怎样验证运营假设？", "",
               "- 补货入口可优先在历史订单较多的人群内试验。按用户随机分组，以每位参与用户的下单率为主指标，同时观察首次购买商品数，检查是否挤占新品探索。",
               "- 意面酱与干意面可作为搭配陈列的候选。在含意面酱的购物场景内比较有无搭配位，以干意面加购率和最终同单购买率评价效果。现有数据反映自然共购，陈列带来的增量需要实验测量。", ""]
    (OUT / "report.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
