# Instacart 下一单复购商品预测

根据某位用户的历史订单，为其买过的商品打分，预测哪些会再次出现在下一单中。上游项目为 [xcai2/Instacart-Market-Basket-Analysis](https://github.com/xcai2/Instacart-Market-Basket-Analysis/tree/3f8fe16d90ba02fa86a9fdcbbfb57d09313e8e13)，原 Notebook 和项目报告可从该提交获取，上游 MIT 许可随代码保存在 `upstream/LICENSE`。本仓库将 Notebook 的训练逻辑改编为命令行流程，补充了历史频次 Top-10 对照、整篮召回率和逐候选预测复核。数据来自[原项目指定的 Kaggle 数据集](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis)。

[本地实验结果与图表](results/report.md) · [逐项对照上游](results/comparison.csv) · [完整指标](results/metrics.csv)

## 运行

本项目已经在 macOS arm64、Python 3.14.7 上运行。下载数据需要 curl。在仓库根目录运行，数据默认保存到 `data/instacart.zip`。已有完整数据包时可直接开始训练。

1. 已配置本项目的机器可以直接使用下方入口。新机器请准备独立虚拟环境，在该环境中按 `requirements.txt` 安装列出的版本。使用项目根目录下的 `.venv` 或通过 `PYTHON_BIN` 指定虚拟环境解释器的绝对路径。
2. 运行 `./run.sh --download` 下载数据并校验 CRC。
3. 运行 `./run.sh` 生成特征、训练模型、生成预测、复核指标并导出结果报告。
4. 训练完成后，可以运行 `./run.sh --verify` 单独复核已有预测。

原始数据、逐候选预测和用户级明细在运行时生成。本仓库提交汇总结果供对照。训练脚本保存评估结果与预测分数，拟合后的模型对象仅在运行期间保留。

默认使用上游公布的三组最佳参数，分别进行三折按用户分组的验证，再训练完整特征模型和剪枝模型。复现原始调参过程时使用以下入口。完整搜索包含逻辑回归 12 组、LightGBM 和 XGBoost 各 32 组，共 228 次折内拟合。两种运行方式写入同一结果目录。

```sh
./run.sh --grid-search
```

运行顺序为 `prepare.py` → `train.py` → `validate.py` → `report.py`。依赖版本随实测结果记录在 [versions.json](results/versions.json)。数据归档的 SHA-256 与各阶段样本规模记录在 [sample.json](results/sample.json)。

## 数据与特征

1. 先扫描全量订单和商品明细，统计购买间隔、购物篮大小、热门商品和部门分布。然后按原 Notebook 的顺序、随机种子 42 和 5% 比例抽用户，保留完整购买历史。
2. 使用具有已知末单明细的用户作为有标签样本。候选是此人此前买过的全部商品。候选商品出现在末单记为 1。通过末单的 `reordered` 字段逐用户核对正样本数。
3. `features.py` 保留了原 Notebook 的特征计算，包括最近三单、距上次购买的天数、购买频率、用户品类偏好和商品复购率。全局商品与品类统计使用抽样用户的历史明细，包括测试用户的历史。目标订单距上次下单的天数是已知上下文，适用于用户正在下单时的预测。
4. 有标签用户按 80/20 切分。训练用户内部做三折 GroupKFold，以平均精确率（AP）评价参数。频次基准按该用户历史订单中出现该商品的比例排序。树模型依据训练所得的特征重要性共同筛选特征，再重新训练三种模型。上游的增益占比阈值和保护特征见 `train.py`。

## 指标如何解释

- ROC-AUC 和 AP 对所有测试候选对计算。上游表中标为 PR-AUC 的指标，实际调用的是 `average_precision_score`。
- F1@5 和复购 Recall@10 以历史买过、且本次再次购买的商品为正例，先逐用户计算再取平均。没有复购商品的用户按 0 计。候选不足 K 件时取全部候选。
- 整篮 Recall@10 将首次购买的商品也计入分母。它可以衡量只召回复购商品时，对真实购物篮的覆盖情况。
- 自适应 F1 沿用原 Notebook 的近似规则。按预测分数排序，在候选长度范围内选取估计 F1 最大的篮子，再用实际标签计算用户级 F1。测试标签只参与最终评分。
- 两种特征规模、三种模型都在同一测试用户集合上报告，适用于离线复现。该实验没有线上业务收益数据。

## 检查结果

`validate.py` 核对抽样、训练和测试样本数与上游的一致性，并从保存的候选预测独立重算 AP、ROC-AUC 和两种 Recall@10。`results/comparison.csv` 给出本地与上游打印结果的逐项数值差。结果目录还包含分组验证分数、特征重要性、完整测试预测和一个测试用户的前十项推荐。
