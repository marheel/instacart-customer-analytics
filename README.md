# Instacart 购物篮分析与下一单商品预测

一位顾客下一单会买回哪些商品？这个项目用 Instacart 的真实订单回答三个相关问题：顾客如何补货、能否提前找回下一单里的商品，以及如何验证一个“最近买过”入口能否带来更多下单用户。

| 模块 | 方法与产物 |
|---|---|
| 用户与购物篮 | Python 分块处理订单明细，SQLite 汇总复购，按用户比较历史窗口，并在末单复核品类共购。[分析报告与图表](results/report.md) · [SQL](sql/) |
| 商品预测 | 构建用户–商品候选，比较历史频率、逻辑回归、LightGBM 和 XGBoost，完成按用户划分的训练、交叉验证和特征剪枝。[模型说明](experiments/prediction/README.md) · [训练代码](experiments/prediction/train.py) |
| 离线评估 | 在同一批留出用户上比较 AP、F1 和前十召回，提供逐候选分数与独立验证脚本。[结果报告](experiments/prediction/results/report.md) · [完整指标](experiments/prediction/results/metrics.csv) · [指标校验](experiments/prediction/validate.py) |
| 产品实验 | 为“最近买过”入口设计用户级随机对照实验，定义七天下单率、护栏、样本量和上线标准。当前为待实施方案。[A/B 实验设计](experiments/ab-test.md) |

## 数据与评估范围

原始数据包含 206,209 名用户、3,421,083 笔订单。3,214,874 笔历史订单提供购买明细，131,209 笔末单可用来验证复购与共购，另有 75,000 笔末单只有订单头。预测实验固定抽取 5% 用户，在有末单标签的用户中分出 5,263 人训练和 1,316 人测试。每人以前买过的商品构成候选，下一单再次出现记为正例。[数据来源](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis) · [抽样与特征构建](experiments/prediction/prepare.py)

## 预测与购物篮结果

若页面只能展示 10 件商品，XGBoost 找回了用户实际复购商品的 53.97%，比按历史购买频率排序高 7.48 个百分点。把首次购买的商品也计入分母后，对整个下一单购物篮的召回为 35.93%。两种召回均先逐用户计算再取平均；AP 在全部 85,890 个留出候选上计算。

| 方法 | 平均精度 AP | 复购 Recall@10 | 整篮 Recall@10 |
|---|---:|---:|---:|
| 历史购买频率 | 0.3145 | 46.49% | 31.19% |
| 逻辑回归 | 0.3991 | 53.11% | 35.32% |
| LightGBM | 0.4153 | 53.71% | 35.78% |
| XGBoost | 0.4136 | 53.97% | 35.93% |

表中三个学习模型均使用 55 项特征。LightGBM 的 AP 最高，XGBoost 的前十召回最高，两者的复购 Recall@10 相差 0.26 个百分点。[全特征与剪枝对比](experiments/prediction/results/report.md) · [三折验证](experiments/prediction/results/cross_validation.json)

![购买间隔、篮子大小与模型表现](experiments/prediction/results/overview.png)

在全量有标签用户中，历史下单 3–5 次与至少 21 次两组的末单复购商品占比相差 **30.36 个百分点**；把已购范围统一为最近三单，差距缩小至 **6.11 个百分点**。历史长度会影响对补货习惯的判断。品类之间也存在稳定搭配：意面酱与干意面的共购提升度在历史订单中为 4.44，在末单中为 4.54。[分层结果](results/segments.csv) · [共购明细](results/aisle_pairs.csv)

## 从下载到复现

在仓库根目录运行。实测环境为 macOS arm64、Python 3.14.7。完整流程的依赖版本见[模型与分析依赖](experiments/prediction/requirements.txt)，仅运行购物篮分析所需版本见[分析依赖](requirements.txt)。脚本默认读取项目虚拟环境，也可通过 PYTHON_BIN 指定已配置解释器的绝对路径。SQLite 随 Python 提供，下载使用 curl。

~~~sh
./run.sh --download
./run.sh --all
~~~

第一条命令取得并校验原始数据包，已有数据时复用本地副本。第二条命令依次运行订单分析、生成分析报告、构造模型特征、训练、评估并生成模型报告。

| 单独运行 | 命令 |
|---|---|
| 用户与购物篮分析 | `./run.sh` |
| 训练及评估预测模型 | `./experiments/prediction/run.sh` |
| 直接用仓库中的预测结果核验指标 | `./experiments/prediction/run.sh --verify` |
| 重跑完整超参数网格 | `./experiments/prediction/run.sh --grid-search` |

[数据下载脚本](download.py) · [订单分析](analyze.py) · [图表生成](render.py) · [模型特征](experiments/prediction/features.py) · [逐候选预测文件](experiments/prediction/results/predictions.parquet)

## 来源与复现说明

预测部分改编自 Xin Cai 的 Instacart 开源项目。仓库收录固定版本的原始 Notebook、报告和 MIT 许可，并提供命令行实现、频率基准、整篮召回及逐项复核。用户分层、双窗口复购比较、品类共购复核和 A/B 设计见上方各模块。[原始 Notebook](upstream/instacart_analysis.ipynb) · [原始报告 PDF](upstream/instacart_report.pdf) · [上游 README](upstream/README.md) · [许可](upstream/LICENSE) · [来源版本](https://github.com/xcai2/Instacart-Market-Basket-Analysis/tree/3f8fe16d90ba02fa86a9fdcbbfb57d09313e8e13)
