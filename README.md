# 贷款审批预测与决策分析

一个可运行的 Python 项目，用于预测历史贷款审批标签，包含折内预处理、分层折外（OOF）验证、概率校准、阈值分析及严格的提交文件校验。

**任务边界：**`loan_status` 表示是否获批，不代表还款或违约结果。本项目不估计违约概率，也不直接制定真实贷款审批政策。

## 当前验证情况

本版本已使用完整 Kaggle 数据完成 5 折 OOF 训练、四模型对比、嵌套概率校准、正式提交生成及置换 SHAP 解释。

- 训练数据：58,645 行；测试数据：39,098 行；正类比例：14.24%。
- 对比模型：Logistic Regression、Random Forest、XGBoost、LightGBM。
- 按 OOF PR-AUC 选择 LightGBM；校准后 ROC-AUC **0.9568**、PR-AUC **0.8756**、F1 **0.8133**、Brier **0.03926**。
- 置换 SHAP 已在 30 条测试样本上运行；该小样本解释用于流程验证和探索，不代表稳定的全局因果结论。
- 项目所有者确认历史 Kaggle 公榜 ROC-AUC 为 **0.9582**。本仓库将其与本次 OOF 结果分开记录；当前未保存 Kaggle 成绩页面截图或提交记录。
- 完整结果见 `reports/full_boosting_v2/`，历史记录见 `HISTORY.md`。

## 仓库结构

```text
src/loan_risk/
  features.py              申请时点的无状态特征工程
  leakage.py               数据审计与训练校验
  modeling.py              折内管线与嵌套概率校准
  evaluation.py            评估指标与探索性阈值成本
  submission.py            字段结构、概率及 ID 校验
scripts/
  run_experiment.py        审计、OOF 对比、校准与模型保存
  predict_submission.py    校验后的测试集推理
  explain.py               完整管线的可选置换 SHAP 解释
data/sample/               虚构离线示例，非竞赛数据
tests/test_core.py          离线单元测试与集成测试
reports/                   验证记录与历史证据状态
HISTORY.md                 实验与文档更新历史
docs/                      原始说明、面试手册与安装说明
```

## 安装与测试

需要 Python 3.10 或以上版本；本地环境建议使用 Python 3.11。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境。已安装核心依赖时，也可运行 `PYTHONPATH=src python -m unittest discover -s tests -v` 执行测试。

## 离线流程验证

```bash
python scripts/run_experiment.py \
  --data data/sample/train.csv \
  --output artifacts/smoke \
  --folds 3 --inner-folds 2 --trees 20

python scripts/predict_submission.py \
  --test data/sample/test.csv \
  --sample-submission data/sample/sample_submission.csv \
  --model artifacts/smoke/model.joblib \
  --output artifacts/smoke/submission.csv
```

示例包含 **120 行虚构训练数据和 30 行测试数据**。所得分数仅用于验证流程，不能作为简历中的模型表现证据。每次实验均需使用空的输出目录。

## 竞赛数据

从 [Kaggle Playground Series S4E10](https://www.kaggle.com/competitions/playground-series-s4e10/data) 下载数据，并遵守其访问及许可条款：

```text
data/raw/train.csv
data/raw/test.csv
data/raw/sample_submission.csv
```

本次运行已核对：58,645 行训练数据、39,098 行测试数据以及 14.24% 的正类占比。原始数据、模型二进制文件、OOF 预测和提交文件均已由 Git 忽略。

## 完整实验

```bash
python scripts/run_experiment.py \
  --data data/raw/train.csv \
  --target loan_status \
  --output artifacts/full_boosting_v2 \
  --folds 5 --inner-folds 3 --trees 400 \
  --models logistic random_forest xgboost lightgbm
```

模型通过参数显式指定，安装可选依赖不会悄然改变实验。提升树依赖安装方式：

```bash
python -m pip install -e ".[boosting]"
python -m pip install -e ".[explain]"
```

输出包括 `leakage_report.json`、`metrics.json`、`oof_predictions.csv` 和 `model.joblib`。指标文件记录数据集 SHA-256 哈希、依赖版本、交叉验证设置、错误成本及模型选择结果。

### 完整 OOF 模型对比

| 模型 | ROC-AUC | PR-AUC | Recall | F1 | KS | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9053 | 0.7054 | 0.8230 | 0.6009 | 0.6792 | 0.11551 |
| Random Forest | 0.9358 | 0.8416 | 0.7176 | 0.8034 | 0.7326 | 0.04522 |
| XGBoost | 0.9551 | 0.8732 | 0.7234 | 0.8124 | 0.7737 | 0.03983 |
| LightGBM | **0.9568** | **0.8756** | **0.7272** | **0.8131** | **0.7818** | **0.03927** |
| 校准后 LightGBM | **0.9568** | **0.8756** | **0.7293** | **0.8133** | **0.7818** | **0.03926** |

提升树显著优于线性模型和随机森林。校准对排序指标影响很小，但进一步降低了 Brier Score。等 FP/FN 成本的探索性阈值为 **0.51**。

## 验证方案与数据泄漏控制

1. 审计目标值、缺失值、重复数据、同特征不同标签、目标复制字段以及疑似结果发生后才可获得的字段名。
2. 删除按名称识别的 ID 列；其他值完全唯一的列会被标记为人工复核对象，连续变量的唯一性本身不代表它就是 ID。
3. 遇到重复特征行、标签冲突、目标复制或疑似结果字段时停止训练，需先处理数据或采用合适的分组验证。
4. 构建无需学习参数的贷款收入比、年龄与利率交互项及年化利息代理变量。收入非正时，比例设为缺失值，避免产生无穷值。
5. 缺失值填补、独热编码、缩放及模型拟合均在**每个外层训练折内**完成。
6. 根据 OOF 平均精确率比较模型。选定模型后，在**每个外层折内**通过内层分层交叉验证进行 Sigmoid 校准，最后用全部训练数据重新拟合校准模型以供推理。

字段名检查只是启发式方法，不能证明数据在申请时点已经可用。`cb_person_default_on_file` 预期表示历史信息，使用前仍需核对来源定义。原有 `loan_percent_income` 与新建比例特征可能冗余，后续需通过消融实验判断。

**模型选择局限：**使用同一组 OOF 标签选择模型并优化阈值，会引入选择偏乐观的问题，因此这些结果属于开发阶段估计。最终泛化表现需要通过未参与选择的独立测试集，或完整的外层模型选择验证来确认。随机分折也不能衡量未来的数据漂移。

## 指标与阈值解释

| 指标 | 定义 |
|---|---|
| ROC-AUC | 跨阈值的排序能力 |
| PR-AUC | 采用 Average Precision，而非 PR 曲线梯形积分 |
| Recall / F1 | 对历史获批正类的识别表现，按 0.5 阈值报告 |
| KS | TPR 与 FPR 的最大差值 |
| Brier | 概率预测的均方误差 |
| 阈值曲线 | 在步长为 0.01 的网格上计算 FP/FN 成本，仅用于探索 |

`--fp-cost` 和 `--fn-cost` 默认均为 1。成本相同时选择最小阈值。优化阈值下的指标与固定 0.5 阈值下的指标分别保存，代码没有硬编码 0.59。

## 生成正式提交文件

```bash
python scripts/predict_submission.py \
  --test data/raw/test.csv \
  --sample-submission data/raw/sample_submission.csv \
  --model artifacts/full_boosting_v2/model.joblib \
  --output artifacts/full_boosting_v2/submission.csv
```

脚本会拒绝字段结构不匹配、ID 缺失或重复、样例 ID 顺序改变、行数不一致及概率非法的输入。只加载可信的模型文件：joblib/pickle 反序列化可能执行代码。

## 可选的模型解释与实验追踪

```bash
python -m pip install -e ".[explain]"
python scripts/explain.py \
  --data data/raw/test.csv --model artifacts/full_boosting_v2/model.joblib \
  --output artifacts/full_boosting_v2/shap_summary.png --rows 30
```

解释入口对完整校准管线使用置换 SHAP。类别变量仅为遮蔽操作进行编码，预测前会解码回原值。本次 30 条样本的 SHAP 排序中，影响较大的字段包括 `person_income`、`loan_int_rate`、`person_home_ownership`、`loan_grade` 和 `loan_intent`。该结果是小样本探索，不能解释为因果关系。

SHAP 图见 `reports/full_boosting_v2/shap_summary.png`。MLflow 集成已实现但本次未运行；如需启用，安装 `.[tracking]` 并在训练命令中添加 `--mlflow`。

## 后续工作与简历表述边界

当前可复现完整训练及提升树结果。Kaggle 公榜 0.9582 为项目所有者确认的历史成绩，待补充成绩页或提交记录后可升级为仓库内可独立核验的证据。本版本尚未实现 Optuna、SMOTE 对比、公平性评估及 FastAPI 服务，不应将此合成审批标签项目描述为已部署的信用风险或违约预测系统。

详见[附有证据状态说明的面试手册](docs/PROJECT_PORTFOLIO_GUIDE.md)和[部署说明](docs/DEPLOYMENT.md)。
