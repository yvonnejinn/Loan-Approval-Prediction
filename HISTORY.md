# 更新历史

## 2026-09-06 — 完整 Kaggle 提升树实验

- 使用 Kaggle Playground S4E10 完整训练集（58,645 行）与测试集（39,098 行）。
- 将外层分层 OOF 从早期 3 折基线升级为 5 折，内层 3 折用于 Sigmoid 校准。
- 在相同数据、特征和 folds 下比较 Logistic Regression、Random Forest、XGBoost 与 LightGBM。
- LightGBM 获得最佳 OOF PR-AUC 0.8756；校准后 ROC-AUC 0.9568、F1 0.8133、Brier 0.03926。
- 生成并校验 39,098 行 Kaggle 提交文件。
- 对完整校准管线运行 30 条测试样本的置换 SHAP，并保存解释图。
- 训练脚本增加 XGBoost/LightGBM 版本记录。
- 记录项目所有者确认的历史 Kaggle 公榜 ROC-AUC 0.9582；该成绩与本次 OOF 指标分开呈现。

## 2026-09-05 — 随机森林基线

- 完成数据泄漏审计、申请时点特征工程和分层 OOF 验证。
- 对比 Logistic Regression 与 Random Forest。
- 建立概率校准、阈值分析、模型持久化及提交文件校验流程。

