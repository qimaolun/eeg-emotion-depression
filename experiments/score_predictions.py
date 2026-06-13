"""
评分脚本 — 读取预测Excel，计算各模型准确率
用法: python score_predictions.py
输入: results/v5_test_predictions.xlsx
输出: 终端打印评分表
"""
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import sys

XLSX = "/kaggle/working/eeg_emotion/results/v5_test_predictions.xlsx"
if len(sys.argv) > 1:
    XLSX = sys.argv[1]

print("=" * 70)
print("评分脚本 — 测试集预测结果评估")
print(f"文件: {XLSX}")
print("=" * 70)

df = pd.read_excel(XLSX)
true = df['true_label'].values
n = len(true)
n_hc = (true == 0).sum()
n_dep = (true == 1).sum()
print(f"\n样本: {n} (HC={n_hc}, DEP={n_dep})")

# 找所有预测列
pred_cols = [c for c in df.columns if c.endswith('_pred') and c != 'true_label']

print(f"\n{'模型':30s} | {'准确率':>8s} | {'HC正确':>6s} | {'DEP正确':>7s} | {'详细'}")
print("-" * 70)

results = []
for col in pred_cols:
    pred = df[col].values
    acc = accuracy_score(true, pred)

    # 按类别统计
    hc_mask = true == 0
    dep_mask = true == 1
    hc_acc = accuracy_score(true[hc_mask], pred[hc_mask]) if hc_mask.sum() > 0 else 0
    dep_acc = accuracy_score(true[dep_mask], pred[dep_mask]) if dep_mask.sum() > 0 else 0

    results.append({'model': col, 'acc': acc, 'hc_acc': hc_acc, 'dep_acc': dep_acc})

    print(f"{col:30s} | {acc:7.2%} | {hc_acc:5.2%} | {dep_acc:6.2%} |")

results.sort(key=lambda x: x['acc'], reverse=True)

print(f"\n{'='*70}")
print("排名")
print(f"{'='*70}")
for rank, r in enumerate(results):
    star = " ⭐" if rank == 0 else ""
    print(f"  {rank+1}. {r['model']:30s}: {r['acc']:.2%}{star}")

# 最佳模型详细报告
best = results[0]
print(f"\n{'='*70}")
print(f"最佳模型: {best['model']} ({best['acc']:.2%})")
print(f"{'='*70}")
best_pred = df[best['model']].values
print(classification_report(true, best_pred, target_names=['HC(0)', 'DEP(1)']))
print("混淆矩阵:")
print(confusion_matrix(true, best_pred))

# 保存评分结果
import json
with open("/kaggle/working/eeg_emotion/results/v5_test_scores.json", 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n✅ 评分保存到 results/v5_test_scores.json")
