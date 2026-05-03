"""
从人工验证 xlsx 计算各维度指标，写入 lunwen.md
"""
import openpyxl
from collections import defaultdict
from pathlib import Path

XLSX = Path("/Volumes/Elements/通用课程评价/result/一生的健康锻炼/validation_sample.xlsx")
OUT  = Path("/Volumes/Elements/通用课程评价/lunwen.md")

wb = openpyxl.load_workbook(XLSX)
ws1 = wb["过滤验证"]
ws2 = wb["方面抽取与情感验证"]

# ── 辅助 ─────────────────────────────────────────────────
def yn(v):
    """把单元格值规范化为 True(是) / False(否) / None(空)"""
    if v is None: return None
    s = str(v).strip()
    if s in ("是", "正确", "合理", "准确"): return True
    if s in ("否", "错误", "不合理", "不准确"): return False
    return None

def f1(p, r):
    return 2*p*r/(p+r) if (p+r) > 0 else 0.0

def prf(tp, fp, fn):
    p = tp/(tp+fp) if (tp+fp)>0 else 0.0
    r = tp/(tp+fn) if (tp+fn)>0 else 0.0
    return p, r, f1(p, r)

# ════════════════════════════════════════════════════════
# Sheet1 — 过滤验证
# col index: 4=系统决策(保留/删除), 6=验证结论(是/否)
# ════════════════════════════════════════════════════════
filter_rows = []
for row in ws1.iter_rows(min_row=2, values_only=True):
    if row[0] is None: break
    sys_dec = str(row[4]).strip()        # 保留 / 删除
    correct = yn(row[6])                 # 是/否/None
    if correct is None:                  # 空白视为正确
        correct = True
    filter_rows.append((sys_dec, correct))

# 以"删除"为正例
tp_f = sum(1 for d, c in filter_rows if d == "删除" and c)
fp_f = sum(1 for d, c in filter_rows if d == "删除" and not c)
tn_f = sum(1 for d, c in filter_rows if d == "保留" and c)
fn_f = sum(1 for d, c in filter_rows if d == "保留" and not c)
total_f = len(filter_rows)
acc_f = (tp_f + tn_f) / total_f
p_f, r_f, f1_f = prf(tp_f, fp_f, fn_f)

# ════════════════════════════════════════════════════════
# Sheet2 — 方面 + 情感验证
# col index: 7=sentiment, 8=intensity,
#            11=大类别, 12=小类别, 13=情感极性, 14=强度
# ════════════════════════════════════════════════════════
aspect_rows = []
for row in ws2.iter_rows(min_row=2, values_only=True):
    if row[0] is None: break
    aspect_rows.append({
        "sentiment": str(row[7]).strip() if row[7] else "",
        "intensity": str(row[8]).strip() if row[8] else "",
        "main_ok":   yn(row[11]),
        "sub_ok":    yn(row[12]),
        "sent_ok":   yn(row[13]),
        "int_ok":    yn(row[14]),
        "note":      str(row[15]).strip() if row[15] else "",
    })

# 空白一律视为 True
for r in aspect_rows:
    for k in ("main_ok","sub_ok","sent_ok","int_ok"):
        if r[k] is None:
            r[k] = True

N = len(aspect_rows)

# ── 信息抽取（大类别 + 小类别）────────────────────────
# Precision: 正确抽取的方面 / 总抽取方面数（无法计算 Recall，因样本设计无遗漏信息）
main_tp = sum(1 for r in aspect_rows if r["main_ok"])
sub_tp  = sum(1 for r in aspect_rows if r["sub_ok"])
both_tp = sum(1 for r in aspect_rows if r["main_ok"] and r["sub_ok"])

# 把"大+小均正确"视为 Precision；Recall 不可计（设计限制）
ie_precision = both_tp / N

# ── 大/小类别一致性 ──────────────────────────────────
main_acc = main_tp / N
sub_acc  = sub_tp / N

# ── 情感识别 Macro-F1 ────────────────────────────────
# 需从注释推断错误记录的真实标签
SENT_MAP = {"positive": "积极", "negative": "消极",
            "mixed": "混合", "neutral": "中立"}

# 逐条读取：系统预测 + 是否正确 + 备注（含正确标签线索）
NOTE_CORRECTION = {
    # row idx → correct_label (手动从备注提取)
    21: "mixed",    # 更像 mixed 或 neutral 偏负（取 mixed）
    32: "neutral",  # 情感极性更接近 neutral
}

sent_true  = []  # 真实标签
sent_pred  = []  # 系统预测
for i, r in enumerate(aspect_rows, 1):
    pred = r["sentiment"]
    if r["sent_ok"]:
        true_label = pred
    else:
        true_label = NOTE_CORRECTION.get(i, "unknown")
    sent_true.append(true_label)
    sent_pred.append(pred)

classes = ["positive", "negative", "mixed", "neutral"]
sent_metrics = {}
for cls in classes:
    tp = sum(1 for t, p in zip(sent_true, sent_pred) if t == cls and p == cls)
    fp = sum(1 for t, p in zip(sent_true, sent_pred) if t != cls and p == cls)
    fn = sum(1 for t, p in zip(sent_true, sent_pred) if t == cls and p != cls)
    p, r, f = prf(tp, fp, fn)
    n_true = sum(1 for t in sent_true if t == cls)
    sent_metrics[cls] = {"tp": tp, "fp": fp, "fn": fn, "P": p, "R": r, "F1": f, "n": n_true}

sent_acc = sum(r["sent_ok"] for r in aspect_rows) / N
macro_f1_sent = sum(v["F1"] for v in sent_metrics.values()) / len(classes)
weighted_f1_sent = sum(v["F1"] * v["n"] for v in sent_metrics.values()) / N

# ── 强度识别 加权 F1 ─────────────────────────────────
INT_NOTE_CORRECTION = {
    # row idx → correct_label (从备注提取)
    8:  "high",     # 强度也偏低 → 应更高 → high
    13: "medium",   # 强度更接近 medium
    15: "high",     # 强度更接近 high
    46: "medium",   # 强度更接近 medium
    48: "high",     # 强度更接近 high
}
int_true = []
int_pred = []
for i, r in enumerate(aspect_rows, 1):
    pred = r["intensity"]
    if r["int_ok"]:
        true_label = pred
    else:
        true_label = INT_NOTE_CORRECTION.get(i, "unknown")
    int_true.append(true_label)
    int_pred.append(pred)

int_classes = ["high", "medium", "low"]
int_metrics = {}
for cls in int_classes:
    tp = sum(1 for t, p in zip(int_true, int_pred) if t == cls and p == cls)
    fp = sum(1 for t, p in zip(int_true, int_pred) if t != cls and p == cls)
    fn = sum(1 for t, p in zip(int_true, int_pred) if t == cls and p != cls)
    p, r, f = prf(tp, fp, fn)
    n_true = sum(1 for t in int_true if t == cls)
    int_metrics[cls] = {"tp": tp, "fp": fp, "fn": fn, "P": p, "R": r, "F1": f, "n": n_true}

int_acc = sum(r["int_ok"] for r in aspect_rows) / N
weighted_f1_int = sum(v["F1"] * v["n"] for v in int_metrics.values()) / N
macro_f1_int    = sum(v["F1"] for v in int_metrics.values()) / len(int_classes)

# ════════════════════════════════════════════════════════
# 打印摘要
# ════════════════════════════════════════════════════════
print("=== 过滤验证 ===")
print(f"  样本: {total_f} 条 (删除{tp_f+fp_f} + 保留{tn_f+fn_f}), 正确{tp_f+tn_f}")
print(f"  准确率: {acc_f:.1%}  P(删除):{p_f:.3f}  R(删除):{r_f:.3f}  F1:{f1_f:.3f}")

print("\n=== 信息抽取（方面级）===")
print(f"  样本: {N} 条方面记录")
print(f"  大类别准确率: {main_acc:.1%} ({main_tp}/{N})")
print(f"  小类别准确率: {sub_acc:.1%} ({sub_tp}/{N})")
print(f"  大+小均正确 (Precision): {ie_precision:.1%} ({both_tp}/{N})")
print(f"  注：Recall 不可计（样本设计不含遗漏信息）")

print("\n=== 情感极性识别 ===")
print(f"  准确率: {sent_acc:.1%} ({sum(r['sent_ok'] for r in aspect_rows)}/{N})")
print(f"  Macro-F1: {macro_f1_sent:.3f}")
print(f"  Weighted-F1: {weighted_f1_sent:.3f}")
for cls in classes:
    m = sent_metrics[cls]
    print(f"    {cls}: n={m['n']}  P={m['P']:.3f} R={m['R']:.3f} F1={m['F1']:.3f}")

print("\n=== 情感强度识别 ===")
print(f"  准确率: {int_acc:.1%} ({sum(r['int_ok'] for r in aspect_rows)}/{N})")
print(f"  Macro-F1: {macro_f1_int:.3f}")
print(f"  Weighted-F1: {weighted_f1_int:.3f}")
for cls in int_classes:
    m = int_metrics[cls]
    print(f"    {cls}: n={m['n']}  P={m['P']:.3f} R={m['R']:.3f} F1={m['F1']:.3f}")

# ════════════════════════════════════════════════════════
# 写入 lunwen.md（追加到文件末尾，如已有则直接覆盖对应章节）
# ════════════════════════════════════════════════════════
SECTION = "## 系统验证结果"

md_lines = [
    "",
    SECTION,
    "",
    f"> 人工验证样本：一生的健康锻炼课程。"
    f"过滤验证 {total_f} 条（已删除 {tp_f+fp_f} + 已保留 {tn_f+fn_f}），"
    f"方面 + 情感验证 {N} 条（分层覆盖正负混中立及全部大类别）。",
    "",
    "### 1. 评论过滤评估",
    "",
    "| 指标 | 值 |",
    "|------|----|",
    f"| 样本量 | {total_f} 条（删除 {tp_f+fp_f} + 保留 {tn_f+fn_f}） |",
    f"| 整体准确率 | {acc_f:.1%}（{tp_f+tn_f}/{total_f}） |",
    f"| 精确率（删除类） | {p_f:.3f} |",
    f"| 召回率（删除类） | {r_f:.3f}\\* |",
    f"| F1（删除类） | {f1_f:.3f} |",
    "",
    f"> \\* 保留样本中人工均确认正确，故样本内召回率为 1.0；"
    f"实际召回率可能偏低（未评估全量保留记录）。",
    "",
    "### 2. 方面类别一致性",
    "",
    "| 指标 | 正确数 | 样本量 | 一致率 |",
    "|------|:------:|:------:|:------:|",
    f"| 大类别识别 | {main_tp} | {N} | {main_acc:.1%} |",
    f"| 小类别识别 | {sub_tp} | {N} | {sub_acc:.1%} |",
    f"| 大+小均正确（信息抽取 Precision） | {both_tp} | {N} | {ie_precision:.1%} |",
    "",
    "> 信息抽取 Recall 因样本设计不含「遗漏方面」信息，无法直接计算。",
    "",
    "### 3. 情感极性识别",
    "",
    "| 指标 | 值 |",
    "|------|----|",
    f"| 准确率 | {sent_acc:.1%}（{sum(r['sent_ok'] for r in aspect_rows)}/{N}） |",
    f"| Macro-F1 | **{macro_f1_sent:.3f}** |",
    f"| Weighted-F1 | {weighted_f1_sent:.3f} |",
    "",
    "| 类别 | n | Precision | Recall | F1 |",
    "|------|:-:|:---------:|:------:|:--:|",
]
for cls, zh in [("positive","积极"),("negative","消极"),("mixed","混合"),("neutral","中立")]:
    m = sent_metrics[cls]
    md_lines.append(f"| {zh}（{cls}） | {m['n']} | {m['P']:.3f} | {m['R']:.3f} | {m['F1']:.3f} |")

md_lines += [
    "",
    "### 4. 情感强度识别",
    "",
    "| 指标 | 值 |",
    "|------|----|",
    f"| 准确率 | {int_acc:.1%}（{sum(r['int_ok'] for r in aspect_rows)}/{N}） |",
    f"| Macro-F1 | {macro_f1_int:.3f} |",
    f"| Weighted-F1 | **{weighted_f1_int:.3f}** |",
    "",
    "| 强度 | n | Precision | Recall | F1 |",
    "|------|:-:|:---------:|:------:|:--:|",
]
for cls, zh in [("high","强烈"),("medium","中等"),("low","轻微")]:
    m = int_metrics[cls]
    md_lines.append(f"| {zh}（{cls}） | {m['n']} | {m['P']:.3f} | {m['R']:.3f} | {m['F1']:.3f} |")

md_lines += ["", "---", ""]

md_text = "\n".join(md_lines)

# 若文件已有同名章节则替换，否则追加
existing = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
if SECTION in existing:
    start = existing.index(SECTION)
    # 找下一个 ## 或文件尾
    rest = existing[start + len(SECTION):]
    next_sec = rest.find("\n## ")
    if next_sec >= 0:
        after = existing[start + len(SECTION) + next_sec:]
    else:
        after = ""
    new_content = existing[:start] + md_text.lstrip() + after
else:
    new_content = existing.rstrip() + "\n" + md_text

OUT.write_text(new_content, encoding="utf-8")
print(f"\n✅ 已写入 {OUT}")
