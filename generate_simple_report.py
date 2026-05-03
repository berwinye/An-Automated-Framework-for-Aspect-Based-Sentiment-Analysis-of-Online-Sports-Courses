"""
生成简单版课程评价报告（对比基线）。

数据来源：仅使用 pipe5_aspect_normalized.jsonl 和 pipe6_overview.json / pipe6_group_stats.jsonl。
不调用任何 LLM，不包含文字评价与建议，只呈现统计数据与分布表格。

输出: result/{stem}_简单版/{stem}_简单版_report.md + .pdf
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

RESULT_DIR = Path("result")


# ── reportlab PDF 生成 ────────────────────────────────────────────────────────
def _get_cjk_font():
    """注册并返回可用的中文字体名称。"""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    candidates = [
        ("/System/Library/Fonts/STHeiti Medium.ttc", 0, "STHeitiMedium"),
        ("/System/Library/Fonts/STHeiti Light.ttc",  0, "STHeitiLight"),
        ("/System/Library/Fonts/PingFang.ttc",       0, "PingFang"),
    ]
    for fpath, idx, name in candidates:
        if Path(fpath).exists():
            try:
                pdfmetrics.registerFont(TTFont(name, fpath, subfontIndex=idx))
                return name
            except Exception:
                continue
    return "Helvetica"  # fallback (no CJK)


def md_to_pdf_reportlab(md_path: str, pdf_path: str) -> bool:
    """解析 Markdown 并用 reportlab 生成 PDF，支持中文。"""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table,
            TableStyle,
        )
    except ImportError as e:
        print(f"[PDF] reportlab 未安装: {e}")
        return False

    font_name = _get_cjk_font()

    # ── 样式定义 ──
    base = dict(fontName=font_name, leading=16)
    styles = {
        "h1": ParagraphStyle("h1", fontSize=18, textColor=colors.HexColor("#1a3a5c"),
                             spaceAfter=8, spaceBefore=4, **base),
        "h2": ParagraphStyle("h2", fontSize=13, textColor=colors.HexColor("#2c3e50"),
                             spaceAfter=6, spaceBefore=14, **base),
        "h3": ParagraphStyle("h3", fontSize=11, textColor=colors.HexColor("#34495e"),
                             spaceAfter=4, spaceBefore=10, **base),
        "body": ParagraphStyle("body", fontSize=9.5, spaceAfter=4, **base),
        "bq":   ParagraphStyle("bq",  fontSize=8.5, leftIndent=16,
                               textColor=colors.HexColor("#555555"),
                               backColor=colors.HexColor("#f7faff"),
                               borderPadding=(4, 6, 4, 6), spaceAfter=4, **base),
        "small": ParagraphStyle("small", fontSize=7.5, textColor=colors.grey, **base),
    }
    th_style = dict(fontName=font_name, fontSize=8, textColor=colors.white)
    td_style = dict(fontName=font_name, fontSize=8)

    with open(md_path, encoding="utf-8") as f:
        lines = f.readlines()

    story = []
    i = 0
    page_w = A4[0] - 4 * cm   # usable width

    def safe_para(text, style):
        # 转义 reportlab 敏感字符
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        # 转换 **bold** 和 *italic*
        text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
        text = re.sub(r'\*(.+?)\*',     r'<i>\1</i>', text)
        try:
            return Paragraph(text.strip(), style)
        except Exception:
            return Paragraph(re.sub(r'<[^>]+>', '', text).strip(), style)

    while i < len(lines):
        raw = lines[i].rstrip("\n")
        stripped = raw.strip()

        # H1
        if stripped.startswith("# ") and not stripped.startswith("## "):
            story.append(safe_para(stripped[2:], styles["h1"]))
            story.append(HRFlowable(width="100%", thickness=1.5,
                                    color=colors.HexColor("#2980b9"), spaceAfter=6))
            i += 1; continue

        # H2
        if stripped.startswith("## "):
            story.append(safe_para(stripped[3:], styles["h2"]))
            i += 1; continue

        # H3
        if stripped.startswith("### "):
            story.append(safe_para(stripped[4:], styles["h3"]))
            i += 1; continue

        # HR
        if stripped.startswith("---"):
            story.append(HRFlowable(width="100%", thickness=0.5,
                                    color=colors.HexColor("#cccccc"), spaceAfter=4))
            i += 1; continue

        # Blockquote
        if stripped.startswith("> "):
            story.append(safe_para(stripped[2:], styles["bq"]))
            i += 1; continue

        # Table: collect contiguous | lines
        if stripped.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            # 解析表格行（跳过分隔行 |---|---| ）
            rows = []
            for tl in tbl_lines:
                if re.match(r'^[\|\s\-:]+$', tl):
                    continue
                cells = [c.strip() for c in tl.strip("|").split("|")]
                rows.append(cells)
            if rows:
                n_cols = max(len(r) for r in rows)
                col_w = page_w / n_cols
                tbl_data = []
                for ri, row in enumerate(rows):
                    # pad/trim to n_cols
                    row = (row + [""] * n_cols)[:n_cols]
                    style_key = "h2" if ri == 0 else "body"
                    cell_paras = []
                    for cell in row:
                        cell = cell.replace("**", "")  # strip bold markers
                        p = safe_para(cell, styles[style_key])
                        cell_paras.append(p)
                    tbl_data.append(cell_paras)
                col_widths = [col_w] * n_cols
                t = Table(tbl_data, colWidths=col_widths, repeatRows=1)
                t.setStyle(TableStyle([
                    ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#2980b9")),
                    ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
                    ("FONTNAME",    (0, 0), (-1, -1), font_name),
                    ("FONTSIZE",    (0, 0), (-1, -1), 8),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                     [colors.white, colors.HexColor("#f0f5fb")]),
                    ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                    ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING",  (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(t)
                story.append(Spacer(1, 6))
            continue

        # <small> tag → small style
        if stripped.startswith("<small>"):
            text = re.sub(r'</?small>', '', stripped)
            story.append(safe_para(text, styles["small"]))
            i += 1; continue

        # Skip HTML div tags
        if stripped.startswith("<div") or stripped.startswith("</div"):
            i += 1; continue

        # Blank line → small spacer
        if not stripped:
            story.append(Spacer(1, 4))
            i += 1; continue

        # Default: body paragraph
        story.append(safe_para(stripped, styles["body"]))
        i += 1

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2*cm,
        title=Path(md_path).stem,
    )
    try:
        doc.build(story)
        return True
    except Exception as e:
        print(f"[PDF] reportlab build 失败: {e}")
        return False

COURSES = [
    "一生的健康锻炼",
    "Python语言程序设计",
    "大学日语",
    "天文漫谈",
    "形势与政策",
    "现代工程制图（上）",
    "计量经济学",
    "课堂管理的方法与艺术",
]

_SENT_VAL   = {"positive": 1.0, "neutral": 0.0, "negative": -1.0, "mixed": -0.3}
_INTENS_VAL = {"high": 2.0, "medium": 1.0, "low": 0.0}


# ── 工具函数 ──────────────────────────────────────────────────────────────────
def read_jsonl(path: Path):
    records = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def read_json(path: Path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pct(num, denom):
    if denom == 0:
        return "0.0%"
    return f"{num / denom * 100:.1f}%"


def score_bar(score: float, width: int = 5) -> str:
    filled = max(0, min(width, round(score / 100 * width)))
    return "\u25a0" * filled + "\u25a1" * (width - filled)


def compute_sentiment_score(g: dict) -> tuple:
    """返回 (sentiment_score 0-100, intensity_score 0-100)"""
    total = g.get("total_count", 0)
    if total == 0:
        return 50, 50
    pos  = g.get("positive_count", 0)
    neg  = g.get("negative_count", 0)
    mix  = g.get("mixed_count", 0)
    low  = g.get("low_intensity_count", 0)
    med  = g.get("medium_intensity_count", 0)
    high = g.get("high_intensity_count", 0)
    raw_s = (pos - neg - 0.3 * mix) / total
    s_score = int(min(100, max(0, round(raw_s * 50 + 50))))
    i_score = int(round((low * 0 + med * 50 + high * 100) / total))
    return s_score, i_score


def compute_overall_rating(normalized_records: list) -> tuple:
    """与 pipe9 相同的逐条 s_i × i_i 公式，返回 (rating_str, score_0_100)"""
    if not normalized_records:
        return "中等", 50.0
    total, wsum = 0, 0.0
    for r in normalized_records:
        s = _SENT_VAL.get(r.get("sentiment", "neutral"), 0.0)
        i = _INTENS_VAL.get(r.get("sentiment_intensity", "low"), 0.0)
        wsum += s * i
        total += 1
    if total == 0:
        return "中等", 50.0
    avg   = wsum / total
    score = round((avg + 2.0) / 4.0 * 100, 1)
    score = max(0.0, min(100.0, score))
    rating = "优秀" if score >= 72 else ("良好" if score >= 58 else ("中等" if score >= 45 else "需改进"))
    return rating, score


# ── Markdown 生成 ──────────────────────────────────────────────────────────────
def generate_simple_markdown(stem: str, overview: dict,
                              group_stats: list, norm_records: list) -> str:
    lines = []

    # --- 封面 ---
    lines += [
        f"# {stem} 课程评价数据报告（简单版）",
        "",
        f"<div class='report-subtitle'>仅含统计数据 · 无 LLM 文字评价</div>",
        "",
        "---",
        "",
    ]

    # --- 一、数据概况 ---
    total_kept  = overview.get("total_kept_count", 0)
    total_asp   = overview.get("total_aspect_records", 0)
    n_main      = overview.get("unique_main_aspects", 0)
    n_sub       = overview.get("unique_sub_aspects", 0)
    rating, score = compute_overall_rating(norm_records)

    lines += [
        "## 一、数据概况",
        "",
        f"| 指标 | 数值 |",
        f"|------|------|",
        f"| 有效评论数（过滤后）| {total_kept:,} 条 |",
        f"| 方面级记录数 | {total_asp:,} 条 |",
        f"| 识别大类别数 | {n_main} 个 |",
        f"| 标准小类别数 | {n_sub} 个 |",
        f"| 综合评分（数据驱动）| {score:.1f} 分 / 100 分 |",
        f"| 综合评级 | {rating} |",
        "",
        "> **评分公式**：每条记录得分 = 情感值 × 强度值",
        "> 情感值：积极=1 | 中立=0 | 消极=-1 | 混合=-0.3",
        "> 强度值：强烈=2 | 中等=1 | 轻微=0",
        "> 综合得分 = (均值 + 2) / 4 × 100",
        "",
        "---",
        "",
    ]

    # --- 二、大类别分布总览 ---
    # 聚合 group_stats 到大类别
    by_main = defaultdict(lambda: {
        "total_count": 0, "positive_count": 0, "negative_count": 0,
        "neutral_count": 0, "mixed_count": 0,
        "low_intensity_count": 0, "medium_intensity_count": 0, "high_intensity_count": 0,
    })
    for g in group_stats:
        ma = g.get("main_aspect", "未标注")
        for k in by_main[ma]:
            by_main[ma][k] += g.get(k, 0)

    sorted_mains = sorted(by_main.items(), key=lambda x: -x[1]["total_count"])

    lines += [
        "## 二、大类别分布总览",
        "",
        "| 大类别 | 记录数 | 占比 | 积极 | 消极 | 混合 | 中立 | 情感得分 |",
        "|--------|-------:|-----:|-----:|-----:|-----:|-----:|---------:|",
    ]
    for ma, agg in sorted_mains:
        total = agg["total_count"]
        s_score, _ = compute_sentiment_score(agg)
        bar = score_bar(s_score, 5)
        lines.append(
            f"| {ma} | {total} | {pct(total, total_asp)} "
            f"| {agg['positive_count']} | {agg['negative_count']} "
            f"| {agg['mixed_count']} | {agg['neutral_count']} "
            f"| {s_score} {bar} |"
        )
    lines += ["", "---", ""]

    # --- 三、各大类别小类别明细 ---
    lines += ["## 三、各大类别小类别明细", ""]

    by_main_subs = defaultdict(list)
    for g in group_stats:
        by_main_subs[g.get("main_aspect", "未标注")].append(g)

    for ma, _ in sorted_mains:
        subs = sorted(by_main_subs[ma], key=lambda x: -x["total_count"])
        main_total = by_main[ma]["total_count"]
        lines += [
            f"### {ma}（共 {main_total} 条）",
            "",
            "| 小类别 | 记录数 | 占比（本类） | 积极 | 消极 | 混合 | 中立 | 强烈 | 中等 | 轻微 | 情感得分 |",
            "|--------|-------:|:-----------:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|---------:|",
        ]
        for g in subs:
            sub   = g.get("canonical_sub_aspect", "")
            tc    = g["total_count"]
            s_s, _ = compute_sentiment_score(g)
            bar   = score_bar(s_s, 4)
            lines.append(
                f"| {sub} | {tc} | {pct(tc, main_total)} "
                f"| {g['positive_count']} | {g['negative_count']} "
                f"| {g['mixed_count']} | {g['neutral_count']} "
                f"| {g.get('high_intensity_count',0)} "
                f"| {g.get('medium_intensity_count',0)} "
                f"| {g.get('low_intensity_count',0)} "
                f"| {s_s} {bar} |"
            )
        lines += [""]

    lines += ["---", ""]

    # --- 四、整体情感极性分布 ---
    pos_tot  = sum(g["positive_count"]  for g in group_stats)
    neg_tot  = sum(g["negative_count"]  for g in group_stats)
    mix_tot  = sum(g["mixed_count"]     for g in group_stats)
    neu_tot  = sum(g["neutral_count"]   for g in group_stats)
    asp_tot  = pos_tot + neg_tot + mix_tot + neu_tot

    lines += [
        "## 四、整体情感极性分布",
        "",
        "| 情感极性 | 记录数 | 占比 |",
        "|---------|-------:|-----:|",
        f"| 积极（positive）| {pos_tot} | {pct(pos_tot, asp_tot)} |",
        f"| 消极（negative）| {neg_tot} | {pct(neg_tot, asp_tot)} |",
        f"| 混合（mixed）   | {mix_tot} | {pct(mix_tot, asp_tot)} |",
        f"| 中立（neutral） | {neu_tot} | {pct(neu_tot, asp_tot)} |",
        f"| **合计** | **{asp_tot}** | 100.0% |",
        "",
        "---",
        "",
    ]

    # --- 五、整体情感强度分布 ---
    high_tot = sum(g.get("high_intensity_count",   0) for g in group_stats)
    med_tot  = sum(g.get("medium_intensity_count", 0) for g in group_stats)
    low_tot  = sum(g.get("low_intensity_count",    0) for g in group_stats)
    int_tot  = high_tot + med_tot + low_tot

    lines += [
        "## 五、整体情感强度分布",
        "",
        "| 情感强度 | 记录数 | 占比 |",
        "|---------|-------:|-----:|",
        f"| 强烈（high）  | {high_tot} | {pct(high_tot, int_tot)} |",
        f"| 中等（medium）| {med_tot}  | {pct(med_tot,  int_tot)} |",
        f"| 轻微（low）   | {low_tot}  | {pct(low_tot,  int_tot)} |",
        f"| **合计** | **{int_tot}** | 100.0% |",
        "",
        "---",
        "",
    ]

    # --- 六、优先级矩阵（纯数据） ---
    lines += [
        "## 六、小类别优先级矩阵（情感得分 × 强度得分）",
        "",
        "| 大类别 | 小类别 | 记录数 | 情感得分 S | 强度得分 I | 优先级分 S×I/100 |",
        "|--------|--------|-------:|----------:|----------:|----------------:|",
    ]
    priority_rows = []
    for g in group_stats:
        s_s, i_s = compute_sentiment_score(g)
        priority = round(s_s * i_s / 100, 1)
        priority_rows.append((
            g.get("main_aspect", ""),
            g.get("canonical_sub_aspect", ""),
            g["total_count"], s_s, i_s, priority,
        ))
    # 按优先级升序（低分 = 问题更急迫）
    priority_rows.sort(key=lambda x: x[5])
    for ma, sub, tc, s_s, i_s, pri in priority_rows:
        lines.append(
            f"| {ma} | {sub} | {tc} | {s_s} | {i_s} | {pri} |"
        )
    lines += ["", "---", ""]

    lines += [
        "<small>本报告由自动化统计流程生成，不含 LLM 文字评价与改进建议。</small>",
    ]

    return "\n".join(lines)


# ── 主流程 ────────────────────────────────────────────────────────────────────
def run_one(stem: str):
    src_dir  = RESULT_DIR / stem
    dest_dir = RESULT_DIR / f"{stem}_简单版"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 读取数据
    overview    = read_json(src_dir  / "pipe6_overview.json")
    group_stats = read_jsonl(src_dir / "pipe6_group_stats.jsonl")
    norm_recs   = read_jsonl(src_dir / "pipe5_aspect_normalized.jsonl")

    if not group_stats:
        print(f"  [SKIP] {stem}: 缺少 pipe6_group_stats.jsonl")
        return

    # 生成 Markdown
    md_text  = generate_simple_markdown(stem, overview, group_stats, norm_recs)
    md_path  = dest_dir / f"{stem}_简单版_report.md"
    pdf_path = dest_dir / f"{stem}_简单版_report.pdf"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"  [MD]  {md_path}")

    # 生成 PDF
    ok = md_to_pdf_reportlab(str(md_path), str(pdf_path))
    if ok:
        print(f"  [PDF] {pdf_path}")
    else:
        print(f"  [WARN] {stem}: PDF 生成失败，MD 文件已保存")


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else COURSES
    print("=" * 60)
    print("生成简单版对比报告")
    print("=" * 60)
    for stem in targets:
        print(f"\n处理: {stem}")
        try:
            run_one(stem)
        except Exception as e:
            import traceback
            print(f"  [ERROR] {stem}: {e}")
            traceback.print_exc()
    print("\n全部完成。")


if __name__ == "__main__":
    main()
