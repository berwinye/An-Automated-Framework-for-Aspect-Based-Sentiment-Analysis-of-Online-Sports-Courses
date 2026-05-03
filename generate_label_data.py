"""
生成多课程人工标注材料，用于跨课程性能验证。
输出: label/label_data.xlsx  —— 每门课一个 Sheet，最后附参考标准 Sheet

抽样策略:
  每门课从 pipe5_aspect_normalized.jsonl 按 main_aspect 分层抽取 TARGET 条方面级记录。
  保留系统预测标签，人工标注列留空供标注者填写。
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# ── 配置 ──────────────────────────────────────────────────────────────────────
RESULT_DIR = Path("result")
LABEL_DIR  = Path("label")
TARGET     = 40          # 每门课目标抽取条数
SEED       = 42

COURSE_INFO = {
    "一生的健康锻炼":      "健康体育",
    "Python语言程序设计":  "计算机",
    "大学日语":            "外语",
    "天文漫谈":            "自然科学",
    "形势与政策":          "思政",
    "现代工程制图（上）":  "工程",
    "计量经济学":          "经管",
    "课堂管理的方法与艺术": "教育",
}

DIMENSIONS = [
    ("1",  "课程目标与标准清晰性",      "Course goals and standards clarity"),
    ("2",  "课程内容完整性与充分性",    "Content completeness and adequacy"),
    ("3",  "课程内容相关性与实践价值",  "Content relevance and practical usefulness"),
    ("4",  "课程组织与结构连贯性",      "Organization and structural coherence"),
    ("5",  "教学清晰度与教师教学能力",  "Instructional clarity and teaching competence"),
    ("6",  "互动与沟通质量",            "Interaction and communication quality"),
    ("7",  "考核设计与公平性",          "Assessment design and fairness"),
    ("8",  "反馈及时性与有效性",        "Feedback timeliness and usefulness"),
    ("9",  "学习负担与节奏适切性",      "Workload and pacing appropriateness"),
    ("10", "学习支持与指导",            "Learning support and guidance"),
    ("11", "技术可用性与可达性",        "Technical usability and accessibility"),
    ("12", "学习参与度与课堂氛围",      "Learner engagement and classroom climate"),
    ("13", "实践与应用机会",            "Practice and application opportunities"),
    ("14", "学习收获与能力发展",        "Learning gains and capability development"),
]

HEADER = [
    "序号", "row_id", "aspect_id",
    "原始评论（cleaned_text）",
    "证据片段（evidence_span）",
    "意见摘要（opinion）",
    "【系统】大类别", "【系统】小类别", "【系统】情感极性", "【系统】情感强度",
    "【人工】大类别", "【人工】小类别", "【人工】情感极性", "【人工】情感强度",
    "备注",
]

COL_WIDTHS = [6, 14, 14, 50, 30, 30, 22, 22, 14, 14, 22, 22, 14, 14, 20]

# 颜色
CLR_HEADER_SYS  = "4472C4"   # 蓝色（系统列标题）
CLR_HEADER_HUM  = "ED7D31"   # 橙色（人工列标题）
CLR_HEADER_INFO = "70AD47"   # 绿色（信息列标题）
CLR_ALT         = "EBF3FB"   # 隔行底色


# ── 工具函数 ──────────────────────────────────────────────────────────────────
def read_jsonl(path: Path):
    records = []
    if not path.exists() or path.stat().st_size == 0:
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


def stratified_sample(records, n, key="main_aspect"):
    """按 key 字段分层抽样，尽量均匀覆盖各类别。"""
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for r in records:
        groups[r.get(key, "未标注")].append(r)
    keys = sorted(groups.keys())
    if not keys:
        return []

    result = []
    per_group = max(1, n // len(keys))
    for k in keys:
        g = groups[k]
        take = min(per_group, len(g))
        result.extend(rng.sample(g, take))

    # 如果还不够，从剩余中随机补足
    taken_ids = {id(r) for r in result}
    pool = [r for r in records if id(r) not in taken_ids]
    if pool and len(result) < n:
        extra = rng.sample(pool, min(n - len(result), len(pool)))
        result.extend(extra)

    rng.shuffle(result)
    return result[:n]


# ── 样式工具 ──────────────────────────────────────────────────────────────────
def _fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)

def _font(bold=False, color="000000"):
    return Font(bold=bold, color=color)

def _align(wrap=True, h="center", v="center"):
    return Alignment(horizontal=h, vertical=v, wrap_text=wrap)

def _thin_border():
    s = Side(style="thin", color="BFBFBF")
    return Border(left=s, right=s, top=s, bottom=s)


def apply_header_style(ws, row=1):
    for col_idx, title in enumerate(HEADER, 1):
        cell = ws.cell(row=row, column=col_idx)
        cell.value = title
        cell.alignment = _align(wrap=True)
        cell.font = _font(bold=True, color="FFFFFF")
        cell.border = _thin_border()
        if "系统" in title:
            cell.fill = _fill(CLR_HEADER_SYS)
        elif "人工" in title:
            cell.fill = _fill(CLR_HEADER_HUM)
        else:
            cell.fill = _fill(CLR_HEADER_INFO)


def apply_data_row(ws, row, values, alt=False):
    for col_idx, val in enumerate(values, 1):
        cell = ws.cell(row=row, column=col_idx)
        cell.value = val if val is not None else ""
        cell.alignment = _align(
            wrap=True,
            h="left" if col_idx >= 4 else "center"
        )
        cell.border = _thin_border()
        if alt:
            cell.fill = _fill(CLR_ALT)
        # 人工列加浅橙色底
        if 11 <= col_idx <= 15:
            cell.fill = _fill("FFF2CC")


def set_col_widths(ws):
    for i, w in enumerate(COL_WIDTHS, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


# ── 每门课写一个 Sheet ────────────────────────────────────────────────────────
def write_course_sheet(wb, stem, course_type, records):
    sheet_name = f"{course_type}·{stem}"[:31]   # Excel sheet name ≤ 31 chars
    ws = wb.create_sheet(title=sheet_name)

    # 第一行：课程信息横幅
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(HEADER))
    banner = ws.cell(row=1, column=1)
    banner.value = (
        f"课程类型：{course_type}    课程名称：{stem}    "
        f"总样本数：{len(records)}    请在【人工】列填写您的判断"
    )
    banner.font = Font(bold=True, size=12, color="FFFFFF")
    banner.fill = _fill("2E4057")
    banner.alignment = _align(wrap=False, h="left")

    # 第二行：表头
    apply_header_style(ws, row=2)
    ws.row_dimensions[2].height = 30

    # 数据行（从第3行开始）
    for i, r in enumerate(records, 1):
        row_num = i + 2
        values = [
            i,
            r.get("row_id", ""),
            r.get("aspect_id", ""),
            r.get("cleaned_text", ""),
            r.get("evidence_span", ""),
            r.get("opinion", ""),
            r.get("main_aspect", ""),
            r.get("canonical_sub_aspect", ""),
            r.get("sentiment", ""),
            r.get("sentiment_intensity", ""),
            "",  # 人工大类别
            "",  # 人工小类别
            "",  # 人工情感
            "",  # 人工强度
            "",  # 备注
        ]
        apply_data_row(ws, row_num, values, alt=(i % 2 == 0))
        ws.row_dimensions[row_num].height = 55

    set_col_widths(ws)
    # 冻结前两行 + 前3列
    ws.freeze_panes = ws["D3"]
    print(f"  [OK] {sheet_name}  →  {len(records)} 条")


# ── 参考标准 Sheet ────────────────────────────────────────────────────────────
def write_reference_sheet(wb):
    ws = wb.create_sheet(title="★参考标准")

    def section_title(row, text):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
        c = ws.cell(row=row, column=1, value=text)
        c.font = Font(bold=True, size=13, color="FFFFFF")
        c.fill = _fill("2E4057")
        c.alignment = _align(h="left", wrap=False)

    def sub_header(row, values):
        for ci, v in enumerate(values, 1):
            c = ws.cell(row=row, column=ci, value=v)
            c.font = _font(bold=True, color="FFFFFF")
            c.fill = _fill("4472C4")
            c.alignment = _align()
            c.border = _thin_border()

    row = 1
    # ── 14 大类别 ──
    section_title(row, "一、14 个大类别（填写时请使用中文名）"); row += 1
    sub_header(row, ["#", "中文名称", "English", "", ""]); row += 1
    for num, zh, en in DIMENSIONS:
        ws.cell(row=row, column=1, value=num).alignment = _align()
        ws.cell(row=row, column=2, value=zh).alignment = _align(h="left")
        ws.cell(row=row, column=3, value=en).alignment = _align(h="left")
        for ci in range(1, 6):
            ws.cell(row=row, column=ci).border = _thin_border()
            if row % 2 == 0:
                ws.cell(row=row, column=ci).fill = _fill(CLR_ALT)
        row += 1

    row += 1
    # ── 情感极性 ──
    section_title(row, "二、情感极性（sentiment）—— 四选一"); row += 1
    sub_header(row, ["标签", "含义", "", "", ""]); row += 1
    for label, meaning in [
        ("positive", "积极 —— 评论对该方面持正面态度"),
        ("negative", "消极 —— 评论对该方面持负面态度"),
        ("mixed",    "混合 —— 同一方面兼有正负评价"),
        ("neutral",  "中立 —— 仅陈述事实，无明显倾向"),
    ]:
        ws.cell(row=row, column=1, value=label)
        ws.cell(row=row, column=2, value=meaning)
        for ci in range(1, 6):
            ws.cell(row=row, column=ci).border = _thin_border()
            ws.cell(row=row, column=ci).alignment = _align(h="left")
        row += 1

    row += 1
    # ── 情感强度 ──
    section_title(row, "三、情感强度（sentiment_intensity）—— 三选一"); row += 1
    sub_header(row, ["标签", "含义", "", "", ""]); row += 1
    for label, meaning in [
        ("high",   "强烈 —— 用词强烈、感叹号、极端评价等"),
        ("medium", "中等 —— 明确表达但语气平和"),
        ("low",    "轻微 —— 隐含、模糊或极简短的评价"),
    ]:
        ws.cell(row=row, column=1, value=label)
        ws.cell(row=row, column=2, value=meaning)
        for ci in range(1, 6):
            ws.cell(row=row, column=ci).border = _thin_border()
            ws.cell(row=row, column=ci).alignment = _align(h="left")
        row += 1

    row += 1
    # ── 标注说明 ──
    section_title(row, "四、标注说明"); row += 1
    notes = [
        '1. 请对照原始评论与证据片段，独立判断系统预测是否正确。',
        '2. 若系统预测正确，【人工】列可填写与系统相同的值（或直接复制系统列内容）。',
        '3. 若系统预测错误，请在【人工】列填写您认为正确的标签。',
        '4. 大类别请从上方 14 个类别中选填中文名；小类别可自由填写（描述性短语即可）。',
        '5. 若一条评论明显无法判断（过短、乱码等），在备注列写【无法判断】即可。',
        '6. 每门课约 40 条，全部完成后请保存文件。',
    ]
    for note in notes:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
        c = ws.cell(row=row, column=1, value=note)
        c.alignment = _align(wrap=True, h="left")
        c.border = _thin_border()
        ws.row_dimensions[row].height = 22
        row += 1

    # 列宽
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 55
    ws.column_dimensions["C"].width = 40


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    random.seed(SEED)
    LABEL_DIR.mkdir(exist_ok=True)
    out_path = LABEL_DIR / "label_data.xlsx"

    wb = openpyxl.Workbook()
    wb.remove(wb.active)   # 删除默认空 sheet

    # 先写参考标准（放在最前面）
    write_reference_sheet(wb)

    total_records = 0
    for stem, course_type in COURSE_INFO.items():
        norm_path = RESULT_DIR / stem / "pipe5_aspect_normalized.jsonl"
        all_records = read_jsonl(norm_path)
        if not all_records:
            print(f"  [SKIP] {stem}: 无数据")
            continue

        sampled = stratified_sample(all_records, TARGET)
        write_course_sheet(wb, stem, course_type, sampled)
        total_records += len(sampled)

        # 同时输出该课程的单独 Excel（方便分发）
        wb_single = openpyxl.Workbook()
        wb_single.remove(wb_single.active)
        write_reference_sheet(wb_single)
        write_course_sheet(wb_single, stem, course_type, sampled)
        single_path = LABEL_DIR / f"label_{stem}.xlsx"
        wb_single.save(single_path)

    wb.save(out_path)
    print(f"\n✅ 完成！共 {total_records} 条")
    print(f"   合并文件: {out_path}")
    print(f"   单课程文件: {LABEL_DIR}/label_{{课程名}}.xlsx")


if __name__ == "__main__":
    main()
