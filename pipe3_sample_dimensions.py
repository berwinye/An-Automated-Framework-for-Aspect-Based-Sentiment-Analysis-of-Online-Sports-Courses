import json
import math
import random
import time
from pathlib import Path
from collections import defaultdict

from llm import qwen_chat, normalize_text, extract_json_from_response

MODEL_NAME = "qwen3-max"
MAX_RETRY = 3
LONG_SAMPLE_RATE = 0.07   # 字数 > 均值：抽总量的 7%
SHORT_SAMPLE_RATE = 0.03  # 字数 ≤ 均值：抽总量的 3%


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# =========================
# 抽样
# =========================
def sample_by_length(kept_records: list) -> list:
    """
    按字数抽样（不依赖 mark 评分）：
    - 字数 > 均值：抽 总量 * LONG_SAMPLE_RATE 条（至少1条）
    - 字数 ≤ 均值：抽 总量 * SHORT_SAMPLE_RATE 条（至少1条）
    """
    if not kept_records:
        return []

    total = len(kept_records)
    avg_len = sum(r.get("length", len(r.get("cleaned_text", ""))) for r in kept_records) / total

    long_group = [r for r in kept_records if r.get("length", len(r.get("cleaned_text", ""))) > avg_len]
    short_group = [r for r in kept_records if r.get("length", len(r.get("cleaned_text", ""))) <= avg_len]

    long_n = max(1, math.ceil(total * LONG_SAMPLE_RATE))
    short_n = max(1, math.ceil(total * SHORT_SAMPLE_RATE))

    sampled_long = random.sample(long_group, min(long_n, len(long_group))) if long_group else []
    sampled_short = random.sample(short_group, min(short_n, len(short_group))) if short_group else []

    sampled = sampled_long + sampled_short
    print(
        f"[pipe3] 字数均值={avg_len:.0f}字"
        f"  长评论(>{avg_len:.0f}字): 共{len(long_group)}条, 抽{len(sampled_long)}条"
        f"  短评论(≤{avg_len:.0f}字): 共{len(short_group)}条, 抽{len(sampled_short)}条"
        f"  总抽样={len(sampled)}条 (来自{total}条)"
    )
    return sampled


# =========================
# Prompt
# =========================
def build_dimension_messages(sample_texts: list, dimensions: list) -> list:
    dimensions_text = "\n".join(
        f"- {d['point_cn']}：{d['explanation']}"
        for d in dimensions
    )

    sample_text = "\n".join(
        f"{i+1}. {r.get('cleaned_text', '')}"
        for i, r in enumerate(sample_texts)
    )

    system_prompt = f"""
你是课程质量评价分析专家。

你的任务：根据学生评论样本，从下面的大类别池子中选择**适用于这门课程**的大类别，并允许创建新类别。

【大类别池子】（共 {len(dimensions)} 个）：
{dimensions_text}

要求：
1. 仔细阅读学生评论，判断哪些大类别在这些评论中被提及或涉及
2. 从池子中选择适用的大类别，输出 point_cn 名称
3. 如果评论中有明显涉及但不在池子中的大类别，可以创建新类别，需要提供 point_cn 和 explanation
4. 不要硬套所有类别，只选真正适用的
5. 通常选 4~10 个类别

只输出一个 JSON 对象，格式：
{{
  "selected_from_pool": ["大类别名1", "大类别名2", ...],
  "new_categories": [
    {{
      "point_cn": "新类别名",
      "explanation": "新类别的定义和说明"
    }}
  ],
  "reasoning": "简短说明为什么这样选择"
}}
""".strip()

    user_prompt = f"以下是从这门课程中抽取的学生评论样本（共 {len(sample_texts)} 条）：\n\n{sample_text}\n\n请根据上述评论，选择适用的大类别。"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def llm_identify_dimensions(sample_records: list, dimensions: list) -> dict:
    messages = build_dimension_messages(sample_records, dimensions)
    last_err = None
    for attempt in range(1, MAX_RETRY + 1):
        result = qwen_chat(messages, model_name=MODEL_NAME)
        if result["status"] != 0:
            last_err = result["answer"]
            time.sleep(1)
            continue
        try:
            parsed = extract_json_from_response(result["answer"])
            return parsed
        except Exception as e:
            last_err = f"解析失败: {e}; 原始: {result['answer'][:500]}"
            time.sleep(1)
    raise RuntimeError(last_err or "未知错误")


# =========================
# 主函数
# =========================
def pipe3_sample_dimensions(
    kept_records: list,
    dimensions_file: str,
    output_dir: str,
    filename_stem: str,
    seed: int = 42,
) -> dict:
    """
    从过滤后评论中抽样，用 LLM 识别适用的大类别。
    返回 {
        "identified_dimensions": [{"point_cn": ..., "explanation": ..., "is_new": bool}],
        "sample_records": [...],
        "dimension_names": [...]  # 所有适用大类别的 point_cn 列表
    }
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "pipe3_identified_dimensions.json"

    if out_file.exists():
        print(f"[pipe3] 已存在识别结果，直接加载: {out_file}")
        data = read_json(str(out_file))
        return data

    dimensions = read_json(dimensions_file)

    random.seed(seed)
    sample_records = sample_by_length(kept_records)

    print(f"[pipe3] 调用 LLM 识别适用大类别，样本量: {len(sample_records)}")
    parsed = llm_identify_dimensions(sample_records, dimensions)

    # 构建 identified_dimensions 列表
    pool_lookup = {d["point_cn"]: d for d in dimensions}
    identified_dimensions = []

    selected_from_pool = parsed.get("selected_from_pool", [])
    for name in selected_from_pool:
        name = normalize_text(name)
        if name in pool_lookup:
            d = pool_lookup[name]
            identified_dimensions.append({
                "point_cn": d["point_cn"],
                "point_en": d.get("point_en", ""),
                "explanation": d["explanation"],
                "is_new": False,
            })
        else:
            # LLM 可能返回了接近但不完全匹配的名称，尝试模糊匹配
            matched = None
            for key in pool_lookup:
                if name in key or key in name:
                    matched = pool_lookup[key]
                    break
            if matched:
                identified_dimensions.append({
                    "point_cn": matched["point_cn"],
                    "point_en": matched.get("point_en", ""),
                    "explanation": matched["explanation"],
                    "is_new": False,
                })
            else:
                identified_dimensions.append({
                    "point_cn": name,
                    "point_en": "",
                    "explanation": f"（未在池子中，LLM 选择）{name}",
                    "is_new": True,
                })

    for new_cat in parsed.get("new_categories", []):
        identified_dimensions.append({
            "point_cn": normalize_text(new_cat.get("point_cn", "")),
            "point_en": "",
            "explanation": normalize_text(new_cat.get("explanation", "")),
            "is_new": True,
        })

    dimension_names = [d["point_cn"] for d in identified_dimensions if d["point_cn"]]

    result = {
        "identified_dimensions": identified_dimensions,
        "sample_records": [{"row_id": r["row_id"], "text": r["cleaned_text"]} for r in sample_records],
        "dimension_names": dimension_names,
        "llm_reasoning": normalize_text(parsed.get("reasoning", "")),
    }

    write_json(str(out_file), result)
    print(f"[pipe3] 识别到 {len(dimension_names)} 个适用大类别: {dimension_names}")
    return result


if __name__ == "__main__":
    from pipe1_read_data import pipe1_read_data
    from pipe2_filter import pipe2_filter

    data = pipe1_read_data("student_review")
    for stem, records in data.items():
        filter_result = pipe2_filter(records, f"result/{stem}", stem)
        dim_result = pipe3_sample_dimensions(
            filter_result["kept"],
            "course_quality_dimensions_bilingual.json",
            f"result/{stem}",
            stem,
        )
        print(f"{stem}: {dim_result['dimension_names']}")
