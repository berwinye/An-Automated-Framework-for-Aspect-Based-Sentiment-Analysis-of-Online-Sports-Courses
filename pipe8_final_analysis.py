import json
import time
from pathlib import Path
from collections import defaultdict

from llm import qwen_chat, normalize_text, extract_json_from_response

MODEL_NAME = "qwen3-max"
MAX_RETRY = 3


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_json(path):
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================
# 构建 LLM 输入
# =========================
def build_final_analysis_messages(eval_records: list, overall_stats: dict) -> list:
    # 按大类别聚合小类别评价
    by_main_aspect = defaultdict(list)
    for r in eval_records:
        by_main_aspect[r["main_aspect"]].append(r)

    # 构建结构化的评价摘要
    eval_summary_parts = []
    for main_aspect, subs in sorted(by_main_aspect.items()):
        part = [f"\n### {main_aspect}"]
        for sub in subs:
            stats = sub["group_stats"]
            pos_pts = "; ".join(p["point"] for p in sub.get("positive_points", []))
            neg_pts = "; ".join(p["point"] for p in sub.get("negative_points", []))
            part.append(
                f"  - **{sub['canonical_sub_aspect']}** "
                f"(总计{stats['total_count']}条, 积极{stats['positive_count']}, 消极{stats['negative_count']}, 混合{stats['mixed_count']}): "
                f"{sub['overall_summary']}"
            )
            if pos_pts:
                part.append(f"    正面：{pos_pts}")
            if neg_pts:
                part.append(f"    问题：{neg_pts}")
        eval_summary_parts.append("\n".join(part))

    eval_summary = "\n".join(eval_summary_parts)

    # 统计摘要（不包含评分分布，避免 LLM 引用 mark 字段）
    main_aspect_dist = overall_stats.get("main_aspect_distribution", {})
    main_dist_str = ", ".join(f"{k}:{v}条" for k, v in list(main_aspect_dist.items())[:10])

    system_prompt = f"""
你是课程质量评价报告撰写专家。

你将收到一门课程所有小类别的学生评价总结，以及统计数据。
你的任务是撰写一份完整的、陈述性的课程质量综合分析报告。

统计概况：
- 有效评论总数：{overall_stats.get('total_kept_count', 0)} 条
- 涉及维度：{len(main_aspect_dist)} 个大类别，{overall_stats.get('unique_sub_aspects', 0)} 个小类别
- 各大类别提及频次：{main_dist_str}

各小类别评价汇总：
{eval_summary}

报告要求：
1. 综合陈述性评价：先给出课程整体评价，再按大类别逐一分析
2. 优势分析：学生认可度高的方面，说明原因
3. 问题分析：学生反映的主要问题，说明原因和可能的改进方向
4. 数据支撑：引用统计数据（频次、比例等）来支撑分析
5. 解释与分析：对学生反馈进行解读，分析可能的背后原因
6. 不要直接复述输入，要进行综合提炼
7. 语言要专业、客观、有深度

只输出一个 JSON 对象，格式：
{{
  "course_name": "（根据评论内容推断课程名称）",
  "overall_rating": "优秀|良好|中等|需改进",
  "executive_summary": "3~5句话的执行摘要",
  "strengths": [
    {{
      "title": "优势标题",
      "description": "详细描述",
      "supporting_data": "支撑数据"
    }}
  ],
  "weaknesses": [
    {{
      "title": "问题标题",
      "description": "详细描述",
      "supporting_data": "支撑数据",
      "suggestions": "改进建议"
    }}
  ],
  "dimension_analysis": [
    {{
      "main_aspect": "大类别名",
      "summary": "该大类别的综合分析（2~4句话）",
      "key_finding": "最重要的发现"
    }}
  ],
  "conclusion": "综合结论段落（3~5句话）",
  "data_interpretation": "对学生反馈模式的整体解读（2~3句话）",
  "action_recommendations": [
    {{
      "direction": "改进方向",
      "related_issue": "对应问题",
      "urgency": "紧迫|中等|建议",
      "expected_benefit": "预期收益",
      "action": "建议动作"
    }}
  ]
}}
""".strip()

    user_prompt = "请根据以上所有信息，撰写课程质量综合分析报告。"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def llm_final_analysis(eval_records: list, overall_stats: dict) -> dict:
    messages = build_final_analysis_messages(eval_records, overall_stats)
    last_err = None
    for attempt in range(1, MAX_RETRY + 1):
        result = qwen_chat(messages, model_name=MODEL_NAME)
        if result["status"] != 0:
            last_err = result["answer"]
            time.sleep(2)
            continue
        try:
            parsed = extract_json_from_response(result["answer"])
            required = ["executive_summary", "strengths", "weaknesses",
                        "dimension_analysis", "conclusion"]
            missing = [f for f in required if f not in parsed]
            if missing:
                raise ValueError(f"缺少字段: {missing}")
            return parsed
        except Exception as e:
            last_err = f"解析失败: {e}; 原始: {result['answer'][:500]}"
            time.sleep(2)
    raise RuntimeError(last_err or "未知错误")


# =========================
# 主函数
# =========================
def pipe8_final_analysis(
    eval_records: list,
    overall_stats: dict,
    output_dir: str,
    filename_stem: str,
) -> dict:
    """
    将所有小类别评价聚合，加上统计数据，让 LLM 生成最终分析报告。
    返回 final_analysis 字典。
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "pipe8_final_analysis.json"

    if out_file.exists():
        print(f"[pipe8] 已存在最终分析，直接加载: {out_file}")
        return read_json(str(out_file))

    if not eval_records:
        print("[pipe8] 评价记录为空，跳过")
        return {}

    print(f"[pipe8] 生成最终分析报告 (共 {len(eval_records)} 个小类别评价)...")
    parsed = llm_final_analysis(eval_records, overall_stats)

    # 规范化输出
    def clean_list(lst, fields):
        if not isinstance(lst, list):
            return []
        result = []
        for item in lst:
            if isinstance(item, dict):
                result.append({f: normalize_text(item.get(f, "")) for f in fields})
        return result

    final_analysis = {
        "course_name": normalize_text(parsed.get("course_name", filename_stem)),
        "overall_rating": normalize_text(parsed.get("overall_rating", "")),
        "executive_summary": normalize_text(parsed.get("executive_summary", "")),
        "strengths": clean_list(parsed.get("strengths", []),
                                ["title", "description", "supporting_data"]),
        "weaknesses": clean_list(parsed.get("weaknesses", []),
                                 ["title", "description", "supporting_data", "suggestions"]),
        "dimension_analysis": clean_list(parsed.get("dimension_analysis", []),
                                         ["main_aspect", "summary", "key_finding"]),
        "conclusion": normalize_text(parsed.get("conclusion", "")),
        "data_interpretation": normalize_text(parsed.get("data_interpretation", "")),
        "action_recommendations": [
            {f: normalize_text(item.get(f, "")) for f in ["direction", "related_issue", "urgency", "expected_benefit", "action"]}
            for item in parsed.get("action_recommendations", [])
            if isinstance(item, dict)
        ],
        "overall_stats": overall_stats,
    }

    write_json(str(out_file), final_analysis)
    print(f"[pipe8] 最终分析完成: {out_file}")
    return final_analysis


if __name__ == "__main__":
    from pipe1_read_data import pipe1_read_data
    from pipe2_filter import pipe2_filter
    from pipe3_sample_dimensions import pipe3_sample_dimensions
    from pipe4_extract_aspects import pipe4_extract_aspects
    from pipe5_normalize_subaspects import pipe5_normalize_subaspects
    from pipe6_statistics import pipe6_statistics
    from pipe7_subcat_evaluation import pipe7_subcat_evaluation

    data = pipe1_read_data("student_review")
    for stem, records in data.items():
        filter_result = pipe2_filter(records, f"result/{stem}", stem)
        dim_result = pipe3_sample_dimensions(
            filter_result["kept"], "course_quality_dimensions_bilingual.json",
            f"result/{stem}", stem,
        )
        extract_result = pipe4_extract_aspects(
            filter_result["kept"], dim_result["dimension_names"],
            f"result/{stem}", stem,
        )
        norm_result = pipe5_normalize_subaspects(
            extract_result["aspect_level"], f"result/{stem}", stem,
        )
        stats_result = pipe6_statistics(
            norm_result["normalized_records"], filter_result["kept"],
            f"result/{stem}", stem,
        )
        eval_records = pipe7_subcat_evaluation(
            norm_result["normalized_records"], stats_result["group_stats"],
            f"result/{stem}", stem,
        )
        final = pipe8_final_analysis(
            eval_records, stats_result["overall"],
            f"result/{stem}", stem,
        )
        print(f"{stem}: overall_rating={final.get('overall_rating', '?')}")
