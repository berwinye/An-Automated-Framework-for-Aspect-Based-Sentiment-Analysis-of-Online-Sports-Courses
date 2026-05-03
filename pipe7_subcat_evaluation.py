import json
import re
import time
from pathlib import Path
from collections import defaultdict, deque

from llm import qwen_chat, normalize_text, extract_json_from_response

MODEL_NAME = "qwen3-max"
MAX_RETRY = 4
SLEEP_BETWEEN_CALLS = 0.8
MAX_COMMENTS_PER_GROUP = 50


def read_jsonl(path):
    records = []
    p = Path(path)
    if not p.exists():
        return records
    with open(p, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception as e:
                print(f"[WARN] {path} 第 {idx} 行失败: {e}")
    return records


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def safe_key(main_aspect, canonical_sub_aspect):
    return f"{main_aspect} || {canonical_sub_aspect}"


# =========================
# 组内评论整理
# =========================
def build_group_comment_payload(group_records):
    sentiment_buckets = {"negative": [], "mixed": [], "positive": [], "neutral": []}
    for r in group_records:
        sent = normalize_text(r.get("sentiment", "")).lower()
        if sent not in sentiment_buckets:
            sent = "neutral"
        sentiment_buckets[sent].append(r)

    def sort_key(x):
        intensity = normalize_text(x.get("sentiment_intensity", "")).lower()
        rank = {"high": 0, "medium": 1, "low": 2}.get(intensity, 3)
        return (rank, x.get("row_id", 0))

    for k in sentiment_buckets:
        sentiment_buckets[k].sort(key=sort_key)

    queues = {k: deque(v) for k, v in sentiment_buckets.items()}
    ordered_keys = ["negative", "mixed", "positive", "neutral"]
    selected = []

    while len(selected) < MAX_COMMENTS_PER_GROUP:
        picked_any = False
        for k in ordered_keys:
            if queues[k]:
                selected.append(queues[k].popleft())
                picked_any = True
                if len(selected) >= MAX_COMMENTS_PER_GROUP:
                    break
        if not picked_any:
            break

    payload = []
    for r in selected:
        text = normalize_text(r.get("cleaned_text", ""))
        if text:
            payload.append({
                "text": text,
                "sentiment": r.get("sentiment", ""),
                "opinion": r.get("opinion", ""),
            })
    return payload


# =========================
# Prompt
# =========================
def build_subcat_eval_messages(group_stat, group_comments):
    main_aspect = group_stat["main_aspect"]
    canonical_sub = group_stat["canonical_sub_aspect"]
    total = group_stat["total_count"]
    pos = group_stat["positive_count"]
    neg = group_stat["negative_count"]
    neu = group_stat["neutral_count"]
    mix = group_stat["mixed_count"]

    comments_text = "\n\n".join(
        f"评价{i+1}（{c.get('sentiment', '')}）：{c['text']}"
        for i, c in enumerate(group_comments)
    )

    system_prompt = f"""
你是课程评价归纳分析助手。

当前分析对象：
- 大类别（main_aspect）：{main_aspect}
- 小类别（canonical_sub_aspect）：{canonical_sub}
- 统计：共 {total} 条，积极={pos}，消极={neg}，中立={neu}，混合={mix}

任务：根据这一小类别下的学生评论，给出该小类别的学生总体评价。

要求：
1. 概括学生对该小类别的总体反馈
2. 指出主要正面观点和负面问题
3. 每个要点需有原文依据
4. 结合统计数据，判断这是否是共性问题
5. 只输出 JSON，不要输出 markdown 或解释文字

输出格式：
{{
  "main_aspect": "{main_aspect}",
  "canonical_sub_aspect": "{canonical_sub}",
  "overall_summary": "该小类别学生总体评价的一段话总结",
  "positive_points": [
    {{"point": "正面要点", "evidence": "原文依据"}}
  ],
  "negative_points": [
    {{"point": "负面要点", "evidence": "原文依据"}}
  ],
  "overall_sentiment": "positive|negative|neutral|mixed",
  "is_common_issue": true,
  "attention_level": "high|medium|low"
}}
""".strip()

    user_prompt = (
        f"请分析以下 [{main_aspect} / {canonical_sub}] 类别下的学生评论：\n\n"
        f"{comments_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def llm_evaluate_subcat(group_stat, group_comments):
    messages = build_subcat_eval_messages(group_stat, group_comments)
    last_err = None
    main_aspect = group_stat["main_aspect"]
    canonical_sub = group_stat["canonical_sub_aspect"]

    for attempt in range(1, MAX_RETRY + 1):
        result = qwen_chat(messages, model_name=MODEL_NAME)
        if result["status"] != 0:
            last_err = result["answer"]
            if attempt < MAX_RETRY:
                messages.append({"role": "assistant", "content": result["answer"]})
                messages.append({"role": "user", "content": f"调用失败，请重新输出符合要求的JSON。分析对象：{main_aspect}/{canonical_sub}"})
                time.sleep(1)
                continue
            raise RuntimeError(last_err)

        try:
            parsed = extract_json_from_response(result["answer"])
            # 验证必要字段
            required = ["main_aspect", "canonical_sub_aspect", "overall_summary",
                        "positive_points", "negative_points", "overall_sentiment",
                        "is_common_issue", "attention_level"]
            missing = [f for f in required if f not in parsed]
            if missing:
                raise ValueError(f"缺少字段: {missing}")
            return parsed
        except Exception as e:
            last_err = f"解析/验证失败: {e}; 原始: {result['answer'][:300]}"
            if attempt < MAX_RETRY:
                messages.append({"role": "assistant", "content": result["answer"]})
                messages.append({"role": "user", "content": f"输出不符合要求({last_err})，请重新输出完整JSON。分析对象：{main_aspect}/{canonical_sub}"})
                time.sleep(1)
                continue
            raise RuntimeError(last_err)

    raise RuntimeError(last_err or "未知错误")


def normalize_eval_output(group_stat, parsed):
    def clean_points(points):
        if not isinstance(points, list):
            return []
        result = []
        for p in points:
            if isinstance(p, dict):
                result.append({
                    "point": normalize_text(p.get("point", "")),
                    "evidence": normalize_text(p.get("evidence", "")),
                })
        return result

    valid_sentiments = {"positive", "negative", "neutral", "mixed"}
    valid_levels = {"high", "medium", "low"}
    overall_sentiment = normalize_text(parsed.get("overall_sentiment", "")).lower()
    attention_level = normalize_text(parsed.get("attention_level", "")).lower()

    return {
        "main_aspect": group_stat["main_aspect"],
        "canonical_sub_aspect": group_stat["canonical_sub_aspect"],
        "group_stats": group_stat,
        "overall_summary": normalize_text(parsed.get("overall_summary", "")),
        "positive_points": clean_points(parsed.get("positive_points", [])),
        "negative_points": clean_points(parsed.get("negative_points", [])),
        "overall_sentiment": overall_sentiment if overall_sentiment in valid_sentiments else "neutral",
        "is_common_issue": bool(parsed.get("is_common_issue", False)),
        "attention_level": attention_level if attention_level in valid_levels else "medium",
    }


# =========================
# 主函数
# =========================
def pipe7_subcat_evaluation(
    normalized_records: list,
    group_stats: list,
    output_dir: str,
    filename_stem: str,
) -> list:
    """
    对每个小类别，聚合评论并让 LLM 给出总体评价。
    返回 evaluation_records 列表。
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_out = str(out_dir / "pipe7_subcat_evaluation.jsonl")

    # 构建 grouped_records
    grouped_records = defaultdict(list)
    for r in normalized_records:
        main_aspect = normalize_text(r.get("main_aspect", ""))
        canonical_sub = normalize_text(r.get("canonical_sub_aspect", ""))
        grouped_records[(main_aspect, canonical_sub)].append(r)

    # 断点恢复
    existing_evals = read_jsonl(eval_out)
    processed_keys = {
        safe_key(r["main_aspect"], r["canonical_sub_aspect"])
        for r in existing_evals
    }
    final_evals = list(existing_evals)

    for idx, group_stat in enumerate(group_stats, 1):
        key = safe_key(group_stat["main_aspect"], group_stat["canonical_sub_aspect"])
        if key in processed_keys:
            print(f"[pipe7] 跳过已完成: {key}")
            continue

        print(f"[pipe7] 分析 {idx}/{len(group_stats)}: {group_stat['main_aspect']} / {group_stat['canonical_sub_aspect']}")

        group_recs = grouped_records[(group_stat["main_aspect"], group_stat["canonical_sub_aspect"])]
        group_payload = build_group_comment_payload(group_recs)

        if not group_payload:
            print(f"[pipe7] 跳过空组: {key}")
            continue

        try:
            parsed = llm_evaluate_subcat(group_stat, group_payload)
            eval_record = normalize_eval_output(group_stat, parsed)
        except Exception as e:
            print(f"[pipe7] [ERROR] {key} 失败: {e}")
            eval_record = {
                "main_aspect": group_stat["main_aspect"],
                "canonical_sub_aspect": group_stat["canonical_sub_aspect"],
                "group_stats": group_stat,
                "overall_summary": f"（分析失败: {e}）",
                "positive_points": [],
                "negative_points": [],
                "overall_sentiment": "neutral",
                "is_common_issue": False,
                "attention_level": "low",
            }

        append_jsonl(eval_out, eval_record)
        final_evals.append(eval_record)
        time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"[pipe7] 完成: {len(final_evals)} 个小类别评价")
    return final_evals


if __name__ == "__main__":
    from pipe1_read_data import pipe1_read_data
    from pipe2_filter import pipe2_filter
    from pipe3_sample_dimensions import pipe3_sample_dimensions
    from pipe4_extract_aspects import pipe4_extract_aspects
    from pipe5_normalize_subaspects import pipe5_normalize_subaspects
    from pipe6_statistics import pipe6_statistics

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
        print(f"{stem}: {len(eval_records)} 个小类别评价")
