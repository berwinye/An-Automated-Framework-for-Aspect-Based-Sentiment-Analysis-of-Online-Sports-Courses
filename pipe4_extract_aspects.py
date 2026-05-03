import json
import re
import time
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm import qwen_chat, normalize_text, extract_json_from_response

MODEL_NAME = "qwen3-max"
MAX_WORKERS = 50
MAX_RETRY = 3
PRINT_EVERY = 50

write_lock = threading.Lock()
print_lock = threading.Lock()


def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)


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
                safe_print(f"[WARN] {path} 第 {idx} 行失败: {e}")
    return records


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def overwrite_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# =========================
# Prompt
# =========================
def build_extract_messages(item, dimension_names: list) -> list:
    dims_str = "\n".join(f"- {d}" for d in dimension_names)

    system_prompt = f"""
你是课程评论信息抽取助手。

任务：对一条学生评论进行多方面信息抽取，包括大类别、小类别和情感分析。

【可用的大类别】（从中选择，也可使用其他合理大类别）：
{dims_str}

你需要从评论中抽取一个或多个方面结果。每个方面包含：
- main_aspect: 大类别（优先从上面列表中选择）
- sub_aspect: 小类别（自由生成，具体描述这个方面的细节）
- sentiment: 情感极性（positive/negative/neutral/mixed）
- sentiment_intensity: 情感强度（low/medium/high）
- opinion: 对该方面的简洁概括（1~2句话）
- evidence_span: 评论中的原文证据片段

注意：
1. 必须严格依据评论内容，不要编造
2. 一条评论可以抽多个方面
3. evidence_span 必须来自原评论原文
4. 如果评论没有涉及某类别，不要强行抽取
5. 如果完全抽不出有效方面，extractions 返回空数组

只输出一个 JSON 对象，格式：
{{
  "row_id": 1,
  "comment_summary": "一句话总结该评论核心内容",
  "extractions": [
    {{
      "main_aspect": "大类别名",
      "sub_aspect": "小类别名",
      "sentiment": "positive",
      "sentiment_intensity": "high",
      "opinion": "对该方面的概括",
      "evidence_span": "原文片段"
    }}
  ]
}}
""".strip()

    user_prompt = "请抽取以下评论：\n" + json.dumps(item, ensure_ascii=False, indent=2)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def llm_extract_single(item, dimension_names):
    messages = build_extract_messages(item, dimension_names)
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
            last_err = f"解析失败: {e}; 原始: {result['answer'][:300]}"
            time.sleep(1)
    raise RuntimeError(last_err or "未知错误")


# =========================
# 结果整理
# =========================
def normalize_extractions(extractions):
    if not isinstance(extractions, list):
        return []
    cleaned = []
    valid_sentiments = {"positive", "negative", "neutral", "mixed"}
    valid_intensities = {"low", "medium", "high"}
    for item in extractions:
        if not isinstance(item, dict):
            continue
        sentiment = normalize_text(item.get("sentiment", "")).lower()
        intensity = normalize_text(item.get("sentiment_intensity", "")).lower()
        cleaned.append({
            "main_aspect": normalize_text(item.get("main_aspect", "")),
            "sub_aspect": normalize_text(item.get("sub_aspect", "")),
            "sentiment": sentiment if sentiment in valid_sentiments else "neutral",
            "sentiment_intensity": intensity if intensity in valid_intensities else "medium",
            "opinion": normalize_text(item.get("opinion", "")),
            "evidence_span": normalize_text(item.get("evidence_span", "")),
        })
    return cleaned


def flatten_comment_record(comment_record):
    rows = []
    row_id = comment_record["row_id"]
    for idx, ex in enumerate(comment_record.get("extractions", []), 1):
        rows.append({
            "row_id": row_id,
            "aspect_id": f"{row_id}_{idx}",
            "mark": comment_record.get("mark"),
            "time": comment_record.get("time"),
            "user": comment_record.get("user"),
            "cleaned_text": comment_record.get("cleaned_text", ""),
            "comment_summary": comment_record.get("comment_summary", ""),
            "main_aspect": ex.get("main_aspect", ""),
            "sub_aspect": ex.get("sub_aspect", ""),
            "sentiment": ex.get("sentiment", ""),
            "sentiment_intensity": ex.get("sentiment_intensity", ""),
            "opinion": ex.get("opinion", ""),
            "evidence_span": ex.get("evidence_span", ""),
        })
    return rows


# =========================
# 断点恢复
# =========================
def rebuild_aspect_file(comment_out, aspect_out, empty_out):
    comment_records = read_jsonl(comment_out)
    aspect_records = []
    empty_records = []
    processed_ids = set()

    for record in comment_records:
        rid = record.get("row_id")
        if rid is not None:
            processed_ids.add(rid)
        flat = flatten_comment_record(record)
        if flat:
            aspect_records.extend(flat)
        else:
            empty_records.append(record)

    overwrite_jsonl(aspect_out, aspect_records)
    overwrite_jsonl(empty_out, empty_records)
    return processed_ids


def save_comment_record(comment_out, aspect_out, empty_out, comment_record):
    with write_lock:
        append_jsonl(comment_out, comment_record)
        flat = flatten_comment_record(comment_record)
        if flat:
            for row in flat:
                append_jsonl(aspect_out, row)
        else:
            append_jsonl(empty_out, comment_record)


def process_one(record, dimension_names):
    llm_input = {
        "row_id": record["row_id"],
        "comment": record["cleaned_text"],
    }
    parsed = llm_extract_single(llm_input, dimension_names)
    out = record.copy()
    out.update({
        "comment_summary": normalize_text(parsed.get("comment_summary", "")),
        "extractions": normalize_extractions(parsed.get("extractions", [])),
    })
    return out


# =========================
# 主函数
# =========================
def pipe4_extract_aspects(
    kept_records: list,
    dimension_names: list,
    output_dir: str,
    filename_stem: str,
) -> dict:
    """
    对每条过滤后评论进行信息抽取和情感分析。
    返回 {"comment_level": [...], "aspect_level": [...], "empty": [...]}
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comment_out = str(out_dir / "pipe4_comment_level.jsonl")
    aspect_out = str(out_dir / "pipe4_aspect_level.jsonl")
    empty_out = str(out_dir / "pipe4_empty.jsonl")

    Path(comment_out).touch(exist_ok=True)
    processed_ids = rebuild_aspect_file(comment_out, aspect_out, empty_out)
    safe_print(f"[pipe4] 已处理: {len(processed_ids)}, 总输入: {len(kept_records)}")

    todo = [r for r in kept_records if r["row_id"] not in processed_ids]
    safe_print(f"[pipe4] 待处理: {len(todo)}")

    if todo:
        completed = 0
        total = len(todo)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(process_one, r, dimension_names): r
                for r in todo
            }
            for future in as_completed(futures):
                record = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    safe_print(f"[ERROR] row_id={record['row_id']} 失败: {e}")
                    result = record.copy()
                    result.update({
                        "comment_summary": "",
                        "extractions": [],
                    })
                save_comment_record(comment_out, aspect_out, empty_out, result)
                completed += 1
                if completed % PRINT_EVERY == 0 or completed == total:
                    safe_print(f"[pipe4] 进度 {completed}/{total}")

    comment_records = read_jsonl(comment_out)
    aspect_records = read_jsonl(aspect_out)
    empty_records = read_jsonl(empty_out)

    safe_print(f"[pipe4] 完成: 评论级={len(comment_records)}, 方面级={len(aspect_records)}, 空={len(empty_records)}")
    return {
        "comment_level": comment_records,
        "aspect_level": aspect_records,
        "empty": empty_records,
    }


if __name__ == "__main__":
    from pipe1_read_data import pipe1_read_data
    from pipe2_filter import pipe2_filter
    from pipe3_sample_dimensions import pipe3_sample_dimensions

    data = pipe1_read_data("student_review")
    for stem, records in data.items():
        filter_result = pipe2_filter(records, f"result/{stem}", stem)
        dim_result = pipe3_sample_dimensions(
            filter_result["kept"],
            "course_quality_dimensions_bilingual.json",
            f"result/{stem}", stem,
        )
        extract_result = pipe4_extract_aspects(
            filter_result["kept"],
            dim_result["dimension_names"],
            f"result/{stem}", stem,
        )
        print(f"{stem}: aspects={len(extract_result['aspect_level'])}")
