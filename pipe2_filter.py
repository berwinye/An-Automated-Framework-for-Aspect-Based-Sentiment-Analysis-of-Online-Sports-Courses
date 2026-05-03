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
BATCH_SIZE = 20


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
                safe_print(f"[WARN] 读取 {path} 第 {idx} 行失败: {e}")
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
# 规则预过滤
# =========================
def has_no_meaningful_char(text: str) -> bool:
    return not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text)


def is_only_punct_or_digits(text: str) -> bool:
    return bool(re.fullmatch(r"[\d\W_]+", text, flags=re.UNICODE))


def is_repeated_single_char(text: str) -> bool:
    if len(text) < 5:
        return False
    chars = [c for c in text if not c.isspace()]
    return len(chars) > 0 and len(set(chars)) == 1


def rule_filter(text: str):
    raw = normalize_text(text)
    if not raw:
        return {"category": "noise", "keep": False, "reason": "空文本", "cleaned_text": ""}
    if len(raw) < 10:
        return {"category": "noise", "keep": False, "reason": "文本过短（<10字）", "cleaned_text": raw}
    if has_no_meaningful_char(raw):
        return {"category": "noise", "keep": False, "reason": "无有效字符", "cleaned_text": raw}
    if is_only_punct_or_digits(raw):
        return {"category": "noise", "keep": False, "reason": "纯数字/符号", "cleaned_text": raw}
    if is_repeated_single_char(raw):
        return {"category": "noise", "keep": False, "reason": "单字重复灌水", "cleaned_text": raw}
    return None


# =========================
# LLM 过滤（批量）
# =========================
def build_batch_filter_messages(batch):
    system_prompt = """
你是MOOC课程评论清洗助手。
批量判断以下评论是否适合进入后续"多方面信息抽取 + 情感分析"。

请将每条评论分为以下四类之一：
1. noise - 乱码、纯数字、纯符号、重复灌水、明显无语义、明显与课程无关
2. emotion_only - 只有笼统情绪，没有可抽取的具体课程信息，如"很好""不错""太棒了"
3. general_feedback - 有基本有效反馈，但较概括，如"课程内容丰富""对我帮助很大"
4. informative_feedback - 信息更具体，提到知识点、具体体验、原因、建议等

保留规则：
- keep = true 仅用于 general_feedback, informative_feedback
- keep = false 用于 noise, emotion_only

注意：
- 即使是负面评论，只要说出了具体问题，也应该保留
- 不要因为评分高就默认保留

输出一个 JSON 数组，每个元素对应输入中同一个 row_id，格式：
[
  {
    "row_id": "与输入相同",
    "category": "noise|emotion_only|general_feedback|informative_feedback",
    "keep": true,
    "reason": "简短理由",
    "cleaned_text": "轻微清洗后的文本（只去首尾空白，不改写原意）"
  },
  ...
]
只输出该 JSON 数组，不要有任何其他内容。
""".strip()

    user_prompt = "请判断以下评论列表：\n" + json.dumps(batch, ensure_ascii=False, indent=2)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def llm_classify_batch(batch):
    """
    batch: [{"row_id": ..., "content": ..., "length": ...}, ...]
    返回: {row_id: {"category":..,"keep":..,"reason":..,"cleaned_text":..}, ...}
    """
    messages = build_batch_filter_messages(batch)
    last_err = None
    for attempt in range(1, MAX_RETRY + 1):
        result = qwen_chat(messages, model_name=MODEL_NAME)
        if result["status"] != 0:
            last_err = result["answer"]
            time.sleep(1)
            continue
        try:
            raw = result["answer"].strip()
            # 提取 JSON 数组
            start = raw.find("[")
            end = raw.rfind("]")
            if start == -1 or end == -1:
                raise ValueError("未找到 JSON 数组")
            parsed = json.loads(raw[start:end + 1])
            out = {}
            for item in parsed:
                rid = str(item["row_id"])
                out[rid] = {
                    "category": item["category"],
                    "keep": bool(item["keep"]),
                    "reason": str(item.get("reason", "")).strip(),
                    "cleaned_text": normalize_text(item.get("cleaned_text", "")),
                }
            return out
        except Exception as e:
            last_err = f"解析失败: {e}; 原始: {result['answer'][:300]}"
            time.sleep(1)
    raise RuntimeError(last_err or "未知错误")


# =========================
# 断点恢复
# =========================
def rebuild_side_files(all_out, kept_out, removed_out):
    all_records = read_jsonl(all_out)
    kept = [r for r in all_records if r.get("keep") is True]
    removed = [r for r in all_records if r.get("keep") is False]
    overwrite_jsonl(kept_out, kept)
    overwrite_jsonl(removed_out, removed)
    processed_ids = {r["row_id"] for r in all_records if r.get("row_id") is not None}
    return processed_ids


def save_record(all_out, kept_out, removed_out, record):
    with write_lock:
        append_jsonl(all_out, record)
        if record["keep"]:
            append_jsonl(kept_out, record)
        else:
            append_jsonl(removed_out, record)


def process_batch(batch):
    """
    batch: list of record dicts (up to BATCH_SIZE items).
    先对每条做规则过滤，剩余的一起发给 LLM。
    返回: list of labeled record dicts
    """
    rule_done = []
    llm_pending = []

    for record in batch:
        content = record["cleaned_text"]
        rule_result = rule_filter(content)
        if rule_result is not None:
            out = record.copy()
            out.update({
                "filter_source": "rule",
                "category": rule_result["category"],
                "keep": rule_result["keep"],
                "reason": rule_result["reason"],
                "cleaned_text": rule_result["cleaned_text"],
            })
            rule_done.append(out)
        else:
            llm_pending.append(record)

    if not llm_pending:
        return rule_done

    llm_inputs = [
        {"row_id": r["row_id"], "content": r["cleaned_text"], "length": r["length"]}
        for r in llm_pending
    ]

    try:
        llm_results = llm_classify_batch(llm_inputs)
    except Exception as e:
        # 整批失败 -> 保守保留
        fallback = []
        for r in llm_pending:
            out = r.copy()
            out.update({
                "filter_source": "fallback",
                "category": "general_feedback",
                "keep": True,
                "reason": f"批处理失败保守保留: {e}",
            })
            fallback.append(out)
        return rule_done + fallback

    llm_done = []
    for r in llm_pending:
        rid = str(r["row_id"])
        if rid not in llm_results:
            out = r.copy()
            out.update({
                "filter_source": "fallback",
                "category": "general_feedback",
                "keep": True,
                "reason": "LLM 返回中缺少该条，保守保留",
            })
        else:
            lr = llm_results[rid]
            out = r.copy()
            out.update({
                "filter_source": "llm",
                "category": lr["category"],
                "keep": lr["keep"],
                "reason": lr["reason"],
                "cleaned_text": lr["cleaned_text"] or r["cleaned_text"],
            })
        llm_done.append(out)

    return rule_done + llm_done


# =========================
# 主函数
# =========================
def pipe2_filter(records: list, output_dir: str, filename_stem: str) -> dict:
    """
    过滤学生评论。
    返回 {"kept": [...], "removed": [...], "all": [...]}
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_out = out_dir / "pipe2_all_labeled.jsonl"
    kept_out = out_dir / "pipe2_kept.jsonl"
    removed_out = out_dir / "pipe2_removed.jsonl"

    all_out.touch(exist_ok=True)
    processed_ids = rebuild_side_files(str(all_out), str(kept_out), str(removed_out))
    safe_print(f"[pipe2] 已处理: {len(processed_ids)}, 总输入: {len(records)}")

    todo = [r for r in records if r["row_id"] not in processed_ids]
    safe_print(f"[pipe2] 待处理: {len(todo)}")

    if todo:
        # 按 BATCH_SIZE 分组
        batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
        completed = 0
        total = len(todo)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(process_batch, b): b for b in batches}
            for future in as_completed(futures):
                batch = futures[future]
                try:
                    results = future.result()
                except Exception as e:
                    safe_print(f"[ERROR] 批次失败，保守保留 {len(batch)} 条: {e}")
                    results = []
                    for r in batch:
                        out = r.copy()
                        out.update({
                            "filter_source": "fallback",
                            "category": "general_feedback",
                            "keep": True,
                            "reason": f"批次异常保守保留: {e}",
                        })
                        results.append(out)
                for result in results:
                    save_record(str(all_out), str(kept_out), str(removed_out), result)
                completed += len(results)
                if completed % PRINT_EVERY == 0 or completed >= total:
                    safe_print(f"[pipe2] 进度 {completed}/{total}")

    all_records = read_jsonl(str(all_out))
    kept = [r for r in all_records if r.get("keep") is True]
    removed = [r for r in all_records if r.get("keep") is False]

    safe_print(f"[pipe2] 完成: 保留 {len(kept)}, 删除 {len(removed)}")
    return {"kept": kept, "removed": removed, "all": all_records}


if __name__ == "__main__":
    from pipe1_read_data import pipe1_read_data
    data = pipe1_read_data("student_review")
    for stem, records in data.items():
        result = pipe2_filter(records, f"result/{stem}", stem)
        print(f"{stem}: kept={len(result['kept'])}, removed={len(result['removed'])}")
