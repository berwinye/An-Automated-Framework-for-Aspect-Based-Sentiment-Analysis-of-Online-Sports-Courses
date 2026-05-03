import json
import re
import time
from pathlib import Path
from collections import defaultdict, Counter

from llm import qwen_chat, normalize_text, extract_json_from_response

MODEL_NAME = "qwen3-max"
MAX_RETRY = 3
SLEEP_BETWEEN_CALLS = 0.8
MAPPING_BATCH_SIZE = 50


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


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# =========================
# 聚合 raw sub_aspect
# =========================
def build_subaspect_inventory(records):
    grouped = defaultdict(lambda: defaultdict(lambda: {
        "count": 0,
        "sample_opinions": [],
        "sample_evidence": [],
    }))
    for r in records:
        main_aspect = normalize_text(r.get("main_aspect", "")) or "未标注"
        raw_sub = normalize_text(r.get("sub_aspect", "")) or "未细分"
        opinion = normalize_text(r.get("opinion", ""))
        evidence = normalize_text(r.get("evidence_span", ""))

        item = grouped[main_aspect][raw_sub]
        item["count"] += 1
        if opinion and opinion not in item["sample_opinions"] and len(item["sample_opinions"]) < 3:
            item["sample_opinions"].append(opinion)
        if evidence and evidence not in item["sample_evidence"] and len(item["sample_evidence"]) < 3:
            item["sample_evidence"].append(evidence)
    return grouped


# =========================
# Phase 1: 生成 canonical schema
# =========================
def build_schema_messages(main_aspect, raw_items):
    system_prompt = """
你是课程评论标准化分析助手。

任务：针对某一个大类别（main_aspect）下自由生成的小类别列表，归纳出标准小类别（canonical_sub_aspect）。

目标：
1. 把语义相近、表达不同的条目合并为稳定的 canonical_sub_aspect
2. canonical_sub_aspect 数量通常控制在 3~8 个
3. 不要过度细分，也不要过度合并

只输出 canonical_schema，格式（严格JSON数组，不要其他文字）：
[
  {"canonical_sub_aspect": "标准小类别名", "definition": "该小类别的语义范围说明"},
  ...
]
""".strip()

    raw_names = [item["raw_sub_aspect"] for item in raw_items]
    user_prompt = (
        f"main_aspect: {main_aspect}\n"
        "以下是该大类别下所有 raw_sub_aspect 及出现次数，请归纳标准小类别：\n"
        + json.dumps([
            {"raw_sub_aspect": item["raw_sub_aspect"], "count": item["count"]}
            for item in raw_items
        ], ensure_ascii=False, indent=2)
    )
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}]


def llm_get_schema(main_aspect, raw_items):
    messages = build_schema_messages(main_aspect, raw_items)
    last_err = None
    for attempt in range(1, MAX_RETRY + 1):
        result = qwen_chat(messages, model_name=MODEL_NAME)
        if result["status"] != 0:
            last_err = result["answer"]
            time.sleep(1)
            continue
        raw_reply = result["answer"]
        try:
            text = raw_reply.strip()
            start, end = text.find("["), text.rfind("]")
            if start == -1 or end == -1:
                raise ValueError("未找到 JSON 数组")
            schema = json.loads(text[start:end + 1])
            if not isinstance(schema, list):
                raise ValueError(f"期望 list，得到 {type(schema).__name__}")
            return schema
        except Exception as e:
            last_err = f"解析失败: {e}; 原始: {raw_reply[:300]}"
            messages = messages + [
                {"role": "assistant", "content": raw_reply},
                {"role": "user", "content": (
                    "上一次输出格式有误，请严格按照要求重新输出。"
                    "必须返回一个 JSON 数组（[...]），每个元素包含 canonical_sub_aspect 和 definition，"
                    "不要有其他内容。"
                )},
            ]
            time.sleep(1)
    raise RuntimeError(last_err or "未知错误")


# =========================
# Phase 2: 批量 mapping（每批 MAPPING_BATCH_SIZE 条）
# =========================
def build_mapping_messages(main_aspect, canonical_schema, raw_batch):
    system_prompt = """
你是课程评论标准化分析助手。

任务：将给定的 raw_sub_aspect 列表，逐条映射到已确定的 canonical_sub_aspect 中。

要求：
1. 每条 raw_sub_aspect 必须映射到 canonical_schema 中已有的某个 canonical_sub_aspect
2. 不可以新增或修改 canonical_sub_aspect
3. 必须覆盖本批次所有 raw_sub_aspect

只输出 mapping 数组，格式（严格JSON数组，不要其他文字）：
[
  {"raw_sub_aspect": "原始小类别", "canonical_sub_aspect": "对应标准小类别", "reason": "映射理由"},
  ...
]
""".strip()

    user_prompt = (
        f"main_aspect: {main_aspect}\n"
        "canonical_schema（只能映射到这些）：\n"
        + json.dumps([s["canonical_sub_aspect"] for s in canonical_schema], ensure_ascii=False)
        + "\n\n请映射以下 raw_sub_aspect：\n"
        + json.dumps([
            {"raw_sub_aspect": item["raw_sub_aspect"], "count": item["count"]}
            for item in raw_batch
        ], ensure_ascii=False, indent=2)
    )
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}]


def llm_map_batch(main_aspect, canonical_schema, raw_batch):
    messages = build_mapping_messages(main_aspect, canonical_schema, raw_batch)
    last_err = None
    for attempt in range(1, MAX_RETRY + 1):
        result = qwen_chat(messages, model_name=MODEL_NAME)
        if result["status"] != 0:
            last_err = result["answer"]
            time.sleep(1)
            continue
        raw_reply = result["answer"]
        try:
            text = raw_reply.strip()
            start, end = text.find("["), text.rfind("]")
            if start == -1 or end == -1:
                raise ValueError("未找到 JSON 数组")
            mapping = json.loads(text[start:end + 1])
            if not isinstance(mapping, list):
                raise ValueError(f"期望 list，得到 {type(mapping).__name__}")
            return mapping
        except Exception as e:
            last_err = f"解析失败: {e}; 原始: {raw_reply[:300]}"
            messages = messages + [
                {"role": "assistant", "content": raw_reply},
                {"role": "user", "content": (
                    "上一次输出格式有误，请严格按照要求重新输出。"
                    "必须返回一个 JSON 数组（[...]），每个元素包含 raw_sub_aspect、canonical_sub_aspect 和 reason，"
                    "不要有其他内容。"
                )},
            ]
            time.sleep(1)
    raise RuntimeError(last_err or "未知错误")


def llm_generate_mapping(main_aspect, raw_items):
    print(f"  [pipe5] Phase 1: 生成 schema ({len(raw_items)} 个子类)")
    schema = llm_get_schema(main_aspect, raw_items)
    time.sleep(SLEEP_BETWEEN_CALLS)

    all_mapping = []
    batches = [raw_items[i:i + MAPPING_BATCH_SIZE] for i in range(0, len(raw_items), MAPPING_BATCH_SIZE)]
    for idx, batch in enumerate(batches, 1):
        print(f"  [pipe5] Phase 2: 映射第 {idx}/{len(batches)} 批 ({len(batch)} 条)")
        batch_mapping = llm_map_batch(main_aspect, schema, batch)
        all_mapping.extend(batch_mapping)
        time.sleep(SLEEP_BETWEEN_CALLS)

    return {"main_aspect": main_aspect, "canonical_schema": schema, "mapping": all_mapping}


def normalize_mapping_output(main_aspect, parsed):
    canonical_schema = []
    for item in parsed.get("canonical_schema", []):
        if not isinstance(item, dict):
            continue
        name = normalize_text(item.get("canonical_sub_aspect", ""))
        defn = normalize_text(item.get("definition", ""))
        if name:
            canonical_schema.append({"canonical_sub_aspect": name, "definition": defn})

    mapping = []
    for item in parsed.get("mapping", []):
        if not isinstance(item, dict):
            continue
        raw = normalize_text(item.get("raw_sub_aspect", ""))
        canonical = normalize_text(item.get("canonical_sub_aspect", ""))
        reason = normalize_text(item.get("reason", ""))
        if raw and canonical:
            mapping.append({"raw_sub_aspect": raw, "canonical_sub_aspect": canonical, "reason": reason})

    return {"main_aspect": main_aspect, "canonical_schema": canonical_schema, "mapping": mapping}


# =========================
# 主函数
# =========================
def pipe5_normalize_subaspects(
    aspect_records: list,
    output_dir: str,
    filename_stem: str,
) -> dict:
    """
    对方面级记录进行小类别标准化映射。
    返回 {"mapping_records": [...], "normalized_records": [...]}
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping_out = str(out_dir / "pipe5_subaspect_mapping.jsonl")
    normalized_out = str(out_dir / "pipe5_aspect_normalized.jsonl")

    if not aspect_records:
        print("[pipe5] 输入为空，跳过")
        return {"mapping_records": [], "normalized_records": []}

    print(f"[pipe5] 方面级记录数: {len(aspect_records)}")
    inventory = build_subaspect_inventory(aspect_records)

    # 读取已有映射（断点恢复）
    existing_mappings = read_jsonl(mapping_out)
    existing_by_main = {
        normalize_text(r.get("main_aspect", "")): r
        for r in existing_mappings
        if normalize_text(r.get("main_aspect", ""))
    }

    final_mapping_records = []

    for main_aspect in sorted(inventory.keys()):
        raw_items_dict = inventory[main_aspect]
        raw_items = [
            {
                "raw_sub_aspect": raw_sub,
                "count": info["count"],
                "sample_opinions": info["sample_opinions"],
                "sample_evidence": info["sample_evidence"],
            }
            for raw_sub, info in sorted(
                raw_items_dict.items(), key=lambda x: (-x[1]["count"], x[0])
            )
        ]

        if main_aspect in existing_by_main:
            print(f"[pipe5] 已有映射: {main_aspect}")
            mapping_record = existing_by_main[main_aspect]
        else:
            print(f"[pipe5] LLM 生成映射: {main_aspect} ({len(raw_items)} 个子类)")
            parsed = llm_generate_mapping(main_aspect, raw_items)
            mapping_record = normalize_mapping_output(main_aspect, parsed)
            append_jsonl(mapping_out, mapping_record)
            time.sleep(SLEEP_BETWEEN_CALLS)

        final_mapping_records.append(mapping_record)

        # 打印映射结果
        print(f"\n  [{main_aspect}] 标准子类: {[s['canonical_sub_aspect'] for s in mapping_record['canonical_schema']]}")

    # 建立查找表
    mapping_lookup = {}
    definition_lookup = {}
    for record in final_mapping_records:
        ma = record["main_aspect"]
        for item in record.get("canonical_schema", []):
            definition_lookup[(ma, item["canonical_sub_aspect"])] = item.get("definition", "")
        for item in record.get("mapping", []):
            mapping_lookup[(ma, item["raw_sub_aspect"])] = item["canonical_sub_aspect"]

    # 标准化所有记录
    normalized_records = []
    miss_count = 0
    for r in aspect_records:
        main_aspect = normalize_text(r.get("main_aspect", "")) or "未标注"
        raw_sub = normalize_text(r.get("sub_aspect", "")) or "未细分"
        canonical = mapping_lookup.get((main_aspect, raw_sub))
        if not canonical:
            canonical = raw_sub
            miss_count += 1
        definition = definition_lookup.get((main_aspect, canonical), "")
        new_r = dict(r)
        new_r["raw_sub_aspect"] = raw_sub
        new_r["canonical_sub_aspect"] = canonical
        new_r["canonical_sub_aspect_definition"] = definition
        normalized_records.append(new_r)

    write_jsonl(normalized_out, normalized_records)
    print(f"\n[pipe5] 完成: 输入={len(aspect_records)}, 输出={len(normalized_records)}, 未命中映射={miss_count}")
    return {"mapping_records": final_mapping_records, "normalized_records": normalized_records}


if __name__ == "__main__":
    from pipe1_read_data import pipe1_read_data
    from pipe2_filter import pipe2_filter
    from pipe3_sample_dimensions import pipe3_sample_dimensions
    from pipe4_extract_aspects import pipe4_extract_aspects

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
        print(f"{stem}: normalized={len(norm_result['normalized_records'])}")
