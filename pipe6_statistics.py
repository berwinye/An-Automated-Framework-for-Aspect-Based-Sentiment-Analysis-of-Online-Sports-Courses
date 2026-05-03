import json
from pathlib import Path
from collections import defaultdict, Counter

from llm import normalize_text


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pipe6_statistics(
    normalized_records: list,
    kept_records: list,
    output_dir: str,
    filename_stem: str,
) -> dict:
    """
    计算统计数据：
    - 总体统计（评分分布、保留/删除数量）
    - 每个大类别的统计
    - 每个大类别下每个小类别的统计（情感分布、强度分布）
    返回 {"overall": {...}, "group_stats": [...]}
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_out = str(out_dir / "pipe6_group_stats.jsonl")
    overview_out = str(out_dir / "pipe6_overview.json")

    # 总体统计
    mark_counter = Counter(r.get("mark") for r in kept_records)
    total_kept = len(kept_records)

    # 按大类别+小类别分组
    grouped = defaultdict(list)
    for r in normalized_records:
        main_aspect = normalize_text(r.get("main_aspect", "")) or "未标注"
        canonical_sub = normalize_text(r.get("canonical_sub_aspect", "")) or "未细分"
        grouped[(main_aspect, canonical_sub)].append(r)

    # 每个大类别的统计
    main_aspect_counter = Counter(
        normalize_text(r.get("main_aspect", "")) or "未标注"
        for r in normalized_records
    )

    group_stats = []
    for (main_aspect, canonical_sub), items in grouped.items():
        sent_counter = Counter(
            normalize_text(x.get("sentiment", "")).lower() for x in items
        )
        intensity_counter = Counter(
            normalize_text(x.get("sentiment_intensity", "")).lower() for x in items
        )
        mark_dist = Counter(x.get("mark") for x in items)

        # 正面率 / 负面率
        total = len(items)
        positive = sent_counter.get("positive", 0)
        negative = sent_counter.get("negative", 0)
        neutral = sent_counter.get("neutral", 0)
        mixed = sent_counter.get("mixed", 0)

        record = {
            "main_aspect": main_aspect,
            "canonical_sub_aspect": canonical_sub,
            "total_count": total,
            "positive_count": positive,
            "negative_count": negative,
            "neutral_count": neutral,
            "mixed_count": mixed,
            "negative_or_mixed_count": negative + mixed,
            "positive_rate": round(positive / total, 4) if total else 0,
            "negative_rate": round(negative / total, 4) if total else 0,
            "low_intensity_count": intensity_counter.get("low", 0),
            "medium_intensity_count": intensity_counter.get("medium", 0),
            "high_intensity_count": intensity_counter.get("high", 0),
            "mark_distribution": {str(k): v for k, v in sorted(mark_dist.items(), key=lambda x: (x[0] is None, x[0]))},
        }
        group_stats.append(record)

    # 按总数降序排序
    group_stats.sort(key=lambda x: (
        -x["total_count"],
        -x["negative_or_mixed_count"],
        x["main_aspect"],
        x["canonical_sub_aspect"],
    ))

    write_jsonl(stats_out, group_stats)

    # 总体概况
    overall = {
        "filename_stem": filename_stem,
        "total_kept_count": total_kept,
        "total_aspect_records": len(normalized_records),
        "mark_distribution": {str(k): v for k, v in sorted(mark_counter.items(), key=lambda x: (x[0] is None, x[0]))},
        "main_aspect_distribution": dict(main_aspect_counter.most_common()),
        "unique_main_aspects": len(main_aspect_counter),
        "unique_sub_aspects": len(grouped),
    }

    with open(overview_out, "w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)

    print(f"[pipe6] 统计完成: {len(group_stats)} 个大类别/小类别组合")
    print(f"[pipe6] 大类别分布: {dict(main_aspect_counter.most_common())}")
    return {"overall": overall, "group_stats": group_stats}


if __name__ == "__main__":
    from pipe1_read_data import pipe1_read_data
    from pipe2_filter import pipe2_filter
    from pipe3_sample_dimensions import pipe3_sample_dimensions
    from pipe4_extract_aspects import pipe4_extract_aspects
    from pipe5_normalize_subaspects import pipe5_normalize_subaspects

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
        print(f"{stem}: {len(stats_result['group_stats'])} 个组合")
