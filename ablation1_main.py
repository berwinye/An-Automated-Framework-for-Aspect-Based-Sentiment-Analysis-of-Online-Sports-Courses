"""
消融实验1 - 去掉 pipe3 动态大类别筛选

变更：
  - 不使用 LLM 动态筛选大类别，也不允许 LLM 自创新类别
  - 直接将 course_quality_dimensions_bilingual.json 中的全部大类别用于后续流程
  - 其余 pipe2/4/5/6/7/8/9 流程完全不变

输出目录: 消融1result/{filename_stem}/
处理课程: 课堂管理的方法与艺术, 现代工程制图（上）
"""

import json
import sys
import traceback
from pathlib import Path

from pipe1_read_data import pipe1_read_data
from pipe2_filter import pipe2_filter
from pipe4_extract_aspects import pipe4_extract_aspects
from pipe5_normalize_subaspects import pipe5_normalize_subaspects
from pipe6_statistics import pipe6_statistics
from pipe7_subcat_evaluation import pipe7_subcat_evaluation
from pipe8_final_analysis import pipe8_final_analysis
from pipe9_generate_pdf import pipe9_generate_pdf

INPUT_FOLDER = "student_review"
OUTPUT_FOLDER = "消融1result"
DIMENSIONS_FILE = "course_quality_dimensions_bilingual.json"

TARGET_COURSES = ["一生的健康锻炼"]


# =============================
# 消融1：替换 pipe3 的函数
# 直接使用全部大类别，不调用 LLM，不创建新类别
# =============================
def ablation1_all_dimensions(dimensions_file: str, output_dir: str) -> dict:
    """
    消融实验1 替代 pipe3：
    直接读取所有大类别，不做任何筛选，不调用 LLM，不创建新类别。
    返回与 pipe3 相同格式的字典，以保证后续 pipe4+ 可以无缝接入。
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "ablation1_all_dimensions.json"

    if out_file.exists():
        print(f"[ablation1-dim] 已存在，直接加载: {out_file}")
        with open(out_file, "r", encoding="utf-8") as f:
            return json.load(f)

    with open(dimensions_file, "r", encoding="utf-8") as f:
        dimensions = json.load(f)

    identified_dimensions = [
        {
            "point_cn": d["point_cn"],
            "point_en": d.get("point_en", ""),
            "explanation": d["explanation"],
            "is_new": False,
        }
        for d in dimensions
    ]
    dimension_names = [d["point_cn"] for d in identified_dimensions]

    result = {
        "identified_dimensions": identified_dimensions,
        "sample_records": [],
        "dimension_names": dimension_names,
        "llm_reasoning": "消融实验1：跳过动态筛选，使用全部大类别",
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[ablation1-dim] 使用全部 {len(dimension_names)} 个大类别: {dimension_names}")
    return result


# =============================
# 单门课程流程
# =============================
def run_ablation1_for_course(stem: str, records: list):
    output_dir = f"{OUTPUT_FOLDER}/{stem}"
    print(f"\n{'='*70}")
    print(f"[消融1] 开始处理课程: {stem}")
    print(f"输入评论数: {len(records)}")
    print(f"输出目录: {output_dir}")
    print(f"{'='*70}")

    # pipe2: 过滤（不变）
    print(f"\n[Step 2/9] 过滤无效评论...")
    filter_result = pipe2_filter(records, output_dir, stem)
    print(f"  保留: {len(filter_result['kept'])}, 删除: {len(filter_result['removed'])}")

    if not filter_result["kept"]:
        print(f"[WARN] {stem}: 过滤后无有效评论，跳过后续处理")
        return

    # 消融1 替代 pipe3：使用全部大类别，不筛选，不调 LLM
    print(f"\n[Step 3/9] [消融1] 使用全部大类别（跳过动态筛选）...")
    dim_result = ablation1_all_dimensions(DIMENSIONS_FILE, output_dir)
    print(f"  大类别数量: {len(dim_result['dimension_names'])}")

    if not dim_result["dimension_names"]:
        print(f"[WARN] {stem}: 大类别列表为空，跳过后续处理")
        return

    # pipe4: 信息抽取 + 情感分析（不变）
    print(f"\n[Step 4/9] 信息抽取 + 情感分析...")
    extract_result = pipe4_extract_aspects(
        filter_result["kept"],
        dim_result["dimension_names"],
        output_dir,
        stem,
    )
    print(f"  方面级记录: {len(extract_result['aspect_level'])}")

    if not extract_result["aspect_level"]:
        print(f"[WARN] {stem}: 信息抽取结果为空，跳过后续处理")
        return

    # pipe5: 小类别标准化（不变）
    print(f"\n[Step 5/9] 小类别标准化映射...")
    norm_result = pipe5_normalize_subaspects(
        extract_result["aspect_level"],
        output_dir,
        stem,
    )
    print(f"  标准化记录: {len(norm_result['normalized_records'])}")

    # pipe6: 统计（不变）
    print(f"\n[Step 6/9] 统计计算...")
    stats_result = pipe6_statistics(
        norm_result["normalized_records"],
        filter_result["kept"],
        output_dir,
        stem,
    )
    print(f"  大类别/小类别组合: {len(stats_result['group_stats'])}")

    # pipe7: 小类别 LLM 评价（不变）
    print(f"\n[Step 7/9] 小类别 LLM 评价...")
    eval_records = pipe7_subcat_evaluation(
        norm_result["normalized_records"],
        stats_result["group_stats"],
        output_dir,
        stem,
    )
    print(f"  完成 {len(eval_records)} 个小类别评价")

    # pipe8: 最终分析（不变）
    print(f"\n[Step 8/9] 最终综合分析...")
    final_analysis = pipe8_final_analysis(
        eval_records,
        stats_result["overall"],
        output_dir,
        stem,
    )
    print(f"  综合评级: {final_analysis.get('overall_rating', '未知')}")

    # pipe9: 生成报告（不变）
    print(f"\n[Step 9/9] 生成 Markdown + PDF 报告...")
    try:
        report_result = pipe9_generate_pdf(
            final_analysis,
            eval_records,
            stats_result["group_stats"],
            stats_result["overall"],
            output_dir,
            stem,
            identified_dimensions=dim_result.get("identified_dimensions", []),
            kept_count=len(filter_result["kept"]),
            normalized_records=norm_result.get("normalized_records", []),
        )
        print(f"  Markdown: {report_result['markdown_path']}")
        if report_result["pdf_generated"]:
            print(f"  PDF: {report_result['pdf_path']}")
        else:
            print(f"  PDF 生成失败，Markdown 已保存: {output_dir}/{stem}_report.md")
    except Exception as e:
        print(f"  [WARN] pipe9 报告生成异常（不影响已完成的分析）: {e}")

    print(f"\n✅ [消融1] {stem} 处理完成！输出目录: {output_dir}")


# =============================
# 入口
# =============================
def main():
    print("=" * 70)
    print("消融实验1 - 去掉 pipe3 动态大类别筛选，使用全部大类别")
    print("=" * 70)

    print(f"\n[Step 1/9] 读取输入数据: {INPUT_FOLDER}/")
    all_data = pipe1_read_data(INPUT_FOLDER)

    if not all_data:
        print(f"[ERROR] 未在 {INPUT_FOLDER}/ 中找到任何 JSONL 文件")
        sys.exit(1)

    # 只保留目标课程
    target_data = {k: v for k, v in all_data.items() if k in TARGET_COURSES}
    missing = [c for c in TARGET_COURSES if c not in all_data]
    if missing:
        print(f"[WARN] 以下课程文件未找到: {missing}")
        print(f"可用课程: {list(all_data.keys())}")

    if not target_data:
        print("[ERROR] 目标课程均未找到，退出")
        sys.exit(1)

    print(f"将处理以下课程: {list(target_data.keys())}")

    success_list = []
    fail_list = []

    for stem, records in target_data.items():
        try:
            run_ablation1_for_course(stem, records)
            success_list.append(stem)
        except KeyboardInterrupt:
            print("\n[INFO] 用户中断，退出")
            break
        except Exception as e:
            print(f"\n[ERROR] {stem} 处理失败: {e}")
            traceback.print_exc()
            fail_list.append((stem, str(e)))

    print(f"\n{'='*70}")
    print("消融1运行总结")
    print(f"{'='*70}")
    print(f"成功: {len(success_list)} 个课程 - {success_list}")
    if fail_list:
        print(f"失败: {len(fail_list)} 个课程")
        for stem, err in fail_list:
            print(f"  - {stem}: {err}")


if __name__ == "__main__":
    main()
