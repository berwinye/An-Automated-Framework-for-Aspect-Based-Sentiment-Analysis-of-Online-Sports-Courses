"""
通用课程评价分析系统 - 主流程

Pipeline:
  pipe1: 读取输入数据
  pipe2: 过滤无效评论（规则 + LLM）
  pipe3: 抽样 + LLM 识别适用大类别
  pipe4: 信息抽取 + 情感分析
  pipe5: 小类别标准化映射
  pipe6: 统计计算
  pipe7: 小类别 LLM 评价
  pipe8: 最终 LLM 综合分析
  pipe9: 生成 Markdown + PDF 报告

输入: student_review/ 文件夹（JSONL 文件）
输出: result/{filename_stem}/ 文件夹
"""

import sys
import traceback
from pathlib import Path

from pipe1_read_data import pipe1_read_data
from pipe2_filter import pipe2_filter
from pipe3_sample_dimensions import pipe3_sample_dimensions
from pipe4_extract_aspects import pipe4_extract_aspects
from pipe5_normalize_subaspects import pipe5_normalize_subaspects
from pipe6_statistics import pipe6_statistics
from pipe7_subcat_evaluation import pipe7_subcat_evaluation
from pipe8_final_analysis import pipe8_final_analysis
from pipe9_generate_pdf import pipe9_generate_pdf

INPUT_FOLDER = "student_review"
OUTPUT_FOLDER = "result"
DIMENSIONS_FILE = "course_quality_dimensions_bilingual.json"


def run_pipeline_for_course(stem: str, records: list):
    output_dir = f"{OUTPUT_FOLDER}/{stem}"
    print(f"\n{'='*70}")
    print(f"开始处理课程: {stem}")
    print(f"输入评论数: {len(records)}")
    print(f"输出目录: {output_dir}")
    print(f"{'='*70}")

    # pipe2: 过滤
    print(f"\n[Step 2/9] 过滤无效评论...")
    filter_result = pipe2_filter(records, output_dir, stem)
    print(f"  保留: {len(filter_result['kept'])}, 删除: {len(filter_result['removed'])}")

    if not filter_result["kept"]:
        print(f"[WARN] {stem}: 过滤后无有效评论，跳过后续处理")
        return

    # pipe3: 抽样 + 识别大类别
    print(f"\n[Step 3/9] 抽样并识别适用大类别...")
    dim_result = pipe3_sample_dimensions(
        filter_result["kept"],
        DIMENSIONS_FILE,
        output_dir,
        stem,
    )
    print(f"  识别到 {len(dim_result['dimension_names'])} 个大类别: {dim_result['dimension_names']}")

    if not dim_result["dimension_names"]:
        print(f"[WARN] {stem}: 未识别到任何大类别，跳过后续处理")
        return

    # pipe4: 信息抽取 + 情感分析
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

    # pipe5: 小类别标准化
    print(f"\n[Step 5/9] 小类别标准化映射...")
    norm_result = pipe5_normalize_subaspects(
        extract_result["aspect_level"],
        output_dir,
        stem,
    )
    print(f"  标准化记录: {len(norm_result['normalized_records'])}")

    # pipe6: 统计
    print(f"\n[Step 6/9] 统计计算...")
    stats_result = pipe6_statistics(
        norm_result["normalized_records"],
        filter_result["kept"],
        output_dir,
        stem,
    )
    print(f"  大类别/小类别组合: {len(stats_result['group_stats'])}")

    # pipe7: 小类别 LLM 评价
    print(f"\n[Step 7/9] 小类别 LLM 评价...")
    eval_records = pipe7_subcat_evaluation(
        norm_result["normalized_records"],
        stats_result["group_stats"],
        output_dir,
        stem,
    )
    print(f"  完成 {len(eval_records)} 个小类别评价")

    # pipe8: 最终分析
    print(f"\n[Step 8/9] 最终综合分析...")
    final_analysis = pipe8_final_analysis(
        eval_records,
        stats_result["overall"],
        output_dir,
        stem,
    )
    print(f"  综合评级: {final_analysis.get('overall_rating', '未知')}")

    # pipe9: 生成报告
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

    print(f"\n✅ {stem} 处理完成！输出目录: {output_dir}")


def main():
    print("=" * 70)
    print("通用课程评价分析系统")
    print("=" * 70)

    # pipe1: 读取数据
    print(f"\n[Step 1/9] 读取输入数据: {INPUT_FOLDER}/")
    all_data = pipe1_read_data(INPUT_FOLDER)

    if not all_data:
        print(f"[ERROR] 未在 {INPUT_FOLDER}/ 中找到任何 JSONL 文件")
        sys.exit(1)

    print(f"找到 {len(all_data)} 个课程文件: {list(all_data.keys())}")

    # 支持命令行参数指定特定课程
    if len(sys.argv) > 1:
        target_stems = sys.argv[1:]
        filtered_data = {k: v for k, v in all_data.items() if k in target_stems}
        if not filtered_data:
            print(f"[ERROR] 未找到指定课程: {target_stems}")
            print(f"可用课程: {list(all_data.keys())}")
            sys.exit(1)
        all_data = filtered_data
        print(f"按命令行参数，只处理: {list(all_data.keys())}")

    # 逐个处理每门课程
    success_list = []
    fail_list = []

    for stem, records in all_data.items():
        try:
            run_pipeline_for_course(stem, records)
            success_list.append(stem)
        except KeyboardInterrupt:
            print("\n[INFO] 用户中断，退出")
            break
        except Exception as e:
            print(f"\n[ERROR] {stem} 处理失败: {e}")
            traceback.print_exc()
            fail_list.append((stem, str(e)))

    # 总结
    print(f"\n{'='*70}")
    print("运行总结")
    print(f"{'='*70}")
    print(f"成功: {len(success_list)} 个课程 - {success_list}")
    if fail_list:
        print(f"失败: {len(fail_list)} 个课程")
        for stem, err in fail_list:
            print(f"  - {stem}: {err}")


if __name__ == "__main__":
    main()
