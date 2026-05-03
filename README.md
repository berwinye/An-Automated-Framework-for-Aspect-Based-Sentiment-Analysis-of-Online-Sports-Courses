# An Automated Framework for Aspect-Based Sentiment Analysis of Online Sports Courses

An LLM-driven, modular pipeline that transforms raw student reviews of online sports courses into structured, multi-level sentiment analysis reports. The system automatically identifies quality dimensions, extracts fine-grained aspect–sentiment pairs, normalizes free-form sub-aspects into a canonical taxonomy, computes descriptive statistics, and produces a publication-ready PDF report with charts and narrative interpretation.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Quality Dimension Pool](#quality-dimension-pool)
- [Input / Output Specification](#input--output-specification)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Output Artifacts](#output-artifacts)
- [Methodology Details](#methodology-details)
- [Configuration](#configuration)

---

## Overview

Student reviews on MOOC platforms are rich but noisy. This framework converts them into actionable course-quality insights through a nine-stage pipeline:

1. **Filter** noisy, uninformative, or emotion-only reviews using rule-based heuristics combined with LLM classification.
2. **Sample & Identify** applicable quality dimensions from a literature-grounded pool by feeding stratified review samples to the LLM, which may also propose novel dimensions.
3. **Extract** aspect-level information and sentiment (polarity + intensity) from every valid review.
4. **Normalize** the free-form sub-aspects into a canonical schema via LLM-based clustering and mapping.
5. **Aggregate** statistics and generate per-sub-aspect and overall sentiment summaries using the LLM.
6. **Generate** a Markdown + PDF report containing statistical tables, visualisation charts, LLM-generated narrative analysis, and improvement recommendations.

The entire workflow is orchestrated by `main.py` and can process multiple courses in batch.

---

## Pipeline Architecture

```
student_review/*.jsonl
        │
        ▼
┌──────────────────┐
│ pipe1_read_data   │  Read & normalize JSONL input
└────────┬─────────┘
         ▼
┌──────────────────┐
│ pipe2_filter      │  Rule-based + LLM filtering (noise / emotion_only → removed)
└────────┬─────────┘
         ▼
┌──────────────────┐
│ pipe3_sample_     │  Stratified sampling → LLM selects applicable dimensions
│ dimensions        │  from the predefined pool (may create new ones)
└────────┬─────────┘
         ▼
┌──────────────────┐
│ pipe4_extract_    │  Per-review aspect extraction + sentiment analysis
│ aspects           │  (main_aspect, sub_aspect, sentiment, intensity)
└────────┬─────────┘
         ▼
┌──────────────────┐
│ pipe5_normalize_  │  LLM generates canonical sub-aspect schema per
│ subaspects        │  main_aspect, then maps raw sub-aspects to it
└────────┬─────────┘
         ▼
┌──────────────────┐
│ pipe6_statistics  │  Compute sentiment/intensity distributions per
│                   │  (main_aspect, canonical_sub_aspect) group
└────────┬─────────┘
         ▼
┌──────────────────┐
│ pipe7_subcat_     │  Aggregate comments per sub-aspect → LLM generates
│ evaluation        │  a narrative evaluation for each sub-aspect
└────────┬─────────┘
         ▼
┌──────────────────┐
│ pipe8_final_      │  Combine all sub-aspect evaluations + statistics →
│ analysis          │  LLM produces overall analysis, strengths,
│                   │  weaknesses, and recommendations
└────────┬─────────┘
         ▼
┌──────────────────┐
│ pipe9_generate_   │  Render Markdown report with charts (matplotlib)
│ pdf               │  and convert to PDF (pandoc / weasyprint)
└────────┬─────────┘
         ▼
   result/{course}/
   ├── {course}_report.md
   ├── {course}_report.pdf
   ├── charts/*.png
   └── pipe*_*.json(l)
```

---

## Quality Dimension Pool

A pool of **14 literature-grounded course quality dimensions** is pre-defined in `course_quality_dimensions_bilingual.json`. Each dimension includes a Chinese name (`point_cn`), an English name (`point_en`), a detailed Chinese explanation (`explanation`), and academic references. The dimensions cover:

| # | Dimension (EN) | Dimension (CN) |
|---|----------------|-----------------|
| 1 | Course goals and standards clarity | 课程目标与标准清晰性 |
| 2 | Content completeness and adequacy | 课程内容完整性与充分性 |
| 3 | Content relevance and practical usefulness | 课程内容相关性与实践价值 |
| 4 | Organization and structural coherence | 课程组织与结构连贯性 |
| 5 | Instructional clarity and teaching competence | 教学清晰度与教师教学能力 |
| 6 | Interaction and communication quality | 互动与沟通质量 |
| 7 | Assessment design and fairness | 考核设计与公平性 |
| 8 | Feedback timeliness and usefulness | 反馈及时性与有效性 |
| 9 | Workload and pacing appropriateness | 学习负担与节奏适切性 |
| 10 | Learning support and guidance | 学习支持与指导 |
| 11 | Technical usability and accessibility | 技术可用性与可达性 |
| 12 | Learner engagement and classroom climate | 学习参与度与课堂氛围 |
| 13 | Practice and application opportunities | 实践与应用机会 |
| 14 | Learning gains and capability development | 学习收获与能力发展 |

During **pipe3**, the LLM selects the subset of dimensions that are actually discussed by students. It is also allowed to propose new dimensions not in the pool, provided it supplies an explanation.

---

## Input / Output Specification

### Input

- **Directory**: `student_review/`
- **Format**: One JSONL file per course. Each line is a JSON object with at least:
  ```json
  {"content": "学生评论文本", "mark": 5, "time": "2024-01-01", "user": "user_id"}
  ```
  - `content` (required): The review text.
  - `mark` (optional): Rating score (1–5).
  - `time`, `user` (optional): Metadata.

### Output

- **Directory**: `result/{course_name}/` (the course name matches the input JSONL filename stem).
- Contains all intermediate pipeline outputs (JSONL/JSON), generated charts (PNG), and the final Markdown + PDF report.

---

## Project Structure

```
.
├── main.py                                  # Main entry point, orchestrates the full pipeline
├── llm.py                                   # LLM wrapper (Qwen via OpenAI-compatible API)
├── course_quality_dimensions_bilingual.json  # Predefined quality dimension pool (14 items)
│
├── pipe1_read_data.py                       # Stage 1: Read and normalize JSONL input
├── pipe2_filter.py                          # Stage 2: Rule + LLM review filtering
├── pipe3_sample_dimensions.py               # Stage 3: Stratified sampling + dimension identification
├── pipe4_extract_aspects.py                 # Stage 4: Aspect extraction + sentiment analysis
├── pipe5_normalize_subaspects.py            # Stage 5: Sub-aspect canonical normalization
├── pipe6_statistics.py                      # Stage 6: Statistical aggregation
├── pipe7_subcat_evaluation.py               # Stage 7: Per-sub-aspect LLM evaluation
├── pipe8_final_analysis.py                  # Stage 8: Final comprehensive LLM analysis
├── pipe9_generate_pdf.py                    # Stage 9: Markdown/chart/PDF report generation
│
├── student_review/                          # Input folder (JSONL files)
│   └── *.jsonl
├── result/                                  # Output folder (one subfolder per course)
│   └── {course_name}/
│       ├── pipe2_*.jsonl                    # Filtering results
│       ├── pipe3_identified_dimensions.json # Identified dimensions
│       ├── pipe4_*.jsonl                    # Extraction results
│       ├── pipe5_*.jsonl                    # Normalization results
│       ├── pipe6_*.json(l)                  # Statistics
│       ├── pipe7_subcat_evaluation.jsonl    # Sub-aspect evaluations
│       ├── pipe8_final_analysis.json        # Final analysis
│       ├── charts/*.png                     # Generated charts
│       ├── {course_name}_report.md          # Markdown report
│       └── {course_name}_report.pdf         # PDF report
│
├── compute_metrics.py                       # Evaluation metrics computation
├── generate_label_data.py                   # Label data generation for validation
├── generate_simple_report.py                # Simplified report generator
├── ablation1_main.py                        # Ablation study variant
└── README.md
```

---

## Installation

### Prerequisites

- **Python** ≥ 3.9
- **LLM API Key**: The project uses the Qwen model via the Alibaba DashScope API. Set your API key in `llm.py`:
  ```python
  API_KEY = "your-api-key-here"
  ```

### Python Dependencies

```bash
pip install openai matplotlib markdown weasyprint
```

- `openai` — OpenAI-compatible client for the Qwen API.
- `matplotlib` — Chart generation (rating distribution, sentiment bubble charts, priority matrices, etc.).
- `markdown` — Markdown-to-HTML conversion for PDF rendering.
- `weasyprint` (optional) — HTML-to-PDF conversion. Alternatively, `pandoc` + `xelatex` can be used.

For PDF generation, one of the following is required:
- **Option A**: `pandoc` + a TeX distribution (e.g., BasicTeX / MacTeX) with `xelatex`.
- **Option B**: `weasyprint` (install via `pip install weasyprint`; may require system-level dependencies).
- **Fallback**: If neither is available, an HTML report is generated that can be printed to PDF from a browser.

---

## Usage

### Process All Courses

```bash
python main.py
```

This reads all `.jsonl` files from `student_review/`, processes each through the full 9-stage pipeline, and writes results to `result/{course_name}/`.

### Process a Specific Course

```bash
python main.py 一生的健康锻炼
```

Pass the JSONL filename stem (without `.jsonl`) as a command-line argument.

### Run Individual Pipeline Stages

Each `pipe*.py` module has a `__main__` block for standalone execution:

```bash
python pipe2_filter.py      # Run only the filtering stage
python pipe4_extract_aspects.py  # Run stages 1–4
```

---

## Output Artifacts

### Intermediate Files (per course)

| File | Description |
|------|-------------|
| `pipe2_all_labeled.jsonl` | All reviews with filter labels (category, keep/remove, reason) |
| `pipe2_kept.jsonl` | Retained reviews after filtering |
| `pipe2_removed.jsonl` | Removed reviews (noise, emotion-only) |
| `pipe3_identified_dimensions.json` | LLM-identified quality dimensions, sample records, reasoning |
| `pipe4_comment_level.jsonl` | Per-comment extraction results (comment summary + aspect list) |
| `pipe4_aspect_level.jsonl` | Flattened aspect-level records (one row per aspect per comment) |
| `pipe5_subaspect_mapping.jsonl` | Canonical sub-aspect schemas and raw-to-canonical mappings |
| `pipe5_aspect_normalized.jsonl` | Aspect records with normalized `canonical_sub_aspect` |
| `pipe6_group_stats.jsonl` | Per-(main_aspect, sub_aspect) sentiment/intensity statistics |
| `pipe6_overview.json` | Overall statistics (total counts, distributions) |
| `pipe7_subcat_evaluation.jsonl` | LLM-generated narrative evaluation per sub-aspect |
| `pipe8_final_analysis.json` | Final comprehensive analysis (strengths, weaknesses, recommendations) |

### Final Report

| File | Description |
|------|-------------|
| `{course}_report.md` | Full Markdown report with tables, chart references, and narrative |
| `{course}_report.pdf` | Rendered PDF report |
| `charts/*.png` | Statistical charts (rating distribution, sentiment distribution, bubble charts, priority matrix, sub-aspect pie charts) |

### Charts Included in the Report

1. **Rating Distribution** — Bar chart of 1–5 star rating counts.
2. **Main Aspect Frequency** — Horizontal bar chart of how often each dimension is mentioned.
3. **Sentiment Distribution by Aspect** — Grouped bar chart (positive / negative / neutral / mixed per dimension).
4. **Sub-Aspect Pie Charts** — Pie charts showing sub-aspect composition within top dimensions.
5. **Sentiment Score Bubble Chart** — X = sentiment score (0–100), Y = intensity score, bubble size = mention count.
6. **Problem Priority Matrix** — X = mention frequency, Y = negativity rate; highlights high-priority improvement areas.

---

## Methodology Details

### Stage 2: Review Filtering

Filtering is a two-phase process:

1. **Rule-based pre-filtering**: Removes reviews that are empty, too short (< 10 characters), contain no meaningful characters, are pure punctuation/digits, or consist of a single repeated character.
2. **LLM classification** (batch mode, 20 reviews per batch): Classifies each remaining review into one of four categories:
   - `noise` — Gibberish, irrelevant, spam → **removed**
   - `emotion_only` — Pure sentiment without extractable information (e.g., "Great!") → **removed**
   - `general_feedback` — Basic valid feedback → **kept**
   - `informative_feedback` — Specific, detailed feedback → **kept**

Concurrency: Up to 50 parallel threads for high throughput. Conservative fallback: if a batch fails, reviews are kept.

### Stage 3: Stratified Sampling & Dimension Identification

- Reviews are split into long (above-average length) and short (at-or-below-average) groups.
- 7% of long reviews and 3% of short reviews are sampled (minimum 1 per group).
- The sampled reviews, together with the full dimension pool (all 14 `point_cn` + `explanation`), are sent to the LLM.
- The LLM selects applicable dimensions and may propose new ones (with explanations). Typically 4–10 dimensions are selected per course.

### Stage 4: Aspect Extraction & Sentiment Analysis

For each retained review, the LLM extracts zero or more aspect-level records, each containing:
- `main_aspect`: The quality dimension (preferably from the identified pool).
- `sub_aspect`: A free-form, specific sub-category.
- `sentiment`: `positive` / `negative` / `neutral` / `mixed`.
- `sentiment_intensity`: `low` / `medium` / `high`.
- `opinion`: A concise summary of the student's view on this aspect.
- `evidence_span`: The verbatim text span from the original review.

Concurrency: Up to 50 parallel threads; each review is processed individually.

### Stage 5: Sub-Aspect Normalization

Since `sub_aspect` values are free-form LLM outputs, they exhibit significant lexical variation. Normalization proceeds in two phases per main aspect:

1. **Schema generation**: The LLM examines all raw sub-aspects (with counts and sample opinions) and produces 3–8 canonical sub-aspect categories with definitions.
2. **Batch mapping**: All raw sub-aspects are mapped to their canonical counterparts (batched in groups of 50).

### Stage 6: Statistical Aggregation

For each `(main_aspect, canonical_sub_aspect)` pair:
- Sentiment distribution: counts of positive / negative / neutral / mixed.
- Intensity distribution: counts of low / medium / high.
- Derived metrics: positive rate, negative rate, negative-or-mixed count.
- Rating distribution (from original `mark` scores).

### Stage 7: Sub-Aspect Evaluation

For each sub-aspect group, up to 50 representative comments are selected (prioritising negative and high-intensity reviews) and sent to the LLM. The LLM outputs:
- An overall narrative summary of student feedback.
- Positive points with evidence.
- Negative points with evidence.
- Whether the issue is common (shared across many students).
- Attention level (high / medium / low).

### Stage 8: Final Comprehensive Analysis

All sub-aspect evaluations are aggregated by main aspect and combined with statistical data. The LLM produces:
- Executive summary.
- Strengths analysis (with supporting data).
- Weaknesses analysis (with suggestions).
- Per-dimension analysis.
- Data interpretation.
- Action recommendations (with urgency levels).
- Overall course rating: Excellent / Good / Average / Needs Improvement.

### Stage 9: Report Generation

A structured Markdown report is generated with:
- Course overview (rating, score, executive summary).
- Top 3 strengths and top 3 weaknesses (data-driven selection).
- Full sentiment statistics table.
- Improvement recommendations.
- Appendices: charts, complete data tables, low-evidence categories, representative quotes.

The Markdown is then converted to PDF via pandoc+xelatex or weasyprint. CJK font support is handled automatically.

### Scoring Formulas

**Overall Course Score (0–100)**:
```
For each aspect record i:
  s_i = {positive: 1, neutral: 0, negative: -1, mixed: -0.3}
  i_i = {high: 2, medium: 1, low: 0}
  score_i = s_i × i_i

avg = Σ(score_i) / n          (range: [-2, 2])
score = (avg + 2) / 4 × 100   (range: [0, 100])

Rating thresholds:
  Excellent ≥ 72 | Good ≥ 58 | Average ≥ 45 | Needs Improvement < 45
```

**Sentiment Score per Sub-Aspect (0–100)**:
```
S = clip((positive - negative - 0.3 × mixed) / total × 50 + 50, 0, 100)
```

**Intensity Score per Sub-Aspect (0–100)**:
```
I = (low × 0 + medium × 50 + high × 100) / total
```

---

## Configuration

Key parameters can be adjusted in the respective `pipe*.py` files:

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| `MODEL_NAME` | All pipe files | `qwen3-max` | LLM model identifier |
| `MAX_WORKERS` | pipe2, pipe4 | `50` | Max concurrent threads for LLM calls |
| `BATCH_SIZE` | pipe2 | `20` | Reviews per batch for LLM filtering |
| `MAX_RETRY` | All pipe files | `3` | Max retries for failed LLM calls |
| `LONG_SAMPLE_RATE` | pipe3 | `0.07` | Sampling rate for above-average-length reviews |
| `SHORT_SAMPLE_RATE` | pipe3 | `0.03` | Sampling rate for below-average-length reviews |
| `MAPPING_BATCH_SIZE` | pipe5 | `50` | Sub-aspects per mapping batch |
| `MAX_COMMENTS_PER_GROUP` | pipe7 | `50` | Max comments sent to LLM per sub-aspect evaluation |

### Checkpoint & Resume

All pipeline stages support checkpoint-based resumption. Intermediate results are persisted to disk after each batch/item. If the pipeline is interrupted, re-running `main.py` will skip already-completed items and continue from where it left off.