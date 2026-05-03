import json
import os
import subprocess
from pathlib import Path
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def normalize_text(text) -> str:
    if not text:
        return ""
    return str(text).strip()


# CJK 字体文件路径候选（按优先级）
_CJK_FONT_PATHS = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def _find_cjk_font_path() -> str:
    """返回第一个存在的 CJK 字体文件路径，找不到返回空字符串"""
    for p in _CJK_FONT_PATHS:
        if os.path.exists(p):
            return p
    return ""


def _setup_matplotlib_font():
    """通过字体文件路径直接加载 CJK 字体，避免按字体名查找失败"""
    plt.rcParams["axes.unicode_minus"] = False
    font_path = _find_cjk_font_path()
    if font_path:
        fm.fontManager.addfont(font_path)
        prop = fm.FontProperties(fname=font_path)
        font_name = prop.get_name()
        plt.rcParams["font.family"] = [font_name, "sans-serif"]
        return font_name
    print("[pipe9] 未找到 CJK 字体文件，图表中文可能显示为方块")
    return None


# =========================
# 情感评分计算
# =========================
def compute_sentiment_score(group_stat: dict) -> dict:
    """
    计算两个维度的情感得分（均为 0-100 整数）。

    情感得分（S）:
        S = clip((positive - negative - 0.3×mixed) / total × 50 + 50, 0, 100)
        100=全员积极 / 50=中立或正负相抵 / 0=全员消极
        mixed 按 0.3 系数计入负面（混合评价意味着存在一定问题）。

    强度得分（I）:
        I = (low×0 + medium×50 + high×100) / total
        0=全员轻微 / 50=全员中等 / 100=全员强烈
    """
    total = group_stat.get("total_count", 0)
    if total == 0:
        return {"sentiment_score": 50, "intensity_score": 50}

    pos = group_stat.get("positive_count", 0)
    neg = group_stat.get("negative_count", 0)
    mix = group_stat.get("mixed_count", 0)
    low = group_stat.get("low_intensity_count", 0)
    med = group_stat.get("medium_intensity_count", 0)
    high = group_stat.get("high_intensity_count", 0)

    raw_s = (pos - neg - 0.3 * mix) / total
    sentiment_score = int(min(100, max(0, round(raw_s * 50 + 50))))
    intensity_score = int(round((low * 0 + med * 50 + high * 100) / total))
    return {"sentiment_score": sentiment_score, "intensity_score": intensity_score}


def score_bar(score: float, width: int = 5) -> str:
    """生成 0-100 分的可视化进度条，如 ■■■□□（使用 CJK 字体通用字符）"""
    filled = max(0, min(width, round(score / 100 * width)))
    return "■" * filled + "□" * (width - filled)


def _agg_stats(subs: list) -> dict:
    """聚合一组 group_stats 记录的统计数据"""
    return {
        "total_count": sum(s["total_count"] for s in subs),
        "positive_count": sum(s["positive_count"] for s in subs),
        "negative_count": sum(s["negative_count"] for s in subs),
        "neutral_count": sum(s["neutral_count"] for s in subs),
        "mixed_count": sum(s["mixed_count"] for s in subs),
        "low_intensity_count": sum(s.get("low_intensity_count", 0) for s in subs),
        "medium_intensity_count": sum(s.get("medium_intensity_count", 0) for s in subs),
        "high_intensity_count": sum(s.get("high_intensity_count", 0) for s in subs),
    }


_SENT_VAL  = {"positive": 1.0, "neutral": 0.0, "negative": -1.0, "mixed": -0.3}
_INTENS_VAL = {"high": 2.0, "medium": 1.0, "low": 0.0}


def _compute_overall_rating(normalized_records: list) -> tuple:
    """
    基于逐条记录的 情感×强烈程度 乘积均值计算综合评级。

    综合得分公式（逐条）：
      s_i = 积极→1 | 中立→0 | 消极→-1 | 混合→-0.3
      i_i = 强烈→2 | 中等→1 | 轻微→0
      score_i = s_i × i_i          每条得分范围 [-2, 2]
      avg   = sum(score_i) / n      均值范围 [-2, 2]
      score(0-100) = (avg + 2) / 4 × 100

    评级阈值：优秀 ≥ 72 | 良好 ≥ 58 | 中等 ≥ 45 | 需改进 < 45
    返回 (rating_str, score_0_100)
    """
    if not normalized_records:
        return "中等", 50.0
    total = 0
    weighted_sum = 0.0
    for r in normalized_records:
        s = _SENT_VAL.get(r.get("sentiment", "neutral"), 0.0)
        i = _INTENS_VAL.get(r.get("sentiment_intensity", "low"), 0.0)
        weighted_sum += s * i
        total += 1
    if total == 0:
        return "中等", 50.0
    avg = weighted_sum / total
    score = round((avg + 2.0) / 4.0 * 100, 1)
    score = max(0.0, min(100.0, score))
    if score >= 72:
        rating = "优秀"
    elif score >= 58:
        rating = "良好"
    elif score >= 45:
        rating = "中等"
    else:
        rating = "需改进"
    return rating, score


def _smart_annotate(ax, points, fontsize=6.5):
    """
    智能标注：只显示不重叠的标签，优先展示高优先级（priority 越大越优先）的点。
    points: [(x, y, label, priority), ...]
    先尝试 adjustText；不可用时用碰撞检测回退方案。
    """
    if not points:
        return
    sorted_pts = sorted(points, key=lambda p: -p[3])

    # 方案 A：adjustText（如已安装）
    try:
        from adjustText import adjust_text
        texts = [
            ax.annotate(lbl, (x, y), fontsize=fontsize,
                        ha="center", va="bottom",
                        textcoords="offset points", xytext=(0, 4))
            for x, y, lbl, _ in sorted_pts
        ]
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.5))
        return
    except ImportError:
        pass

    # 方案 B：碰撞检测（按优先级依次放置，跳过与已放置标签距离过近的点）
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_span = max(xlim[1] - xlim[0], 1)
    y_span = max(ylim[1] - ylim[0], 1)
    placed = []  # (norm_x, norm_y)

    for x, y, lbl, _ in sorted_pts:
        nx, ny = (x - xlim[0]) / x_span, (y - ylim[0]) / y_span
        too_close = any(
            abs(nx - px) < 0.09 and abs(ny - py) < 0.09
            for px, py in placed
        )
        if not too_close:
            ax.annotate(lbl, (x, y), fontsize=fontsize,
                        ha="center", va="bottom",
                        textcoords="offset points", xytext=(0, 4))
            placed.append((nx, ny))


# =========================
# 图表生成
# =========================
def generate_charts(group_stats: list, overall_stats: dict, charts_dir: Path) -> dict:
    """生成统计图表，返回 {chart_name: file_path} 字典"""
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = {}

    if not HAS_MATPLOTLIB:
        print("[pipe9] matplotlib 不可用，跳过图表生成")
        return chart_paths

    _setup_matplotlib_font()

    # 1. 评分分布图
    mark_dist = overall_stats.get("mark_distribution", {})
    if mark_dist:
        marks = []
        counts = []
        for k in sorted(mark_dist.keys(), key=lambda x: int(x) if x.isdigit() else 0):
            marks.append(f"{k}分")
            counts.append(mark_dist[k])

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(marks, counts, color=["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"])
        ax.set_title("评论评分分布", fontsize=14, pad=12)
        ax.set_xlabel("评分", fontsize=11)
        ax.set_ylabel("评论数量", fontsize=11)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    str(count), ha="center", va="bottom", fontsize=10)
        plt.tight_layout()
        path = charts_dir / "chart_mark_distribution.png"
        plt.savefig(str(path), dpi=120, bbox_inches="tight")
        plt.close()
        chart_paths["mark_distribution"] = str(path)

    # 2. 大类别频次分布图
    main_aspect_dist = overall_stats.get("main_aspect_distribution", {})
    if main_aspect_dist:
        items = sorted(main_aspect_dist.items(), key=lambda x: -x[1])[:12]
        labels = [x[0] for x in items]
        values = [x[1] for x in items]
        # 截断过长的标签
        labels = [l if len(l) <= 10 else l[:9] + "…" for l in labels]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(labels[::-1], values[::-1], color="#3498db")
        ax.set_title("各大类别评论频次", fontsize=14, pad=12)
        ax.set_xlabel("评论条数", fontsize=11)
        for bar, val in zip(bars, values[::-1]):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontsize=9)
        plt.tight_layout()
        path = charts_dir / "chart_main_aspect_freq.png"
        plt.savefig(str(path), dpi=120, bbox_inches="tight")
        plt.close()
        chart_paths["main_aspect_freq"] = str(path)

    # 3. 情感分布图（气泡图 / 堆叠图，按大类别）
    by_main = defaultdict(lambda: {"positive": 0, "negative": 0, "neutral": 0, "mixed": 0})
    for r in group_stats:
        ma = r["main_aspect"]
        by_main[ma]["positive"] += r["positive_count"]
        by_main[ma]["negative"] += r["negative_count"]
        by_main[ma]["neutral"] += r["neutral_count"]
        by_main[ma]["mixed"] += r["mixed_count"]

    items = sorted(by_main.items(), key=lambda x: -(x[1]["positive"] + x[1]["negative"] + x[1]["neutral"] + x[1]["mixed"]))[:10]
    if items:
        labels = [x[0] if len(x[0]) <= 10 else x[0][:9] + "…" for x in items]
        pos_vals = [items[i][1]["positive"] for i in range(len(items))]
        neg_vals = [items[i][1]["negative"] for i in range(len(items))]
        neu_vals = [items[i][1]["neutral"] for i in range(len(items))]
        mix_vals = [items[i][1]["mixed"] for i in range(len(items))]

        x = range(len(labels))
        fig, ax = plt.subplots(figsize=(11, 5))
        width = 0.2
        ax.bar([i - 1.5 * width for i in x], pos_vals, width, label="积极", color="#2ecc71")
        ax.bar([i - 0.5 * width for i in x], neg_vals, width, label="消极", color="#e74c3c")
        ax.bar([i + 0.5 * width for i in x], neu_vals, width, label="中立", color="#95a5a6")
        ax.bar([i + 1.5 * width for i in x], mix_vals, width, label="混合", color="#f39c12")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.set_title("各大类别情感分布", fontsize=14, pad=12)
        ax.set_ylabel("评论条数", fontsize=11)
        ax.legend(fontsize=9)
        plt.tight_layout()
        path = charts_dir / "chart_sentiment_by_aspect.png"
        plt.savefig(str(path), dpi=120, bbox_inches="tight")
        plt.close()
        chart_paths["sentiment_by_aspect"] = str(path)

    # 4. 每个大类别下小类别的数量饼图（只做前5个大类别）
    by_main_sub = defaultdict(list)
    for r in group_stats:
        by_main_sub[r["main_aspect"]].append((r["canonical_sub_aspect"], r["total_count"]))

    top_mains = sorted(by_main_sub.keys(),
                       key=lambda m: -sum(v for _, v in by_main_sub[m]))[:4]
    if len(top_mains) >= 2:
        n_cols = 2
        n_rows = (len(top_mains) + 1) // 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
        if n_rows == 1:
            axes = [axes]
        axes_flat = [ax for row in axes for ax in (row if hasattr(row, '__iter__') else [row])]

        for i, main_aspect in enumerate(top_mains):
            subs = sorted(by_main_sub[main_aspect], key=lambda x: -x[1])[:8]
            sub_labels = [s[0] if len(s[0]) <= 8 else s[0][:7] + "…" for s in subs]
            sub_values = [s[1] for s in subs]
            ax = axes_flat[i]
            ax.pie(sub_values, labels=sub_labels, autopct="%1.0f%%",
                   startangle=90, textprops={"fontsize": 8})
            title = main_aspect if len(main_aspect) <= 12 else main_aspect[:11] + "…"
            ax.set_title(title, fontsize=10, pad=8)

        # 隐藏多余的子图
        for j in range(len(top_mains), len(axes_flat)):
            axes_flat[j].set_visible(False)

        plt.suptitle("各大类别下小类别分布", fontsize=13, y=1.01)
        plt.tight_layout()
        path = charts_dir / "chart_subaspect_pie.png"
        plt.savefig(str(path), dpi=120, bbox_inches="tight")
        plt.close()
        chart_paths["subaspect_pie"] = str(path)

    # 5. 情感得分气泡图（按小类别着色 + 图例，不在气泡上写字）
    if group_stats:
        all_subs_ss = [r["canonical_sub_aspect"] for r in group_stats]
        n_ss = len(all_subs_ss)
        cmap_ss = plt.cm.get_cmap("tab20", max(n_ss, 1))
        color_map_ss = {s: cmap_ss(i / max(n_ss - 1, 1)) for i, s in enumerate(all_subs_ss)}

        fig, ax = plt.subplots(figsize=(12, 7))
        for r in group_stats:
            s = compute_sentiment_score(r)
            bubble_size = max(40, r["total_count"] * 5)
            ax.scatter(
                s["sentiment_score"], s["intensity_score"],
                s=bubble_size, color=color_map_ss[r["canonical_sub_aspect"]],
                alpha=0.80, edgecolors="white", linewidths=0.8,
                label=r["canonical_sub_aspect"],
            )

        ax.axvline(x=50, color="#aaa", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.axhline(y=50, color="#aaa", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_xlim(-2, 108)
        ax.set_ylim(-5, 110)
        ax.set_xlabel("情感得分（0=全消极 / 50=中立 / 100=全积极）", fontsize=10)
        ax.set_ylabel("情感强度得分（0=轻微 / 50=中等 / 100=强烈）", fontsize=10)
        ax.set_title("各小类别情感得分分布图\n（气泡大小 = 评论数量；右上=强烈积极，左下=轻微消极）",
                     fontsize=12, pad=10)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0,
                  fontsize=7, ncol=1, framealpha=0.85, title="小类别", title_fontsize=8)
        plt.tight_layout(rect=[0, 0, 0.78, 1])
        path = charts_dir / "chart_sentiment_scores.png"
        plt.savefig(str(path), dpi=130, bbox_inches="tight")
        plt.close()
        chart_paths["sentiment_scores"] = str(path)

    # 6. 问题优先级矩阵（按小类别着色 + 图例，不在气泡上写字）
    if group_stats:
        all_subs_pm = [r["canonical_sub_aspect"] for r in group_stats if r["total_count"] > 0]
        n_pm = len(all_subs_pm)
        cmap_pm2 = plt.cm.get_cmap("tab20", max(n_pm, 1))
        color_map_pm2 = {s: cmap_pm2(i / max(n_pm - 1, 1)) for i, s in enumerate(all_subs_pm)}

        fig, ax = plt.subplots(figsize=(12, 7))
        for r in group_stats:
            total = r["total_count"]
            if total == 0:
                continue
            neg_rate = (r["negative_count"] + 0.5 * r["mixed_count"]) / total * 100
            bubble = max(50, total * 5)
            ax.scatter(total, neg_rate, s=bubble,
                       color=color_map_pm2[r["canonical_sub_aspect"]], alpha=0.80,
                       edgecolors="white", linewidths=0.8,
                       label=r["canonical_sub_aspect"])

        ax.axhline(y=20, color="#e74c3c", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_xlabel("提及频次（评论条数）", fontsize=10)
        ax.set_ylabel("消极程度（消极率 + 0.5*混合率，%）", fontsize=10)
        ax.set_title("小类别问题优先级矩阵\n（右上=高频高负面最需优先改进；红色虚线=20%消极基准）",
                     fontsize=12, pad=10)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0,
                  fontsize=7, ncol=1, framealpha=0.85, title="小类别", title_fontsize=8)
        plt.tight_layout(rect=[0, 0, 0.78, 1])
        path = charts_dir / "chart_priority_matrix.png"
        plt.savefig(str(path), dpi=130, bbox_inches="tight")
        plt.close()
        chart_paths["priority_matrix"] = str(path)

    print(f"[pipe9] 生成图表 {len(chart_paths)} 张: {list(chart_paths.keys())}")
    return chart_paths


# =========================
# Markdown 生成
# =========================
def generate_markdown(
    final_analysis: dict,
    eval_records: list,
    group_stats: list,
    overall_stats: dict,
    chart_paths: dict,
    output_dir: Path,
    filename_stem: str,
    identified_dimensions: list = None,
    kept_count: int = 0,
    normalized_records: list = None,
) -> str:
    # ── 辅助函数 & 评分公式 ────────────────────────────────────────
    LOW_EV = max(5, round(kept_count * 0.05)) if kept_count > 0 else 5
    course_name = filename_stem
    total_kept = overall_stats.get("total_kept_count", 0)
    overall_rating, overall_score = _compute_overall_rating(normalized_records or [])

    def pct(n, total):
        return f"{n / total * 100:.0f}%" if total else "0%"

    def img(key, alt):
        if key in chart_paths:
            rel = os.path.relpath(chart_paths[key], str(output_dir))
            return f"![{alt}]({rel})\n"
        return ""

    def _sv(sub):
        """情感分 = (积极×1 + 消极×(-1) + 混合×(-0.3)) / 总数"""
        t = max(sub["total_count"], 1)
        return round((sub["positive_count"] - sub["negative_count"]
                      - 0.3 * sub.get("mixed_count", 0)) / t, 2)

    def _iv(sub):
        """强烈程度 = (强烈×2 + 中等×1) / 总数"""
        t = max(sub["total_count"], 1)
        return round((sub.get("high_intensity_count", 0) * 2
                      + sub.get("medium_intensity_count", 0)) / t, 2)

    # ── 数据组织 ─────────────────────────────────────────────────
    by_main_gs = defaultdict(list)
    for r in group_stats:
        by_main_gs[r["main_aspect"]].append(r)

    # 按小类别分组逐条记录，用于精确计算 E[s_i × i_i]
    _sub_recs: dict = defaultdict(list)
    for r in (normalized_records or []):
        _sub_recs[(r.get("main_aspect", ""), r.get("canonical_sub_aspect", ""))].append(r)

    def _exact_si_score(sub) -> float:
        """精确计算该小类别的 E[s_i × i_i]，即逐条情感×强度均值"""
        key = (sub["main_aspect"], sub["canonical_sub_aspect"])
        recs = _sub_recs.get(key, [])
        if not recs:
            return 0.0
        return sum(_SENT_VAL.get(r.get("sentiment", "neutral"), 0.0)
                   * _INTENS_VAL.get(r.get("sentiment_intensity", "low"), 0.0)
                   for r in recs) / len(recs)

    def _strength_pri(sub):
        """优势优先级：E[s×i] 越高越靠前，乘以条数保证量纲一致"""
        return sub["total_count"] * _exact_si_score(sub)

    def _weakness_pri(sub):
        """不足优先级：E[s×i] 越低（越负）越靠前，取负使排序统一"""
        return sub["total_count"] * (-_exact_si_score(sub))

    eval_lookup = {(r["main_aspect"], r["canonical_sub_aspect"]): r for r in eval_records}

    high_ev_gs = [r for r in group_stats if r["total_count"] >= LOW_EV]
    low_ev_gs  = [r for r in group_stats if r["total_count"] <  LOW_EV]

    sorted_mains = sorted(by_main_gs.items(),
                          key=lambda x: -sum(s["total_count"] for s in x[1]))

    def _pick(pool, pri_fn, n=3):
        """若 pool < n，从 group_stats 全量补充至 n；总数不足则全放"""
        seen = {(s["main_aspect"], s["canonical_sub_aspect"]) for s in pool}
        for s in sorted(group_stats, key=pri_fn, reverse=True):
            if len(pool) >= n:
                break
            k = (s["main_aspect"], s["canonical_sub_aspect"])
            if k not in seen:
                pool.append(s)
                seen.add(k)
        return pool[:n] if len(pool) >= n else pool[:]

    str_pool = sorted([s for s in high_ev_gs if _sv(s) > 0], key=_strength_pri, reverse=True)
    strength_list = str_pool[:3] if len(str_pool) >= 3 else _pick(str_pool, _strength_pri)

    str_keys = {(s["main_aspect"], s["canonical_sub_aspect"]) for s in strength_list}
    wk_pool = sorted(
        [s for s in high_ev_gs if _sv(s) < 0 and (s["main_aspect"], s["canonical_sub_aspect"]) not in str_keys],
        key=_weakness_pri, reverse=True)
    weakness_list = wk_pool[:3] if len(wk_pool) >= 3 else _pick(wk_pool, _weakness_pri)

    lines = []

    # ════════════════════════════════════════════════════════════
    # 正文
    # ════════════════════════════════════════════════════════════
    lines += [
        f"# {course_name}",
        "",
        "<div class='report-subtitle'>基于学生评论的课程评价报告</div>",
        "",
        "---",
        "",
    ]

    # ── 一、课程总体概述 ─────────────────────────────────────────
    lines += [
        "## 一、课程总体概述",
        "",
        f"**有效评论数**：{total_kept} 条　　**综合评级**：{overall_rating}　　**综合得分**：{overall_score}/100",
        "",
        f"> <small>综合得分 = Σ(s_i × i_i) ÷ n，归一化至 0–100。"
        f"每条记录：s_i = 积极→1 | 中立→0 | 消极→-1 | 混合→-0.3；"
        f"i_i = 强烈→2 | 中等→1 | 轻微→0；逐条相乘后求均值，范围 [-2, 2]，"
        f"映射公式：得分 = (均值 + 2) ÷ 4 × 100。"
        f"阈值：优秀 ≥ 72 | 良好 ≥ 58 | 中等 ≥ 45 | 需改进 &lt; 45</small>",
        "",
        final_analysis.get("executive_summary", ""),
        "",
        "---",
    ]

    # ── 二、主要优势 ─────────────────────────────────────────────
    lines += [
        "",
        "## 二、主要优势",
        "",
        f"> <small>**筛选规则**：优先展示评论数 ≥ {LOW_EV} 条（有效评论总数 5%）的小类别；不足 3 项则补至 Top 3；总数不足 3 项则全部展示。</small>",
        "> <small>**优先级公式**：优先级 = 条数 × E[s×i]，其中 E[s×i] = Σ(s_i × i_i) ÷ n",
        ">",
        "> s_i：积极→1 | 中立→0 | 消极→-1 | 混合→-0.3；i_i：强烈→2 | 中等→1 | 轻微→0；优先级越高排名越靠前</small>",
        "",
    ]
    if not strength_list:
        lines += ["> *未发现显著正面评价类别。*", ""]
    for i, sub in enumerate(strength_list, 1):
        eval_r = eval_lookup.get((sub["main_aspect"], sub["canonical_sub_aspect"]), {})
        lines += [
            f"### {i}. {sub['canonical_sub_aspect']}",
            f"<small>所属大类：{sub['main_aspect']}</small>",
            "",
            f"**条数**：{sub['total_count']}　**积极率**：{pct(sub['positive_count'], sub['total_count'])}"
            f"　**情感分**：{_sv(sub):.2f}　**强烈程度**：{_iv(sub):.2f}",
            "",
        ]
        if eval_r.get("overall_summary"):
            lines += [eval_r["overall_summary"], ""]
        pos_pts = eval_r.get("positive_points", [])
        if pos_pts:
            lines.append("**代表性认可点：**")
            for p in pos_pts[:3]:
                lines.append(f"- {p.get('point', '')}")
                ev = p.get("evidence", "")
                if ev and len(ev) > 6:
                    lines.append(f"  > 「{ev}」")
            lines.append("")
    lines.append("---")

    # ── 三、主要不足 ─────────────────────────────────────────────
    lines += [
        "",
        "## 三、主要不足",
        "",
        f"> <small>**筛选规则**：同上（条数 ≥ {LOW_EV} 条优先，不足则补至 Top 3）。</small>",
        "> <small>**优先级公式**：优先级 = 条数 × (−E[s×i])，其中 E[s×i] = Σ(s_i × i_i) ÷ n",
        ">",
        "> E[s×i] 越负表示负面强度越高，−E[s×i] 越大排名越靠前；s_i/i_i 定义同上</small>",
        "",
    ]
    if not weakness_list:
        lines += ["> *未发现显著负面评价类别，整体反馈良好。*", ""]
    for i, sub in enumerate(weakness_list, 1):
        eval_r = eval_lookup.get((sub["main_aspect"], sub["canonical_sub_aspect"]), {})
        lines += [
            f"### {i}. {sub['canonical_sub_aspect']}",
            f"<small>所属大类：{sub['main_aspect']}</small>",
            "",
            f"**条数**：{sub['total_count']}　**消极率**：{pct(sub['negative_count'], sub['total_count'])}"
            f"　**混合率**：{pct(sub.get('mixed_count', 0), sub['total_count'])}"
            f"　**情感分**：{_sv(sub):.2f}　**强烈程度**：{_iv(sub):.2f}",
            "",
        ]
        if eval_r.get("overall_summary"):
            lines += [eval_r["overall_summary"], ""]
        neg_pts = eval_r.get("negative_points", [])
        if neg_pts:
            lines.append("**代表性问题：**")
            for p in neg_pts[:3]:
                lines.append(f"- {p.get('point', '')}")
                ev = p.get("evidence", "")
                if ev and len(ev) > 6:
                    lines.append(f"  > 「{ev}」")
            lines.append("")
    lines.append("---")

    # ── 四、各类别情感统计 ────────────────────────────────────────
    lines += [
        "",
        "## 四、各类别情感统计",
        "",
        "> <small>**情感分** = (积极×1 + 中立×0 + 消极×(-1) + 混合×(-0.3)) ÷ 总条数，范围 -1（全员消极）至 +1（全员积极）</small>",
        "> <small>**强烈程度** = (强烈×2 + 中等×1 + 轻微×0) ÷ 总条数，范围 0（全员轻微）至 2（全员强烈）</small>",
        "",
        "| 大类别 | 小类别 | 条数 | 情感分 | 强烈程度 |",
        "|--------|--------|:----:|:------:|:--------:|",
    ]
    for main, subs in sorted_mains:
        for sub in sorted(subs, key=lambda x: -x["total_count"]):
            note = " ⚠" if sub["total_count"] < LOW_EV else ""
            lines.append(
                f"| {sub['main_aspect']} | {sub['canonical_sub_aspect']}{note} |"
                f" {sub['total_count']} | {_sv(sub):.2f} | {_iv(sub):.2f} |"
            )
    lines += [
        "",
        f"> <small>⚠ 该小类别评论数 < {LOW_EV} 条（有效评论总数 5%），证据量不足，结论仅供参考。</small>",
        "",
        "---",
    ]

    # ── 五、课程改进建议 ──────────────────────────────────────────
    lines += ["", "## 五、课程改进建议", ""]
    action_recs = final_analysis.get("action_recommendations", [])
    if isinstance(action_recs, list) and action_recs:
        for i, rec in enumerate(action_recs, 1):
            if isinstance(rec, dict):
                title  = rec.get("action") or rec.get("title") or rec.get("recommendation", "")
                detail = rec.get("detail") or rec.get("rationale") or rec.get("description", "")
                lines.append(f"**第 {i} 条**　{title}")
                if detail:
                    lines.append(f"> {detail}")
            else:
                lines.append(f"**第 {i} 条**　{rec}")
            lines.append("")
    elif isinstance(action_recs, str) and action_recs:
        lines += [action_recs, ""]
    else:
        for w in final_analysis.get("weaknesses", []):
            if w.get("suggestions"):
                lines.append(f"- {w.get('title', '')}：{w['suggestions']}")
        lines.append("")
    lines.append("---")

    # ════════════════════════════════════════════════════════════
    # 附录：数据详情
    # ════════════════════════════════════════════════════════════
    lines += ["", "## 附录：数据详情", ""]

    # 附录 1：大类别提及频次
    if "main_aspect_freq" in chart_paths:
        lines += [
            "### 附录 1　大类别提及频次",
            "",
            img("main_aspect_freq", "大类别提及频次"),
            "> **图表说明**：各大类别被学生评论提及的总次数（一条评论可涉及多个类别，总次数可能超过有效评论数）。"
            "条越长表示该维度被更多学生关注。",
            "",
        ]

    # 附录 2：各大类别情感分布
    if "sentiment_by_aspect" in chart_paths:
        lines += [
            "### 附录 2　各大类别情感分布",
            "",
            img("sentiment_by_aspect", "各大类别情感分布"),
            "> **图表说明**：各大类别内积极/中立/消极/混合情感的比例对比。蓝色=积极，灰色=中立，红色=消极，橙色=混合。"
            "柱越蓝代表满意度越高；红/橙色越多则问题越突出。",
            "",
        ]

    # 附录 3：各小类别情感得分气泡图
    if "sentiment_scores" in chart_paths:
        lines += [
            "### 附录 3　各小类别情感得分气泡图",
            "",
            img("sentiment_scores", "各小类别情感得分气泡图"),
            "> **图表说明**：每个气泡代表一个小类别，横轴为情感得分（越靠右越正面），气泡大小代表提及次数，"
            "颜色区分所属大类别。右侧大气泡为高频且评价积极的优势；左侧大气泡为高频但评价偏负面的问题。",
            "",
        ]

    # 附录 4：问题优先级矩阵
    if "priority_matrix" in chart_paths:
        lines += [
            "### 附录 4　小类别问题优先级矩阵",
            "",
            img("priority_matrix", "小类别问题优先级矩阵"),
            "> **图表说明**：横轴=提及频次，纵轴=消极程度（消极率+0.5×混合率，%），气泡越大表示评论数越多。"
            "右上角（高频+高消极）为最需优先改进的问题；红色虚线为 20% 消极基准。",
            "",
        ]

    # 附录 5：完整小类别数据表
    lines += [
        "### 附录 5　完整小类别数据表",
        "",
        "> **图表说明**：情感分和强烈程度的计算公式见正文第四节。",
        "",
        "| 大类别 | 小类别 | 条数 | 情感分 | 强烈程度 | 积极 | 中立 | 消极 | 混合 | 强烈 | 中等 | 轻微 |",
        "|--------|--------|:----:|:------:|:--------:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|",
    ]
    for main, subs in sorted_mains:
        for sub in sorted(subs, key=lambda x: -x["total_count"]):
            lines.append(
                f"| {sub['main_aspect']} | {sub['canonical_sub_aspect']} | {sub['total_count']} |"
                f" {_sv(sub):.2f} | {_iv(sub):.2f} |"
                f" {sub['positive_count']} | {sub['neutral_count']} |"
                f" {sub['negative_count']} | {sub.get('mixed_count', 0)} |"
                f" {sub.get('high_intensity_count', 0)} |"
                f" {sub.get('medium_intensity_count', 0)} |"
                f" {sub.get('low_intensity_count', 0)} |"
            )
    lines.append("")

    # 附录 6：低证据量类别
    if low_ev_gs:
        lines += [
            "### 附录 6　低证据量类别",
            "",
            f"> **说明**：以下小类别评论数 < {LOW_EV} 条（有效评论总数的 5%），统计置信度不足，仅供参考。",
            "",
            "| 大类别 | 小类别 | 条数 | 情感分 |",
            "|--------|--------|:----:|:------:|",
        ]
        for r in sorted(low_ev_gs, key=lambda x: -x["total_count"]):
            lines.append(
                f"| {r['main_aspect']} | {r['canonical_sub_aspect']} |"
                f" {r['total_count']} | {_sv(r):.2f} |"
            )
        lines.append("")

    # 附录 7：代表性评论摘录
    lines += [
        "### 附录 7　代表性评论摘录",
        "",
        "> **说明**：各小类别中具有代表性的学生原话摘录（正面与负面）。",
        "",
    ]
    for main, subs in sorted_mains[:4]:
        for sub in sorted(subs, key=lambda x: -x["total_count"])[:2]:
            if sub["total_count"] < LOW_EV:
                continue
            eval_r = eval_lookup.get((sub["main_aspect"], sub["canonical_sub_aspect"]), {})
            pos_qs = [p["evidence"] for p in eval_r.get("positive_points", [])
                      if p.get("evidence") and len(p.get("evidence", "")) > 6]
            neg_qs = [p["evidence"] for p in eval_r.get("negative_points", [])
                      if p.get("evidence") and len(p.get("evidence", "")) > 6]
            if not pos_qs and not neg_qs:
                continue
            lines.append(f"**{sub['main_aspect']} — {sub['canonical_sub_aspect']}**")
            for q in pos_qs[:2]:
                lines.append(f"- [积极] 「{q}」")
            for q in neg_qs[:2]:
                lines.append(f"- [消极] 「{q}」")
            lines.append("")

    return "\n".join(lines)


# =========================
# PDF 生成
# =========================
def _build_html_from_md(md_path: str, output_dir: Path) -> str:
    """将 Markdown 文件转成 HTML 字符串，并内联本地 CJK 字体"""
    import markdown as md_lib

    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    html_body = md_lib.markdown(md_text, extensions=["tables", "fenced_code", "nl2br"])

    # 构建 @font-face 指向本地 CJK 字体
    font_path = _find_cjk_font_path()
    font_face_css = ""
    if font_path:
        font_face_css = f"""
  @font-face {{
    font-family: 'LocalCJK';
    src: url('{font_path}');
  }}"""
        font_family = "'LocalCJK', sans-serif"
    else:
        font_family = "'PingFang SC', 'Heiti SC', 'STHeiti', sans-serif"

    html_full = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  {font_face_css}
  body {{ font-family: {font_family};
          font-size: 11pt; line-height: 1.7; margin: 2cm; color: #333; }}
  h1 {{ font-size: 22pt; color: #1a252f; border-bottom: 3px solid #2980b9;
        padding-bottom: 10px; margin-bottom: 4px; }}
  h2 {{ font-size: 15pt; color: #2c3e50; border-left: 4px solid #2980b9;
        padding-left: 10px; margin-top: 28px; margin-bottom: 6px; }}
  h3 {{ font-size: 13pt; color: #2c3e50; margin-top: 20px; margin-bottom: 4px; }}
  h4 {{ font-size: 11pt; color: #555; margin-top: 14px; }}
  .report-subtitle {{ font-size: 13pt; color: #7f8c8d; margin-top: 2px; margin-bottom: 16px; }}
  .cover-grid {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 20px 0; }}
  .cover-kpi {{ flex: 1 1 120px; background: #f0f6ff; border: 1px solid #bdd5f0;
               border-radius: 8px; padding: 14px 16px; text-align: center; }}
  .kpi-label {{ font-size: 9pt; color: #7f8c8d; margin-bottom: 6px; }}
  .kpi-val {{ font-size: 22pt; font-weight: bold; color: #2980b9; line-height: 1.1; }}
  .kpi-val.rating {{ font-size: 16pt; color: #27ae60; }}
  .kpi-unit {{ font-size: 10pt; color: #999; font-weight: normal; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 10pt; }}
  th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
  th {{ background: #2980b9; color: white; font-weight: normal; }}
  tr:nth-child(even) {{ background: #f8f9fa; }}
  blockquote {{ border-left: 4px solid #bdd5f0; margin: 10px 0; padding: 8px 14px;
                background: #f7faff; color: #555; font-style: normal;
                border-radius: 0 4px 4px 0; }}
  blockquote small {{ font-size: 8.5pt; color: #888; }}
  img {{ max-width: 100%; height: auto; margin: 10px 0; border-radius: 4px; }}
  code {{ background: #f4f4f4; padding: 2px 5px; border-radius: 3px; font-size: 9pt;
          font-family: {font_family}; }}
  hr {{ border: none; border-top: 2px solid #e8ecf0; margin: 28px 0; }}
  small {{ font-size: 8.5pt; }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""
    return html_full


def convert_md_to_pdf(md_path: str, pdf_path: str, output_dir: Path) -> bool:
    """尝试将 Markdown 转为 PDF（pandoc → weasyprint → 仅保存 HTML）"""
    # 方法1: pandoc + xelatex
    try:
        font_path = _find_cjk_font_path()
        cjk_font = "PingFang SC" if "/PingFang" in font_path else "STHeiti"
        # 将 basictex/MacTeX 的 bin 目录加入子进程 PATH
        _tex_env = os.environ.copy()
        for _tex_bin in ("/Library/TeX/texbin", "/usr/local/texlive/bin/universal-apple-darwin"):
            if os.path.isdir(_tex_bin) and _tex_bin not in _tex_env.get("PATH", ""):
                _tex_env["PATH"] = _tex_bin + ":" + _tex_env.get("PATH", "")
        result = subprocess.run(
            ["pandoc", md_path, "-o", pdf_path,
             "--pdf-engine=xelatex",
             f"-V", f"CJKmainfont={cjk_font}",
             "-V", "geometry:margin=2cm",
             "-V", "fontsize=11pt",
             "--standalone", "--resource-path", str(output_dir)],
            capture_output=True, text=True, timeout=180, env=_tex_env,
        )
        if result.returncode == 0:
            print(f"[pipe9] PDF 已生成（pandoc+xelatex）: {pdf_path}")
            return True
        print(f"[pipe9] pandoc+xelatex 失败: {result.stderr[:300]}")
    except FileNotFoundError:
        print("[pipe9] pandoc 未安装，尝试 weasyprint")
    except subprocess.TimeoutExpired:
        print("[pipe9] pandoc 超时，尝试 weasyprint")

    # 方法2: weasyprint（HTML → PDF）
    # 在导入前将 Homebrew/conda 库路径加入 DYLD_LIBRARY_PATH，让 cffi 能找到 libgobject 等
    import os as _os
    for _lp in ("/opt/homebrew/lib", "/usr/local/lib",
                _os.path.expanduser("~/miniconda3/lib"),
                _os.path.expanduser("~/anaconda3/lib")):
        if _os.path.isdir(_lp) and _lp not in _os.environ.get("DYLD_LIBRARY_PATH", ""):
            _os.environ["DYLD_LIBRARY_PATH"] = (
                _lp + ":" + _os.environ.get("DYLD_LIBRARY_PATH", "")
            ).strip(":")
    try:
        from weasyprint import HTML as WeasyHTML
    except Exception as _we:
        WeasyHTML = None
        print(f"[pipe9] weasyprint 不可用（{type(_we).__name__}: {str(_we)[:120]}）")

    if WeasyHTML is not None:
        try:
            html_content = _build_html_from_md(md_path, output_dir)
            html_file = str(output_dir / "_report.html")
            with open(html_file, "w", encoding="utf-8") as f:
                f.write(html_content)
            WeasyHTML(filename=html_file, base_url=str(output_dir)).write_pdf(pdf_path)
            print(f"[pipe9] PDF 已生成（weasyprint）: {pdf_path}")
            return True
        except ImportError as e:
            print(f"[pipe9] weasyprint 缺少依赖（pip install markdown）: {e}")
        except Exception as e:
            print(f"[pipe9] weasyprint 失败: {e}")

    # 方法3: 仅生成 HTML，用户可在浏览器中打印为 PDF
    stem = Path(pdf_path).stem.replace("_report", "")
    html_out = str(output_dir / f"{stem}_report.html")
    try:
        html_content = _build_html_from_md(md_path, output_dir)
        with open(html_out, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"[pipe9] 已生成 HTML 报告（在浏览器中打开后可打印为 PDF）: {html_out}")
    except ImportError:
        print("[pipe9] markdown 未安装（pip install markdown），无法生成 HTML")
    except Exception as e:
        print(f"[pipe9] HTML 生成失败: {e}")

    print("[pipe9] 提示：可运行 pip install weasyprint markdown 后重试 PDF 生成")
    return False


# =========================
# 主函数
# =========================
def pipe9_generate_pdf(
    final_analysis: dict,
    eval_records: list,
    group_stats: list,
    overall_stats: dict,
    output_dir: str,
    filename_stem: str,
    identified_dimensions: list = None,
    kept_count: int = 0,
    normalized_records: list = None,
) -> dict:
    """
    生成 Markdown 报告和 PDF。
    返回 {"markdown_path": ..., "pdf_path": ..., "pdf_generated": bool}
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = out_dir / "charts"

    md_path = str(out_dir / f"{filename_stem}_report.md")
    pdf_path = str(out_dir / f"{filename_stem}_report.pdf")

    # 生成图表
    chart_paths = generate_charts(group_stats, overall_stats, charts_dir)

    # 生成 Markdown
    print("[pipe9] 生成 Markdown 报告...")
    md_content = generate_markdown(
        final_analysis, eval_records, group_stats, overall_stats,
        chart_paths, out_dir, filename_stem,
        identified_dimensions=identified_dimensions or [],
        kept_count=kept_count,
        normalized_records=normalized_records or [],
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"[pipe9] Markdown 报告已保存: {md_path}")

    # 生成 PDF
    pdf_generated = convert_md_to_pdf(md_path, pdf_path, out_dir)

    return {
        "markdown_path": md_path,
        "pdf_path": pdf_path if pdf_generated else None,
        "pdf_generated": pdf_generated,
        "chart_paths": chart_paths,
    }


if __name__ == "__main__":
    import json

    stem = "一生的健康锻炼"
    out_dir = f"result/{stem}"

    def read_json(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def read_jsonl(path):
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    final_analysis = read_json(f"{out_dir}/pipe8_final_analysis.json")
    eval_records = read_jsonl(f"{out_dir}/pipe7_subcat_evaluation.jsonl")
    group_stats = read_jsonl(f"{out_dir}/pipe6_group_stats.jsonl")
    overall_stats = read_json(f"{out_dir}/pipe6_overview.json")

    result = pipe9_generate_pdf(
        final_analysis, eval_records, group_stats, overall_stats, out_dir, stem,
    )
    print(f"Markdown: {result['markdown_path']}")
    print(f"PDF: {result['pdf_path']}, 生成成功: {result['pdf_generated']}")
