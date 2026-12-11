import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties


def find_font():
    from main import find_font as main_font

    return main_font()


def normalize_location(value):
    location = str(value or "").strip()
    location = re.sub(r"^IP属地[:：]?", "", location)
    if not location:
        return "未知"
    replacements = {
        "内蒙古自治区": "内蒙古",
        "广西壮族自治区": "广西",
        "宁夏回族自治区": "宁夏",
        "新疆维吾尔自治区": "新疆",
        "西藏自治区": "西藏",
        "香港特别行政区": "香港",
        "澳门特别行政区": "澳门",
    }
    location = replacements.get(location, location)
    location = re.sub(r"(省|市)$", "", location)
    return location or "未知"


def period_value(series, period):
    values = pd.to_datetime(series, errors="coerce")
    code = {"month": "M", "quarter": "Q", "year": "Y"}[period]
    return values.dt.to_period(code)


def prepare_comments(comments, period):
    data = comments.copy()
    data["analysis_time"] = data["video_date"]
    missing_date = pd.to_datetime(data["analysis_time"], errors="coerce").isna()
    data.loc[missing_date, "analysis_time"] = data.loc[missing_date, "comment_time"]
    data["period"] = period_value(data["analysis_time"], period)
    data["ip_location"] = data["ip_location"].map(normalize_location)
    return data


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def topic_trend_chart(data, path):
    labeled = data.dropna(subset=["topic_label", "period"])
    if labeled.empty:
        return None
    table = pd.crosstab(labeled["period"], labeled["topic_label"], normalize="index") * 100
    font = FontProperties(fname=str(find_font()))
    fig, ax = plt.subplots(figsize=(13, 6))
    if len(table) == 1:
        table.plot(kind="bar", stacked=True, ax=ax, alpha=0.82, width=0.72)
    else:
        table.plot(kind="area", stacked=True, ax=ax, alpha=0.82, linewidth=0)
    ax.set_title("议题结构变化", fontproperties=font, fontsize=17)
    ax.set_xlabel("时间", fontproperties=font)
    ax.set_ylabel("评论占比（%）", fontproperties=font)
    for label in ax.get_xticklabels():
        label.set_fontproperties(font)
    for label in ax.get_yticklabels():
        label.set_fontproperties(font)
    ax.legend(
        title="议题",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        prop=font,
        title_fontproperties=font,
    )
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    save_plot(fig, path)
    return table


def sentiment_distribution_chart(data, path):
    labeled = data.dropna(subset=["sentiment_label", "period"])
    if labeled.empty:
        return None
    order = ["正面", "中性", "负面"]
    table = pd.crosstab(labeled["period"], labeled["sentiment_label"], normalize="index") * 100
    table = table.reindex(columns=order, fill_value=0)
    font = FontProperties(fname=str(find_font()))
    colors = ["#2f80ed", "#9aa5b1", "#eb5757"]
    fig, ax = plt.subplots(figsize=(13, 6))
    table.plot(kind="bar", stacked=True, ax=ax, color=colors, width=0.82)
    ax.set_title("情感分布变化", fontproperties=font, fontsize=17)
    ax.set_xlabel("时间", fontproperties=font)
    ax.set_ylabel("评论占比（%）", fontproperties=font)
    for label in ax.get_xticklabels():
        label.set_fontproperties(font)
        label.set_rotation(35)
        label.set_ha("right")
    for label in ax.get_yticklabels():
        label.set_fontproperties(font)
    ax.legend(
        title="情感",
        prop=font,
        title_fontproperties=font,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )
    ax.spines[["top", "right"]].set_visible(False)
    save_plot(fig, path)
    return table


def region_heatmap_chart(data, path):
    labeled = data.dropna(subset=["sentiment_score", "period"])
    labeled = labeled[labeled["ip_location"] != "未知"]
    if labeled.empty:
        return None
    top_regions = labeled["ip_location"].value_counts().head(15).index
    selected = labeled[labeled["ip_location"].isin(top_regions)]
    table = selected.pivot_table(
        index="ip_location",
        columns="period",
        values="sentiment_score",
        aggfunc="mean",
    )
    table = table.reindex(index=top_regions)
    font = FontProperties(fname=str(find_font()))
    cmap = LinearSegmentedColormap.from_list(
        "sentiment",
        ["#c0392b", "#f2f2f2", "#2471a3"],
    )
    fig, ax = plt.subplots(figsize=(max(10, len(table.columns) * 0.7), 7))
    image = ax.imshow(table.fillna(0).to_numpy(), aspect="auto", cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(table.columns)))
    ax.set_xticklabels([str(value) for value in table.columns], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(table.index)))
    ax.set_yticklabels(table.index)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(font)
    if len(table.columns) <= 14:
        for row in range(table.shape[0]):
            for col in range(table.shape[1]):
                value = table.iloc[row, col]
                if pd.notna(value):
                    ax.text(
                        col,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="black",
                    )
    ax.set_title("IP 属地与情感热力图", fontproperties=font, fontsize=17)
    ax.set_xlabel("时间", fontproperties=font)
    ax.set_ylabel("IP 属地", fontproperties=font)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("平均情感得分", fontproperties=font)
    save_plot(fig, path)
    return table


def topic_sentiment_chart(data, path):
    labeled = data.dropna(subset=["topic_label", "sentiment_score"])
    if labeled.empty:
        return None
    table = labeled.pivot_table(
        index="topic_label",
        columns="period",
        values="sentiment_score",
        aggfunc="mean",
    )
    font = FontProperties(fname=str(find_font()))
    fig, ax = plt.subplots(figsize=(max(10, len(table.columns) * 0.7), 6))
    image = ax.imshow(table.fillna(0).to_numpy(), aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(table.columns)))
    ax.set_xticklabels([str(value) for value in table.columns], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(table.index)))
    ax.set_yticklabels(table.index)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(font)
    ax.set_title("议题与情感热力图", fontproperties=font, fontsize=17)
    ax.set_xlabel("时间", fontproperties=font)
    ax.set_ylabel("议题", fontproperties=font)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("平均情感得分", fontproperties=font)
    save_plot(fig, path)
    return table


def generate_labeled_reports(comments, folder, period):
    data = prepare_comments(comments, period)
    outputs = {}
    if "topic_label" in data.columns and data["topic_label"].notna().any():
        trend = topic_trend_chart(data, folder / "topic_trend.png")
        if trend is not None:
            trend.to_csv(
                folder / "topic_trend.csv",
                encoding="utf-8-sig",
                index_label="时间",
            )
            outputs["topic_trend"] = trend
    if "sentiment_label" in data.columns and data["sentiment_label"].notna().any():
        distribution = sentiment_distribution_chart(data, folder / "sentiment_distribution.png")
        if distribution is not None:
            distribution.to_csv(
                folder / "sentiment_distribution.csv",
                encoding="utf-8-sig",
                index_label="时间",
            )
            outputs["sentiment_distribution"] = distribution
    if "sentiment_score" in data.columns and data["sentiment_score"].notna().any():
        region = region_heatmap_chart(data, folder / "region_heatmap.png")
        if region is not None:
            region.to_csv(
                folder / "region_sentiment.csv",
                encoding="utf-8-sig",
                index_label="IP属地",
            )
            outputs["region_heatmap"] = region
        topic_sentiment = topic_sentiment_chart(data, folder / "topic_sentiment_heatmap.png")
        if topic_sentiment is not None:
            topic_sentiment.to_csv(
                folder / "topic_sentiment.csv",
                encoding="utf-8-sig",
                index_label="主题类别",
            )
            outputs["topic_sentiment"] = topic_sentiment
    if "sentiment_score" in data.columns and data["sentiment_score"].notna().any():
        stats = data.groupby("topic_label", dropna=True).agg(
            评论数=("rpid", "count"),
            平均点赞=("like", "mean"),
            点赞中位数=("like", "median"),
            平均情感=("sentiment_score", "mean"),
            负面占比=("sentiment_label", lambda values: (values == "负面").mean()),
        )
        stats = stats.sort_values("评论数", ascending=False)
        stats.to_csv(
            folder / "topic_stats.csv",
            encoding="utf-8-sig",
            index_label="主题类别",
        )
        outputs["topic_stats"] = stats
    return data, outputs
