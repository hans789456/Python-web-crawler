# -*- coding: utf-8 -*-
"""
作业二 - Step 2: 排行榜数据探索性分析与可视化
============================================
对B站全站排行榜TOP50视频进行多维度可视化分析。

图表清单：
1. 各分区视频数量占比（饼图 + 柱状图）
2. TOP10 播放量/点赞数/投币数排名
3. 互动指标相关性热力图
4. 播放量 vs 点赞数散点图（分区着色）
5. 投币率/点赞率/收藏率分布直方图
6. 各分区平均互动数据雷达图
7. 视频时长分布
8. TOP10 UP主播放量贡献
"""

import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 中文字体设置
# ============================================================
import matplotlib.font_manager as fm
_font_path = 'C:/Windows/Fonts/simhei.ttf'
fm.fontManager.addfont(_font_path)
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'SimHei'

# 输出目录
FIG_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

def save_fig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"  [OK] {name}")
    plt.close()


# ============================================================
# 数据加载
# ============================================================
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
df = pd.read_csv(os.path.join(DATA_DIR, 'ranking_data.csv'))

print("=" * 60)
print("  作业二 - Step 2: 探索性数据分析与可视化")
print("=" * 60)
print(f"\n数据集: {df.shape[0]} 条视频, {df.shape[1]} 个字段")
print(f"分区数: {df['tname'].nunique()}")

# 合并少数分区为"其他"
cat_counts = df['tname'].value_counts()
major_cats = cat_counts[cat_counts >= 2].index.tolist()
df['tname_grouped'] = df['tname'].apply(lambda x: x if x in major_cats else '其他')


# ============================================================
# 图1: 分区占比
# ============================================================
def fig1_category_pie():
    counts = df['tname_grouped'].value_counts()
    colors = plt.cm.Set3(np.linspace(0, 1, len(counts)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # 饼图
    wedges, texts, autotexts = ax1.pie(
        counts.values, labels=counts.index, autopct='%1.1f%%',
        colors=colors, startangle=90, pctdistance=0.85
    )
    for t in autotexts:
        t.set_fontsize(8)
    ax1.set_title('B站全站排行榜TOP50 分区占比（饼图）', fontsize=14, fontweight='bold')

    # 柱状图
    bars = ax2.barh(counts.index, counts.values, color=colors[::-1])
    ax2.set_xlabel('视频数量', fontsize=12)
    ax2.set_title('B站全站排行榜TOP50 分区占比（柱状图）', fontsize=14, fontweight='bold')
    for bar, v in zip(bars, counts.values[::-1]):
        ax2.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                 str(v), va='center', fontsize=10)
    ax2.invert_yaxis()

    fig.suptitle('图1：B站全站排行榜TOP50 分区分布', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig1_category_pie.png')


# ============================================================
# 图2: TOP10 播放/点赞/投币排名
# ============================================================
def fig2_top10_metrics():
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    metrics = ['view', 'like', 'coin']
    titles = ['播放量', '点赞数', '投币数']
    labels = ['播放量', '点赞数', '投币数']

    for ax, metric, title, label in zip(axes, metrics, titles, labels):
        top10 = df.nlargest(10, metric)[['title', metric, 'owner_name']].copy()
        top10['short_title'] = top10['title'].str[:15] + '...'
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, 10))

        bars = ax.barh(range(10), top10[metric].values, color=colors[::-1])
        ax.set_yticks(range(10))
        ax.set_yticklabels([f'#{i+1} {t}' for i, t in enumerate(top10['short_title'])], fontsize=8)
        ax.set_xlabel(label, fontsize=11)
        ax.set_title(f'TOP10 {title}', fontsize=13, fontweight='bold')
        ax.invert_yaxis()

        for bar, v in zip(bars, top10[metric].values):
            if v >= 1e6:
                ax.text(bar.get_width() + bar.get_width()*0.01,
                        bar.get_y() + bar.get_height()/2,
                        f'{v/1e6:.1f}M', va='center', fontsize=8)
            elif v >= 1e4:
                ax.text(bar.get_width() + bar.get_width()*0.01,
                        bar.get_y() + bar.get_height()/2,
                        f'{v/1e4:.0f}W', va='center', fontsize=8)
            else:
                ax.text(bar.get_width() + bar.get_width()*0.01,
                        bar.get_y() + bar.get_height()/2,
                        f'{v:,}', va='center', fontsize=8)

    fig.suptitle('图2：B站排行榜TOP10 核心指标对比', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig2_top10_metrics.png')


# ============================================================
# 图3: 互动指标相关性热力图
# ============================================================
def fig3_correlation_heatmap():
    corr_cols = ['view', 'like', 'coin', 'favorite', 'share', 'danmaku', 'reply',
                 'like_rate', 'coin_rate', 'favorite_rate', 'duration_min']
    corr_labels = ['播放量', '点赞数', '投币数', '收藏数', '分享数', '弹幕数', '评论数',
                   '点赞率', '投币率', '收藏率', '时长(分)']

    corr = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, vmin=-1, vmax=1, square=True,
                xticklabels=corr_labels, yticklabels=corr_labels,
                annot_kws={'fontsize': 8}, ax=ax)
    ax.set_title('图3：B站视频互动指标相关系数热力图', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    save_fig('fig3_correlation_heatmap.png')


# ============================================================
# 图4: 播放量 vs 点赞数散点图（分区着色）
# ============================================================
def fig4_view_vs_like():
    fig, ax = plt.subplots(figsize=(12, 8))

    top_cats = df['tname_grouped'].value_counts().head(8).index
    colors = plt.cm.tab10(range(len(top_cats)))
    cat_color = dict(zip(top_cats, colors))

    for cat in top_cats:
        subset = df[df['tname_grouped'] == cat]
        ax.scatter(subset['view']/1e4, subset['like']/1e4,
                   c=[cat_color[cat]], label=cat, alpha=0.7, s=80, edgecolors='white', linewidth=0.5)

    # 其他分区
    other = df[~df['tname_grouped'].isin(top_cats)]
    if len(other) > 0:
        ax.scatter(other['view']/1e4, other['like']/1e4,
                   c='gray', label='其他', alpha=0.4, s=50)

    # 标注TOP5
    for _, row in df.head(5).iterrows():
        ax.annotate(row['title'][:12] + '...',
                    (row['view']/1e4, row['like']/1e4),
                    textcoords="offset points", xytext=(8, 5), fontsize=8,
                    arrowprops=dict(arrowstyle='->', lw=0.8))

    ax.set_xlabel('播放量（万）', fontsize=12)
    ax.set_ylabel('点赞数（万）', fontsize=12)
    ax.set_title('图4：播放量 vs 点赞数（按分区着色）', fontsize=14, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right', ncol=2)

    # 添加趋势线
    from numpy.polynomial.polynomial import polyfit
    x_vals = df['view'] / 1e4
    y_vals = df['like'] / 1e4
    b, m = polyfit(x_vals, y_vals, 1)
    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
    ax.plot(x_line, b + m * x_line, '--', color='red', alpha=0.5, linewidth=1, label='趋势线')

    plt.tight_layout()
    save_fig('fig4_view_vs_like.png')


# ============================================================
# 图5: 投币率/点赞率/收藏率分布
# ============================================================
def fig5_rate_distributions():
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    rate_configs = [
        ('like_rate', '点赞率 (%)', 'Blues'),
        ('coin_rate', '投币率 (%)', 'Greens'),
        ('favorite_rate', '收藏率 (%)', 'Oranges'),
        ('share_rate', '分享率 (%)', 'Reds'),
        ('danmaku_rate', '弹幕率 (%)', 'Purples'),
        ('duration_min', '视频时长 (分钟)', 'Greys'),
    ]

    for ax, (col, label, cmap) in zip(axes.flat, rate_configs):
        ax.hist(df[col], bins=15, color=plt.get_cmap(cmap)(0.6),
                edgecolor='white', alpha=0.85)
        ax.axvline(df[col].median(), color='red', linestyle='--', linewidth=1.5,
                   label=f'中位数: {df[col].median():.2f}')
        ax.axvline(df[col].mean(), color='blue', linestyle='--', linewidth=1.5,
                   label=f'均值: {df[col].mean():.2f}')
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel('视频数', fontsize=10)
        ax.legend(fontsize=7)
        ax.set_title(f'{label}分布', fontsize=11, fontweight='bold')

    fig.suptitle('图5：互动率 & 视频时长分布', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_fig('fig5_rate_distributions.png')


# ============================================================
# 图6: 各分区平均数据雷达图
# ============================================================
def fig6_radar_category():
    # 选取视频数>=2的分区
    cat_stats = df.groupby('tname_grouped').agg(
        视频数=('view', 'count'),
        平均播放量_万=('view', lambda x: x.mean() / 1e4),
        平均点赞率=('like_rate', 'mean'),
        平均投币率=('coin_rate', 'mean'),
        平均收藏率=('favorite_rate', 'mean'),
        平均弹幕率=('danmaku_rate', 'mean'),
        平均评论数=('reply', lambda x: x.mean() / 1000),
    ).query('视频数 >= 2').sort_values('平均播放量_万', ascending=False)

    if len(cat_stats) > 8:
        cat_stats = cat_stats.head(8)

    dimensions = ['平均播放量_万', '平均点赞率', '平均投币率', '平均收藏率', '平均弹幕率', '平均评论数']
    dim_labels = ['播放量(万)', '点赞率(%)', '投币率(%)', '收藏率(%)', '弹幕率(%)', '评论数(K)']

    # 归一化到 0-1
    radar_data = cat_stats[dimensions].copy()
    for col in dimensions:
        max_val = radar_data[col].max()
        min_val = radar_data[col].min()
        if max_val > min_val:
            radar_data[col] = (radar_data[col] - min_val) / (max_val - min_val)
        else:
            radar_data[col] = 0.5

    num_vars = len(dimensions)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    colors = plt.cm.tab10(range(len(cat_stats)))

    for idx, (cat_name, row) in enumerate(radar_data.iterrows()):
        values = row.values.tolist()
        values += values[:1]
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
        ax.plot(angles, values, 'o-', linewidth=2, color=colors[idx], label=cat_name, markersize=5)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels, fontsize=10)
    ax.set_yticklabels([])
    ax.set_title('图6：各分区平均互动数据雷达图（归一化）', fontsize=14, fontweight='bold', pad=25)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=9, frameon=True)
    plt.tight_layout()
    save_fig('fig6_radar_category.png')


# ============================================================
# 图7: 视频时长分布 + 标题长度分布
# ============================================================
def fig7_duration_title():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 时长分布
    ax1.hist(df['duration_min'], bins=20, color='steelblue', edgecolor='white', alpha=0.85)
    ax1.axvline(df['duration_min'].median(), color='red', linestyle='--', linewidth=2,
                label=f'中位数: {df["duration_min"].median():.1f}分钟')
    ax1.set_xlabel('视频时长 (分钟)', fontsize=12)
    ax1.set_ylabel('视频数量', fontsize=12)
    ax1.set_title('视频时长分布', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9)

    # 标题长度分布
    ax2.hist(df['title_len'], bins=15, color='coral', edgecolor='white', alpha=0.85)
    ax2.axvline(df['title_len'].median(), color='blue', linestyle='--', linewidth=2,
                label=f'中位数: {df["title_len"].median():.0f}字')
    ax2.set_xlabel('标题长度 (字符数)', fontsize=12)
    ax2.set_ylabel('视频数量', fontsize=12)
    ax2.set_title('标题长度分布', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9)

    fig.suptitle('图7：视频时长与标题长度分布', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig7_duration_title.png')


# ============================================================
# 图8: TOP10 UP主播放量贡献
# ============================================================
def fig8_top_uploaders():
    up_stats = df.groupby('owner_name').agg(
        上榜次数=('rank', 'count'),
        总播放量=('view', 'sum'),
        总点赞数=('like', 'sum'),
        总投币数=('coin', 'sum'),
        平均排名=('rank', 'mean'),
    ).sort_values('总播放量', ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(12, 7))
    x = range(len(up_stats))
    width = 0.35

    bars1 = ax.bar(x, up_stats['上榜次数'], width, color='steelblue',
                   label='上榜次数', zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(up_stats.index, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('上榜次数', fontsize=12, color='steelblue')
    ax.tick_params(axis='y', labelcolor='steelblue')

    ax2 = ax.twinx()
    bars2 = ax2.bar([i + width for i in x], up_stats['总播放量'] / 1e4, width,
                    color='coral', label='总播放量(万)', zorder=3)
    ax2.set_ylabel('总播放量（万）', fontsize=12, color='coral')
    ax2.tick_params(axis='y', labelcolor='coral')

    # 在柱上标数值
    for bar, v in zip(bars1, up_stats['上榜次数']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(v), ha='center', fontsize=9, fontweight='bold')

    ax.set_title('图8：TOP10 UP主上榜次数与总播放量', fontsize=14, fontweight='bold')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    save_fig('fig8_top_uploaders.png')


# ============================================================
# 图9: 互动转化漏斗
# ============================================================
def fig9_conversion_funnel():
    metrics = ['view', 'like', 'coin', 'favorite', 'share']
    labels = ['播放量', '点赞', '投币', '收藏', '分享']
    totals = [df[m].sum() for m in metrics]

    # 归一化
    rates = [totals[i] / totals[0] * 100 for i in range(len(totals))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 漏斗图
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
    y_pos = range(len(labels))
    ax1.barh(y_pos, rates, color=colors, edgecolor='white', height=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=11)
    ax1.set_xlabel('相对播放量的比例 (%)', fontsize=11)
    ax1.invert_yaxis()
    for i, (rate, total) in enumerate(zip(rates, totals)):
        ax1.text(rate + 0.5, i, f'{rate:.1f}% ({total/1e4 if total >= 1e4 else total:.0f})',
                 va='center', fontsize=10)
    ax1.set_title('互动转化率（漏斗）', fontsize=13, fontweight='bold')

    # 各分区转化率对比
    top_cats_for_funnel = df['tname_grouped'].value_counts().head(6).index
    funnel_data = []
    for cat in top_cats_for_funnel:
        subset = df[df['tname_grouped'] == cat]
        funnel_data.append({
            '分区': cat,
            '点赞率': subset['like_rate'].mean(),
            '投币率': subset['coin_rate'].mean(),
            '收藏率': subset['favorite_rate'].mean(),
        })
    funnel_df = pd.DataFrame(funnel_data).set_index('分区')

    funnel_df.plot(kind='bar', ax=ax2, colormap='Set2', edgecolor='white')
    ax2.set_ylabel('比率 (%)', fontsize=11)
    ax2.set_title('各分区互动率对比', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=8, loc='upper right')
    ax2.tick_params(axis='x', rotation=30)

    fig.suptitle('图9：B站视频互动转化漏斗分析', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig9_conversion_funnel.png')


# ============================================================
# 主流程
# ============================================================
def main():
    print("\n--- 开始绘制分析图 ---\n")
    fig1_category_pie()
    fig2_top10_metrics()
    fig3_correlation_heatmap()
    fig4_view_vs_like()
    fig5_rate_distributions()
    fig6_radar_category()
    fig7_duration_title()
    fig8_top_uploaders()
    fig9_conversion_funnel()

    print(f"\n{'='*60}")
    print(f"  全部 9 张图表已保存到: {FIG_DIR}")
    print(f"{'='*60}")

    # 输出关键发现
    print(f"\n--- 关键发现 ---")
    print(f"  1. 播放量与点赞数相关系数: r = {df['view'].corr(df['like']):.3f}")
    print(f"  2. 点赞率均值: {df['like_rate'].mean():.1f}%, 投币率均值: {df['coin_rate'].mean():.1f}%")
    print(f"  3. 平均视频时长: {df['duration_min'].mean():.1f} 分钟")
    print(f"  4. 最多上榜分区: {df['tname'].value_counts().index[0]} ({df['tname'].value_counts().iloc[0]}条)")
    print(f"  5. 播放量最高: {df.loc[df['view'].idxmax(), 'title'][:30]}... "
          f"({df['view'].max()/1e4:.0f}万播放)")


if __name__ == '__main__':
    main()
