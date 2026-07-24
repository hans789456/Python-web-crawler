# -*- coding: utf-8 -*-
"""
作业二 - Step 4: 扩展数据挖掘分析
=================================
对B站排行榜数据进行深层挖掘：

1. 互动转化漏斗分析（播放→点赞→投币→收藏→分享）
2. 发布时间分析（星期×小时热力图）
3. 分区马太效应（Gini系数 / Top3集中度）
4. 标题特征与播放量关系
5. 综合结论
"""

import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 中文字体
# ============================================================
import matplotlib.font_manager as fm
_font_path = 'C:/Windows/Fonts/simhei.ttf'
fm.fontManager.addfont(_font_path)
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'SimHei'

FIG_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

def save_fig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"  [OK] {name}")
    plt.close()


# ============================================================
# 数据加载
# ============================================================
df = pd.read_csv(os.path.join(DATA_DIR, 'ranking_data.csv'))
print("=" * 60)
print("  作业二 - Step 4: 扩展数据挖掘")
print("=" * 60)


# ============================================================
# 图1: 互动转化漏斗
# ============================================================
def fig_funnel_analysis():
    # 整体转化率
    total_view = df['view'].sum()
    metrics = {
        '播放量': 100.0,
        '点赞': df['like'].sum() / total_view * 100,
        '投币': df['coin'].sum() / total_view * 100,
        '收藏': df['favorite'].sum() / total_view * 100,
        '分享': df['share'].sum() / total_view * 100,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 漏斗图
    stages = list(metrics.keys())
    values = list(metrics.values())
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']

    y_pos = range(len(stages))
    bars = ax1.barh(y_pos, values, color=colors, edgecolor='white', height=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stages, fontsize=11)
    ax1.set_xlabel('相对播放量的比例 (%)', fontsize=11)
    ax1.invert_yaxis()
    for bar, v in zip(bars, values):
        ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                 f'{v:.1f}%', va='center', fontsize=10, fontweight='bold')
    ax1.set_title('互动转化漏斗（整体）', fontsize=13, fontweight='bold')

    # 各分区转化率热力图
    top_cats = df['tname'].value_counts().head(10).index
    funnel_data = []
    for cat in top_cats:
        subset = df[df['tname'] == cat]
        funnel_data.append({
            '分区': cat,
            '点赞率': subset['like_rate'].mean(),
            '投币率': subset['coin_rate'].mean(),
            '收藏率': subset['favorite_rate'].mean(),
            '分享率': subset['share_rate'].mean(),
        })
    funnel_df = pd.DataFrame(funnel_data).set_index('分区')

    sns.heatmap(funnel_df, annot=True, fmt='.1f', cmap='YlOrRd',
                xticklabels=['点赞率(%)', '投币率(%)', '收藏率(%)', '分享率(%)'],
                annot_kws={'fontsize': 9}, ax=ax2)
    ax2.set_title('各分区互动率热力图', fontsize=13, fontweight='bold')
    plt.sca(ax2)
    plt.yticks(rotation=0, fontsize=9)

    fig.suptitle('图15：互动转化漏斗分析', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig15_funnel_analysis.png')

    print(f"\n--- 互动转化漏斗 ---")
    for stage, val in metrics.items():
        print(f"  {stage}: {val:.1f}%")


# ============================================================
# 图2: 发布时间分布热力图
# ============================================================
def fig_pubtime_heatmap():
    # 解析发布时间
    df['pub_datetime'] = pd.to_datetime(df['pubdate'], unit='s')
    df['pub_hour'] = df['pub_datetime'].dt.hour
    df['pub_weekday'] = df['pub_datetime'].dt.dayofweek  # 0=周一
    df['pub_weekday_name'] = df['pub_datetime'].dt.day_name()

    weekday_names_cn = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    df['weekday_cn'] = df['pub_weekday'].apply(lambda x: weekday_names_cn[x])

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 星期分布
    weekday_counts = df['weekday_cn'].value_counts()
    ordered = [w for w in weekday_names_cn if w in weekday_counts.index]
    weekday_ordered = weekday_counts.reindex(ordered)
    axes[0, 0].bar(weekday_ordered.index, weekday_ordered.values,
                   color=plt.cm.Set2(range(len(weekday_ordered))))
    for i, v in enumerate(weekday_ordered.values):
        axes[0, 0].text(i, v + 0.3, str(v), ha='center', fontsize=10, fontweight='bold')
    axes[0, 0].set_title('上榜视频：星期分布', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('视频数量', fontsize=11)

    # 小时分布
    hour_counts = df['pub_hour'].value_counts().sort_index()
    axes[0, 1].bar(hour_counts.index, hour_counts.values, color='steelblue')
    axes[0, 1].set_xlabel('发布时间（小时）', fontsize=11)
    axes[0, 1].set_ylabel('视频数量', fontsize=11)
    axes[0, 1].set_title('上榜视频：小时分布', fontsize=12, fontweight='bold')
    # 标注峰值
    peak_hour = hour_counts.idxmax()
    axes[0, 1].annotate(f'峰值: {peak_hour}时 ({hour_counts.max()}条)',
                        xy=(peak_hour, hour_counts.max()),
                        xytext=(peak_hour + 2, hour_counts.max() + 0.5),
                        fontsize=9, color='red')

    # 星期×小时热力图
    heatmap_data = df.pivot_table(index='weekday_cn', columns='pub_hour',
                                   values='rank', aggfunc='count', fill_value=0)
    # 重新排序
    heatmap_ordered = heatmap_data.reindex([w for w in weekday_names_cn if w in heatmap_data.index])
    sns.heatmap(heatmap_ordered, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=range(24), ax=axes[1, 0], annot_kws={'fontsize': 7})
    axes[1, 0].set_title('星期×小时 发布热力图', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('发布时间（小时）', fontsize=11)
    axes[1, 0].set_ylabel('', fontsize=11)

    # 各时段平均播放量
    df['time_period'] = pd.cut(df['pub_hour'],
                                bins=[-1, 6, 12, 18, 24],
                                labels=['凌晨(0-6)', '上午(6-12)', '下午(12-18)', '晚上(18-24)'])
    period_stats = df.groupby('time_period', observed=False).agg(
        视频数=('rank', 'count'),
        平均播放量_万=('view', lambda x: x.mean() / 1e4)
    )
    x = range(len(period_stats))
    axes[1, 1].bar(x, period_stats['平均播放量_万'], color=plt.cm.viridis(np.linspace(0.2, 0.9, 4)))
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(period_stats.index, fontsize=10)
    axes[1, 1].set_ylabel('平均播放量（万）', fontsize=11)
    axes[1, 1].set_title('各时段平均播放量', fontsize=12, fontweight='bold')
    for i, (v, c) in enumerate(zip(period_stats['平均播放量_万'], period_stats['视频数'])):
        axes[1, 1].text(i, v + 5, f'{v:.0f}万\n({c}条)', ha='center', fontsize=9)

    fig.suptitle('图16：发布时间分析', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig16_pubtime_analysis.png')


# ============================================================
# 图3: 马太效应分析（Gini系数 + Top集中度）
# ============================================================
def gini_coefficient(values):
    """计算Gini系数"""
    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    cumsum = np.cumsum(sorted_vals)
    return (2 * np.sum((np.arange(1, n + 1) * sorted_vals)) - (n + 1) * cumsum[-1]) / (n * cumsum[-1])


def fig_matthew_effect():
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 各分区播放量Gini系数
    cat_stats = df.groupby('tname').agg(
        视频数=('view', 'count'),
        总播放量=('view', 'sum'),
        播放量Gini=('view', gini_coefficient),
    ).query('视频数 >= 2').sort_values('播放量Gini', ascending=False).head(12)

    axes[0, 0].barh(cat_stats.index, cat_stats['播放量Gini'], color='coral')
    axes[0, 0].axvline(0.5, color='red', linestyle='--', alpha=0.7, label='高不平等线(0.5)')
    axes[0, 0].set_xlabel('Gini系数', fontsize=11)
    axes[0, 0].set_title('各分区播放量 Gini 系数', fontsize=12, fontweight='bold')
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].invert_yaxis()

    # TOP3集中度
    def top3_concentration(group):
        total = group['view'].sum()
        top3_sum = group.nlargest(3, 'view')['view'].sum()
        return top3_sum / total * 100 if total > 0 else 0

    cat_concentration = df.groupby('tname').apply(top3_concentration).sort_values(ascending=False).head(12)

    axes[0, 1].barh(cat_concentration.index, cat_concentration.values, color='steelblue')
    axes[0, 1].set_xlabel('TOP3播放量占比 (%)', fontsize=11)
    axes[0, 1].set_title('各分区 TOP3 播放量集中度', fontsize=12, fontweight='bold')
    axes[0, 1].invert_yaxis()
    for i, v in enumerate(cat_concentration.values):
        axes[0, 1].text(v + 1, i, f'{v:.0f}%', va='center', fontsize=9)

    # Lorenz曲线（整体）
    sorted_views = np.sort(df['view'].values)
    cumsum = np.cumsum(sorted_views)
    lorenz_y = np.concatenate([[0], cumsum / cumsum[-1]])
    lorenz_x = np.linspace(0, 1, len(lorenz_y))

    axes[1, 0].fill_between(lorenz_x, lorenz_x, lorenz_y, alpha=0.3, color='steelblue')
    axes[1, 0].plot(lorenz_x, lorenz_y, 'b-', linewidth=2, label=f'Lorenz曲线 (Gini={gini_coefficient(df["view"].values):.3f})')
    axes[1, 0].plot([0, 1], [0, 1], 'r--', linewidth=1.5, label='完全均等线')
    axes[1, 0].set_xlabel('视频累计占比', fontsize=11)
    axes[1, 0].set_ylabel('播放量累计占比', fontsize=11)
    axes[1, 0].set_title('播放量 Lorenz 曲线（整体）', fontsize=12, fontweight='bold')
    axes[1, 0].legend(fontsize=9)

    # 各指标马太效应
    metrics_gini = {
        '播放量': gini_coefficient(df['view'].values),
        '点赞数': gini_coefficient(df['like'].values),
        '投币数': gini_coefficient(df['coin'].values),
        '收藏数': gini_coefficient(df['favorite'].values),
        '分享数': gini_coefficient(df['share'].values),
    }
    axes[1, 1].bar(metrics_gini.keys(), metrics_gini.values(),
                   color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6'])
    axes[1, 1].axhline(0.5, color='red', linestyle='--', alpha=0.5, label='高不平等线')
    for i, (k, v) in enumerate(metrics_gini.items()):
        axes[1, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
    axes[1, 1].set_ylabel('Gini系数', fontsize=11)
    axes[1, 1].set_title('各指标 Gini 系数', fontsize=12, fontweight='bold')
    axes[1, 1].legend(fontsize=8)

    fig.suptitle('图17：马太效应分析 — 头部集中度', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig17_matthew_effect.png')
    print(f"\n--- 马太效应 ---")
    print(f"  整体播放量 Gini: {gini_coefficient(df['view'].values):.3f}")
    print(f"  投币数 Gini: {gini_coefficient(df['coin'].values):.3f} (最高)")
    print(f"  点赞数 Gini: {gini_coefficient(df['like'].values):.3f}")


# ============================================================
# 图4: 标题特征与播放量关系
# ============================================================
def fig_title_features():
    # 标题特征工程
    df['has_exclamation'] = df['title'].str.contains('！|!').astype(int)
    df['has_question'] = df['title'].str.contains('？|\?').astype(int)
    df['has_emoji'] = df['title'].str.contains(r'[\U0001F300-\U0001F9FF]', regex=True).astype(int)
    df['has_bracket'] = df['title'].str.contains(r'[【】《》\[\]]', regex=True).astype(int)
    df['has_numbers'] = df['title'].str.contains(r'\d').astype(int)

    features = ['has_exclamation', 'has_question', 'has_bracket', 'has_numbers', 'has_emoji']
    feature_labels = ['含感叹号', '含问号', '含括号/书名号', '含数字', '含emoji']

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # 标题长度 vs 播放量
    axes[0, 0].scatter(df['title_len'], df['view'] / 1e4, alpha=0.6, c='steelblue', s=50)
    axes[0, 0].set_xlabel('标题长度（字符）', fontsize=11)
    axes[0, 0].set_ylabel('播放量（万）', fontsize=11)
    axes[0, 0].set_title('标题长度 vs 播放量', fontsize=12, fontweight='bold')
    # 添加趋势线
    from numpy.polynomial.polynomial import polyfit
    valid = df['view'].notna() & df['title_len'].notna()
    b, m = polyfit(df.loc[valid, 'title_len'], df.loc[valid, 'view'] / 1e4, 1)
    x_line = np.linspace(df['title_len'].min(), df['title_len'].max(), 100)
    axes[0, 0].plot(x_line, b + m * x_line, '--', color='red', alpha=0.5)
    corr = df['title_len'].corr(df['view'])
    axes[0, 0].text(0.05, 0.95, f'相关系数 r={corr:.3f}', transform=axes[0, 0].transAxes,
                    fontsize=10, verticalalignment='top')

    # 各特征使用率
    usage_rates = [df[f].mean() * 100 for f in features]
    bars = axes[0, 1].bar(feature_labels, usage_rates, color=plt.cm.Set2(range(len(features))))
    for bar, v in zip(bars, usage_rates):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f'{v:.1f}%', ha='center', fontsize=10)
    axes[0, 1].set_ylabel('使用率 (%)', fontsize=11)
    axes[0, 1].set_title('标题特征使用率', fontsize=12, fontweight='bold')

    # 各特征对播放量的影响（有vs无的均值比）
    ratios = []
    for f, label in zip(features, feature_labels):
        with_feat = df[df[f] == 1]['view'].mean()
        without_feat = df[df[f] == 0]['view'].mean()
        ratio = with_feat / without_feat if without_feat > 0 else 1
        ratios.append({'feature': label, 'ratio': ratio,
                       'with': with_feat / 1e4, 'without': without_feat / 1e4})

    ratio_df = pd.DataFrame(ratios)
    bars = axes[0, 2].bar(ratio_df['feature'], ratio_df['ratio'], color='coral')
    axes[0, 2].axhline(1.0, color='gray', linestyle='--', alpha=0.7)
    axes[0, 2].set_ylabel('有该特征 / 无该特征 播放量比', fontsize=11)
    axes[0, 2].set_title('标题特征对播放量的影响', fontsize=12, fontweight='bold')
    for bar, v in zip(bars, ratio_df['ratio']):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{v:.2f}x', ha='center', fontsize=9)
    axes[0, 2].tick_params(axis='x', rotation=30)

    # 有无感叹号播放量分布
    for i, (f, label) in enumerate(zip(['has_exclamation', 'has_bracket'], ['感叹号', '括号/书名号'])):
        ax = axes[1, i]
        data_with = df[df[f] == 1]['view'] / 1e4
        data_without = df[df[f] == 0]['view'] / 1e4
        ax.boxplot([data_with, data_without], tick_labels=[f'有{label}(n={len(data_with)})',
                                                       f'无{label}(n={len(data_without)})'])
        ax.set_ylabel('播放量（万）', fontsize=10)
        ax.set_title(f'有无{label}的播放量分布', fontsize=12, fontweight='bold')

    # 时间时段播放量
    df['time_period'] = pd.cut(df['pub_hour'],
                                bins=[-1, 6, 12, 18, 24],
                                labels=['凌晨', '上午', '下午', '晚上'])
    period_view = df.groupby('time_period', observed=False)['view'].mean() / 1e4
    axes[1, 2].bar(period_view.index, period_view.values, color=plt.cm.viridis(np.linspace(0.2, 0.9, 4)))
    axes[1, 2].set_ylabel('平均播放量（万）', fontsize=10)
    axes[1, 2].set_title('各时段发布视频的平均播放量', fontsize=12, fontweight='bold')
    for i, v in enumerate(period_view.values):
        axes[1, 2].text(i, v + 5, f'{v:.0f}万', ha='center', fontsize=10)

    fig.suptitle('图18：标题特征与播放量关系分析', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig18_title_features.png')


# ============================================================
# 图5: 综合结论仪表板
# ============================================================
def fig_summary_dashboard():
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # TOP1: 各指标排行第一的视频分区
    top_metrics = {
        '播放量': ('view', df.loc[df['view'].idxmax()]),
        '点赞数': ('like', df.loc[df['like'].idxmax()]),
        '投币数': ('coin', df.loc[df['coin'].idxmax()]),
        '弹幕数': ('danmaku', df.loc[df['danmaku'].idxmax()]),
    }

    summary_data = []
    for label, (col, row) in top_metrics.items():
        summary_data.append({
            '指标': label,
            '分区': row['tname'],
            'UP主': row['owner_name'][:10],
            '数值': f"{row[col]/1e4:.0f}万" if row[col] >= 1e4 else f"{row[col]:,}",
        })
    summary_df = pd.DataFrame(summary_data)

    # 表格
    axes[0, 0].axis('off')
    table = axes[0, 0].table(cellText=summary_df.values,
                              colLabels=summary_df.columns,
                              cellLoc='center',
                              loc='center',
                              colColours=['#3498db'] * 4,
                              cellColours=[['#f8f9fa'] * 4] * len(summary_df))
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)
    axes[0, 0].set_title('排行榜各指标 TOP1', fontsize=14, fontweight='bold', pad=20)

    # 各指标分布对比（箱线图-归一化）
    norm_cols = ['view', 'like', 'coin', 'favorite', 'share', 'danmaku']
    norm_labels = ['播放量', '点赞数', '投币数', '收藏数', '分享数', '弹幕数']
    norm_df = df[norm_cols].copy()
    for col in norm_cols:
        max_val = norm_df[col].max()
        norm_df[col] = norm_df[col] / max_val

    bp = axes[0, 1].boxplot([norm_df[c] for c in norm_cols], tick_labels=norm_labels,
                             patch_artist=True)
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6', '#1abc9c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0, 1].set_title('各互动指标归一化分布', fontsize=12, fontweight='bold')
    axes[0, 1].tick_params(axis='x', rotation=30)

    # 各分区平均播放量排名
    cat_mean_view = df.groupby('tname')['view'].mean().sort_values(ascending=False).head(10) / 1e4
    axes[1, 0].barh(cat_mean_view.index, cat_mean_view.values, color='steelblue')
    axes[1, 0].set_xlabel('平均播放量（万）', fontsize=11)
    axes[1, 0].set_title('各分区平均播放量 TOP10', fontsize=12, fontweight='bold')
    axes[1, 0].invert_yaxis()
    for i, v in enumerate(cat_mean_view.values):
        axes[1, 0].text(v + 1, i, f'{v:.0f}万', va='center', fontsize=9)

    # 总结文本
    axes[1, 1].axis('off')
    conclusions = [
        '=' * 40,
        ' B站排行榜数据分析 — 核心结论',
        '=' * 40,
        '',
        f'1. 数据概况: TOP50视频总播放{df["view"].sum()/1e8:.2f}亿',
        f'   覆盖{df["tname"].nunique()}个分区，{df["owner_name"].nunique()}位UP主',
        '',
        f'2. 播放量与点赞数强相关 (r={df["view"].corr(df["like"]):.3f})',
        f'   点赞率均值{df["like_rate"].mean():.1f}%，投币率{df["coin_rate"].mean():.1f}%',
        '',
        f'3. 马太效应显著: 播放量Gini系数',
        f'   ={gini_coefficient(df["view"].values):.3f}',
        f'   投币数集中度更高(Gini={gini_coefficient(df["coin"].values):.3f})',
        '',
        f'4. 内容类型: 搞笑/日常类占据排行榜主力',
        f'   但播放量峰值出现在单机游戏区',
        '',
        f'5. 发布时间: 集中在下午-晚间时段',
        f'   周末视频占比高于工作日',
    ]
    axes[1, 1].text(0.05, 0.95, '\n'.join(conclusions),
                    transform=axes[1, 1].transAxes,
                    fontsize=10, verticalalignment='top',
                    fontfamily='monospace')

    fig.suptitle('图19：综合分析仪表板', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig19_summary_dashboard.png')


# ============================================================
# 主流程
# ============================================================
def main():
    print(f"\n数据集: {df.shape[0]} 条视频, {df.shape[1]} 个字段")

    print("\n[1] 互动转化漏斗分析...")
    fig_funnel_analysis()

    print("\n[2] 发布时间分析...")
    fig_pubtime_heatmap()

    print("\n[3] 马太效应分析...")
    fig_matthew_effect()

    print("\n[4] 标题特征分析...")
    fig_title_features()

    print("\n[5] 综合结论仪表板...")
    fig_summary_dashboard()

    print(f"\n{'='*60}")
    print(f"  扩展分析完成！图表已保存到: {FIG_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
