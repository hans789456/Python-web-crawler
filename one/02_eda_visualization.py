# -*- coding: utf-8 -*-
"""
作业一 - Step 2: 探索性数据分析与可视化
======================================
对12城市人口数据进行全面的可视化探索，包括：
- 趋势分析（人口总量、自然增长率、城镇化率、老龄化率）
- 分布分析（箱线图、柱状图对比）
- 相关性分析（热力图、散点图矩阵）
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 全局设置：中文字体 + 样式
# ============================================================
# ============================================================
# 中文字体 — 直接注册字体文件，绕过缓存和回退链
# ============================================================
import matplotlib.font_manager as fm
_font_path = 'C:/Windows/Fonts/simhei.ttf'
fm.fontManager.addfont(_font_path)                    # 注册字体文件
plt.rcParams['font.family'] = 'SimHei'                # 直接指定字体族
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
# seaborn 样式在字体之后设置，避免覆盖
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['font.family'] = 'SimHei'                # 二次确认（seaborn可能重置）

# 输出目录
FIG_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

def save_fig(name):
    """保存图表到输出目录"""
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"  已保存: {path}")
    plt.close()


# ============================================================
# 第1部分：数据加载与预处理
# ============================================================
def load_data():
    """加载并预处理数据"""
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'population_data.csv')
    df = pd.read_csv(data_path, encoding='utf-8-sig')

    # 计算人口增长率（同比）
    df = df.sort_values(['城市', '年份'])
    df['人口增长率_百分比'] = df.groupby('城市')['常住人口_万人'].pct_change() * 100

    # 计算老年抚养比（近似）
    df['老年抚养比'] = df['老龄化率_百分比'] / (100 - df['老龄化率_百分比']) * 100

    return df


# ============================================================
# 第2部分：各图表函数
# ============================================================

def fig1_population_trends(df):
    """
    图1：各城市常住人口变化趋势（2014-2023）
    方法：折线图，X轴为年份，Y轴为常住人口（万人），每条线代表一个城市
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    cities = df['城市'].unique()
    # 按2023年人口排序
    city_order = df[df['年份'] == 2023].set_index('城市')['常住人口_万人'].sort_values(ascending=False).index

    for city in city_order:
        d = df[df['城市'] == city]
        ax.plot(d['年份'], d['常住人口_万人'], marker='o', linewidth=2, label=city, markersize=5)

    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('常住人口（万人）', fontsize=12)
    ax.set_title('图1：各城市常住人口变化趋势（2014-2023）', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9, frameon=True)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig('fig1_population_trends.png')


def fig2_population_growth_rank(df):
    """
    图2：各城市人口累计增长率排名
    方法：柱状图，按2014-2023累计增长率降序排列
    """
    pop_2014 = df[df['年份'] == 2014].set_index('城市')['常住人口_万人']
    pop_2023 = df[df['年份'] == 2023].set_index('城市')['常住人口_万人']
    growth_rate = ((pop_2023 - pop_2014) / pop_2014 * 100).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in growth_rate.values]
    bars = ax.barh(growth_rate.index, growth_rate.values, color=colors, edgecolor='white', height=0.6)

    # 在柱上标注数值
    for bar, val in zip(bars, growth_rate.values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=10)

    ax.set_xlabel('累计人口增长率（%）', fontsize=12)
    ax.set_title('图2：各城市2014-2023年人口累计增长率排名', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    save_fig('fig2_population_growth_rank.png')


def fig3_urbanization_trends(df):
    """
    图3：各城市城镇化率变化趋势
    方法：折线图，Y轴为城镇化率（%）
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    city_order = df[df['年份'] == 2023].set_index('城市')['城镇化率_百分比'].sort_values(ascending=False).index

    for city in city_order:
        d = df[df['城市'] == city]
        ax.plot(d['年份'], d['城镇化率_百分比'], marker='s', linewidth=2, label=city, markersize=4)

    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('城镇化率（%）', fontsize=12)
    ax.set_title('图3：各城市城镇化率变化趋势（2014-2023）', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9, frameon=True)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig('fig3_urbanization_trends.png')


def fig4_aging_trends(df):
    """
    图4：各城市老龄化率（60岁+）变化趋势
    方法：折线图，Y轴为老龄化率（%）
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    city_order = df[df['年份'] == 2023].set_index('城市')['老龄化率_百分比'].sort_values(ascending=False).index

    for city in city_order:
        d = df[df['城市'] == city]
        ax.plot(d['年份'], d['老龄化率_百分比'], marker='^', linewidth=2, label=city, markersize=4)

    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('60岁及以上人口占比（%）', fontsize=12)
    ax.set_title('图4：各城市老龄化率变化趋势（2014-2023）', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9, frameon=True)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig('fig4_aging_trends.png')


def fig5_natural_growth_trends(df):
    """
    图5：各城市人口自然增长率变化趋势
    方法：折线图，Y轴为自然增长率（‰）
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    city_order = df[df['年份'] == 2023].set_index('城市')['自然增长率_千分比'].sort_values(ascending=False).index

    for city in city_order:
        d = df[df['城市'] == city]
        ax.plot(d['年份'], d['自然增长率_千分比'], marker='D', linewidth=2, label=city, markersize=4)

    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('自然增长率（‰）', fontsize=12)
    ax.set_title('图5：各城市人口自然增长率变化趋势（2014-2023）', fontsize=14, fontweight='bold')
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='零增长线')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9, frameon=True)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig('fig5_natural_growth_trends.png')


def fig6_correlation_heatmap(df):
    """
    图6：相关系数热力图
    方法：计算所有数值变量的Pearson相关系数，用热力图展示
    """
    num_cols = ['常住人口_万人', '出生率_千分比', '死亡率_千分比',
                '自然增长率_千分比', '老龄化率_百分比', '城镇化率_百分比',
                '人均GDP_元', '居民人均可支配收入_元', '万人医院床位数_张',
                '人口增长率_百分比']

    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # 只显示下三角
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                mask=mask, square=True, linewidths=0.5,
                vmin=-1, vmax=1, cbar_kws={'shrink': 0.8},
                ax=ax, annot_kws={'fontsize': 9})
    ax.set_title('图6：各人口经济指标相关系数热力图', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    save_fig('fig6_correlation_heatmap.png')


def fig7_scatter_matrix(df):
    """
    图7：关键变量散点图矩阵
    方法：用 seaborn pairplot 展示多变量两两关系
    """
    cols = ['自然增长率_千分比', '人均GDP_元', '城镇化率_百分比',
            '老龄化率_百分比', '居民人均可支配收入_元']
    labels = ['自然增长率(‰)', '人均GDP(元)', '城镇化率(%)',
              '老龄化率(%)', '可支配收入(元)']

    plot_df = df[cols].copy()
    plot_df.columns = labels

    g = sns.pairplot(plot_df, diag_kind='kde', plot_kws={'alpha': 0.5, 's': 30},
                     corner=False)
    g.fig.suptitle('图7：关键变量散点图矩阵', fontsize=14, fontweight='bold', y=1.02)
    g.fig.set_size_inches(12, 10)
    plt.tight_layout()
    save_fig('fig7_scatter_matrix.png')


def fig8_growth_vs_gdp(df):
    """
    图8：自然增长率 vs 人均GDP 散点图（含回归线）
    方法：用不同颜色区分城市，添加整体回归趋势线
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 子图1：自然增长率 vs 人均GDP
    ax = axes[0]
    cities = df['城市'].unique()
    for city in cities:
        d = df[df['城市'] == city]
        ax.scatter(d['人均GDP_元'], d['自然增长率_千分比'],
                   label=city, s=40, alpha=0.7)
    # 添加回归线
    from numpy.polynomial.polynomial import polyfit
    x_all = df['人均GDP_元'].values
    y_all = df['自然增长率_千分比'].values
    mask = ~(np.isnan(x_all) | np.isnan(y_all))
    b, m = polyfit(x_all[mask], y_all[mask], 1)
    x_line = np.linspace(x_all[mask].min(), x_all[mask].max(), 100)
    ax.plot(x_line, b + m * x_line, 'r--', linewidth=2, alpha=0.7, label='线性趋势')
    ax.set_xlabel('人均GDP（元）', fontsize=11)
    ax.set_ylabel('自然增长率（‰）', fontsize=11)
    ax.set_title('自然增长率 vs 人均GDP', fontsize=12, fontweight='bold')
    ax.legend(fontsize=7, loc='best', ncol=2)
    ax.grid(True, alpha=0.3)

    # 子图2：自然增长率 vs 城镇化率
    ax = axes[1]
    for city in cities:
        d = df[df['城市'] == city]
        ax.scatter(d['城镇化率_百分比'], d['自然增长率_千分比'],
                   label=city, s=40, alpha=0.7)
    x_all = df['城镇化率_百分比'].values
    y_all = df['自然增长率_千分比'].values
    b, m = polyfit(x_all[mask], y_all[mask], 1)
    x_line = np.linspace(x_all[mask].min(), x_all[mask].max(), 100)
    ax.plot(x_line, b + m * x_line, 'r--', linewidth=2, alpha=0.7, label='线性趋势')
    ax.set_xlabel('城镇化率（%）', fontsize=11)
    ax.set_ylabel('自然增长率（‰）', fontsize=11)
    ax.set_title('自然增长率 vs 城镇化率', fontsize=12, fontweight='bold')
    ax.legend(fontsize=7, loc='best', ncol=2)
    ax.grid(True, alpha=0.3)

    fig.suptitle('图8：人口自然增长率与经济发展指标的关系', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_fig('fig8_growth_vs_economy.png')


def fig9_birth_death_rates(df):
    """
    图9：各城市出生率与死亡率对比（2023年）
    方法：分组柱状图，展示最新年份各城市的出生率和死亡率
    """
    df_2023 = df[df['年份'] == 2023].set_index('城市').sort_values('出生率_千分比', ascending=False)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(df_2023))
    width = 0.35

    bars1 = ax.bar(x - width/2, df_2023['出生率_千分比'], width,
                   label='出生率（‰）', color='#3498db', edgecolor='white')
    bars2 = ax.bar(x + width/2, df_2023['死亡率_千分比'], width,
                   label='死亡率（‰）', color='#e74c3c', edgecolor='white')

    ax.set_xlabel('城市', fontsize=12)
    ax.set_ylabel('率（‰）', fontsize=12)
    ax.set_title('图9：各城市出生率与死亡率对比（2023年）', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_2023.index, fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # 添加数值标签
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{bar.get_height():.1f}', ha='center', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{bar.get_height():.1f}', ha='center', fontsize=8)

    plt.tight_layout()
    save_fig('fig9_birth_death_rates_2023.png')


def fig10_radar_comparison(df):
    """
    图10：选定城市多维度雷达图对比（2023年）
    方法：雷达图展示6个代表性城市在多个维度的标准化得分
    """
    # 选取6个代表性城市
    selected = ['北京', '上海', '深圳', '成都', '武汉', '西安']
    df_2023 = df[df['年份'] == 2023].set_index('城市')

    # 选择对比维度并标准化到0-1
    dims = ['自然增长率_千分比', '老龄化率_百分比', '城镇化率_百分比',
            '人均GDP_元', '居民人均可支配收入_元', '万人医院床位数_张']
    dim_labels = ['自然增长率', '老龄化率', '城镇化率', '人均GDP', '可支配收入', '医疗资源']

    radar_df = df_2023.loc[selected, dims].copy()
    for col in dims:
        min_v, max_v = radar_df[col].min(), radar_df[col].max()
        if max_v > min_v:
            radar_df[col] = (radar_df[col] - min_v) / (max_v - min_v)

    # 雷达图需要首尾相连
    N = len(dims)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']

    for idx, city in enumerate(selected):
        values = radar_df.loc[city].values.tolist()
        values += values[:1]
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
        ax.plot(angles, values, 'o-', linewidth=2, label=city, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
    ax.set_title('图10：代表性城市多维度对比雷达图（2023年，标准化）',
                 fontsize=14, fontweight='bold', pad=30)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10, frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig('fig10_radar_comparison.png')


def fig11_boxplot_indicators(df):
    """
    图11：核心指标箱线图
    方法：展示各指标的整体分布情况和离散程度
    """
    cols = ['自然增长率_千分比', '老龄化率_百分比', '城镇化率_百分比',
            '人均GDP_元', '居民人均可支配收入_元']
    labels = ['自然增长率\n(‰)', '老龄化率\n(%)', '城镇化率\n(%)', '人均GDP\n(元)', '可支配收入\n(元)']

    fig, axes = plt.subplots(1, 5, figsize=(18, 7))

    for i, (col, label) in enumerate(zip(cols, labels)):
        ax = axes[i]
        bp = ax.boxplot(df[col].dropna(), patch_artist=True, widths=0.5)
        bp['boxes'][0].set_facecolor('#3498db')
        bp['boxes'][0].set_alpha(0.6)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label.replace('\n', ' '), fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        # 添加均值点
        mean_val = df[col].mean()
        ax.scatter(1, mean_val, color='red', s=50, zorder=5, marker='D', label=f'均值={mean_val:.1f}')
        ax.legend(fontsize=7, loc='upper right')

    fig.suptitle('图11：核心人口经济指标分布箱线图（2014-2023全数据）',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_fig('fig11_boxplot_indicators.png')


def fig12_population_pyramid_2023(df):
    """
    图12：2023年各城市人口增长类型分类
    方法：散点分类图，X轴老龄化率，Y轴自然增长率，气泡大小=人口规模
    将城市分为"增长型"、"稳定型"、"收缩型"三类
    """
    df_2023 = df[df['年份'] == 2023].copy()

    fig, ax = plt.subplots(figsize=(13, 8))

    # 根据自然增长率和老龄化率分类
    conditions = [
        (df_2023['自然增长率_千分比'] > 1),
        (df_2023['自然增长率_千分比'] > -1) & (df_2023['自然增长率_千分比'] <= 1),
        (df_2023['自然增长率_千分比'] <= -1)
    ]
    categories = ['增长型', '稳定型', '收缩型']
    colors = ['#2ecc71', '#f39c12', '#e74c3c']

    for cond, cat, color in zip(conditions, categories, colors):
        subset = df_2023[cond]
        ax.scatter(subset['老龄化率_百分比'], subset['自然增长率_千分比'],
                   s=subset['常住人口_万人'] * 0.5, c=color, alpha=0.7,
                   label=cat, edgecolors='white', linewidth=0.5)

        # 标注城市名称
        for _, row in subset.iterrows():
            ax.annotate(row['城市'], (row['老龄化率_百分比'], row['自然增长率_千分比']),
                        textcoords="offset points", xytext=(8, 5), fontsize=9,
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('老龄化率（60岁+占比 %）', fontsize=12)
    ax.set_ylabel('自然增长率（‰）', fontsize=12)
    ax.set_title('图12：2023年各城市人口增长类型分类\n（气泡大小=常住人口规模）',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig('fig12_population_type_classification.png')


# ============================================================
# 主程序
# ============================================================
def main():
    print("=" * 60)
    print("  作业一 · 探索性数据分析与可视化")
    print("=" * 60)

    # 加载数据
    df = load_data()
    print(f"\n数据加载完成: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"城市数: {df['城市'].nunique()} | 年份: {df['年份'].min()}-{df['年份'].max()}")
    print(f"已计算衍生指标: 人口增长率_百分比, 老年抚养比")

    # 生成所有图表
    print("\n--- 趋势分析图 ---")
    fig1_population_trends(df)
    fig3_urbanization_trends(df)
    fig4_aging_trends(df)
    fig5_natural_growth_trends(df)

    print("\n--- 对比分析图 ---")
    fig2_population_growth_rank(df)
    fig9_birth_death_rates(df)
    fig12_population_pyramid_2023(df)

    print("\n--- 分布与相关性图 ---")
    fig11_boxplot_indicators(df)
    fig6_correlation_heatmap(df)
    fig7_scatter_matrix(df)
    fig8_growth_vs_gdp(df)

    print("\n--- 多维对比图 ---")
    fig10_radar_comparison(df)

    print("\n" + "=" * 60)
    print(f"  全部 12 张图表已保存到: {FIG_DIR}")
    print("=" * 60)

    return df


if __name__ == '__main__':
    df = main()
