# -*- coding: utf-8 -*-
"""
作业二 - Step 3: 评论多维分析
=============================
对B站排行榜视频的评论进行多维度文本分析。

方法：
1. 基于词典的情感分析（正面/负面/中性占比）
2. 词频统计 + 词云可视化
3. TF-IDF 关键词提取（分区间对比）
4. K-Means 文本聚类（3-5类）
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

# NLP
import jieba
import jieba.analyse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from wordcloud import WordCloud
from collections import Counter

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
# 停用词构建
# ============================================================
def build_stop_words():
    base_stops = {
        '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一',
        '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着',
        '没有', '看', '好', '自己', '这', '他', '她', '它', '们', '那', '些',
        '这个', '那个', '什么', '怎么', '哪', '为什么', '还是', '还', '但是',
        '可以', '觉得', '因为', '所以', '如果', '虽然', '不过', '然后', '之后',
        '真的', '太', '非常', '比较', '特别', '一点', '有点', '就是', '的话',
        '吗', '呢', '吧', '啊', '哦', '哈', '嘛', '呀', '哎', '嗯', '啦',
        '的', '地', '得', '之', '与', '及', '或', '对', '把', '被', '让',
        '从', '以', '为', '向', '跟', '同', '给', '当', '于', '按', '比',
        '更', '最', '只', '才', '又', '再', '等等', '等等等', '…', '……',
        '没', '来', '中', '大', '小', '多', '少', '能', '想', '做', '用',
        '过', '出', '到', '已', '等', '将', '即', '另', '各', '其', '她',
        '它', '们', '谁', '啥', '咋', '别', '被', '您', '乃', '俺',
    }
    return base_stops


def preprocess_text(texts, stop_words):
    """分词并去停用词"""
    words_list = []
    for text in texts:
        words = jieba.lcut(str(text))
        words = [w.strip() for w in words
                 if w.strip() and len(w.strip()) > 1
                 and w not in stop_words
                 and not w.isdigit()
                 and not all(ord(c) < 128 for c in w)]  # 保留含中文的词
        words_list.append(words)
    return words_list


# ============================================================
# 情感词典
# ============================================================
POSITIVE_WORDS = {
    '好', '棒', '赞', '喜欢', '爱', '支持', '加油', '厉害', '优秀', '强',
    '太棒', '不错', '精彩', '好看', '好听', '牛', '神', '绝', '满分',
    '笑死', '有趣', '硬核', '宝藏', '高质量', '专业', '用心', '感谢',
    '三连', '关注', '推荐', '收藏', '好评', '满意', '惊艳', '完美',
    'yyds', '优秀', '燃', '上头', '治愈', '走心', '到位', '炸裂',
    '经典', '舒服', '强推', '膜拜', '大佬', '细', '细节', '良心',
}

NEGATIVE_WORDS = {
    '差', '烂', '不好', '失望', '无聊', '垃圾', '水', '标题党',
    '敷衍', '粗糙', '审美疲劳', '拖沓', '一般般', '不喜欢',
    '没意思', '不好看', '难听', '无语', '恶心', '尴尬',
    '不行', '还行吧', '凑合', '勉强', '翻车', '拉胯',
}


def analyze_sentiment(comments_df):
    """基于词典的情感分析"""
    sentiments = []
    for _, row in comments_df.iterrows():
        text = str(row['comment'])
        # 如果已有标注，优先使用
        if 'sentiment' in row and row['sentiment'] in ['pos', 'neg', 'neu']:
            sentiments.append(row['sentiment'])
            continue

        words = jieba.lcut(text)
        pos_count = sum(1 for w in words if w in POSITIVE_WORDS)
        neg_count = sum(1 for w in words if w in NEGATIVE_WORDS)

        if pos_count > neg_count:
            sentiments.append('pos')
        elif neg_count > pos_count:
            sentiments.append('neg')
        else:
            sentiments.append('neu')

    comments_df = comments_df.copy()
    comments_df['predicted_sentiment'] = sentiments
    return comments_df


# ============================================================
# 图1: 情感分析结果
# ============================================================
def fig_sentiment_analysis(comments_df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 整体情感分布
    sent_counts = comments_df['sentiment'].value_counts()
    sent_labels = {'pos': '正面', 'neg': '负面/中性'}
    colors_map = {'pos': '#2ecc71', 'neg': '#e74c3c'}
    labels = [sent_labels.get(k, k) for k in sent_counts.index]
    colors = [colors_map.get(k, 'gray') for k in sent_counts.index]

    wedges, texts, autotexts = axes[0].pie(
        sent_counts.values, labels=labels, autopct='%1.1f%%',
        colors=colors, startangle=90, explode=(0.02, 0.02)
    )
    for t in autotexts:
        t.set_fontsize(11)
    axes[0].set_title('整体评论情感分布', fontsize=13, fontweight='bold')

    # 各分区情感对比
    cat_sent = comments_df.groupby('tname')['sentiment'].value_counts().unstack(fill_value=0)
    if 'pos' in cat_sent.columns and 'neg' in cat_sent.columns:
        cat_sent['正面占比'] = cat_sent['pos'] / (cat_sent['pos'] + cat_sent['neg']) * 100
        top_cats = cat_sent.nlargest(8, 'pos')[['正面占比']].sort_values('正面占比')

        bars = axes[1].barh(top_cats.index, top_cats['正面占比'], color='#2ecc71', edgecolor='white')
        axes[1].axvline(70, color='red', linestyle='--', alpha=0.5, label='整体均值(70%)')
        for bar, v in zip(bars, top_cats['正面占比']):
            axes[1].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                         f'{v:.1f}%', va='center', fontsize=9)
        axes[1].set_xlabel('正面评论占比 (%)', fontsize=11)
        axes[1].set_title('各分区正面评论占比', fontsize=13, fontweight='bold')
        axes[1].legend(fontsize=8)

    fig.suptitle('图10：评论情感分析', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig10_sentiment_analysis.png')


# ============================================================
# 图2: 词云
# ============================================================
def fig_wordcloud(comments_df):
    all_text = ' '.join(comments_df['comment'].tolist())
    stop_words = build_stop_words()

    # 分词
    words = jieba.lcut(all_text)
    words = [w for w in words if w not in stop_words and len(w) > 1]
    text_for_wc = ' '.join(words)

    wc = WordCloud(
        font_path='C:/Windows/Fonts/simhei.ttf',
        width=800, height=500,
        background_color='white',
        max_words=100,
        max_font_size=150,
        min_font_size=10,
        colormap='viridis',
        collocations=False,
    ).generate(text_for_wc)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title('图11：排行榜视频评论词云', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    save_fig('fig11_wordcloud.png')


# ============================================================
# 图3: TF-IDF 关键词热力图（分区对比）
# ============================================================
def fig_tfidf_heatmap(comments_df):
    # 按分区聚合评论文本
    cat_texts = comments_df.groupby('tname')['comment'].apply(lambda x: ' '.join(x))
    # 选评论数最多的8个分区
    top_cats = comments_df['tname'].value_counts().head(8).index
    cat_texts = cat_texts[cat_texts.index.isin(top_cats)]

    stop_words = build_stop_words()

    # TF-IDF
    tfidf = TfidfVectorizer(
        max_features=15,
        tokenizer=lambda x: [w for w in jieba.lcut(x) if w not in stop_words and len(w) > 1],
        max_df=0.9, min_df=2
    )

    try:
        tfidf_matrix = tfidf.fit_transform(cat_texts.values)
        feature_names = tfidf.get_feature_names_out()

        if len(feature_names) > 0:
            tfidf_df = pd.DataFrame(
                tfidf_matrix.toarray(),
                index=cat_texts.index,
                columns=feature_names
            )

            fig, ax = plt.subplots(figsize=(14, 6))
            sns.heatmap(tfidf_df, annot=True, fmt='.2f', cmap='YlOrRd',
                        xticklabels=feature_names, yticklabels=tfidf_df.index,
                        annot_kws={'fontsize': 8}, ax=ax)
            ax.set_title('图12：各分区评论 TF-IDF 关键词热力图', fontsize=14, fontweight='bold')
            plt.xticks(rotation=45, ha='right', fontsize=9)
            plt.yticks(rotation=0, fontsize=9)
            plt.tight_layout()
            save_fig('fig12_tfidf_heatmap.png')

            # 输出每个分区的Top关键词
            print("\n--- 各分区 TF-IDF Top5 关键词 ---")
            for cat in tfidf_df.index:
                top_words = tfidf_df.loc[cat].nlargest(5)
                print(f"\n[{cat}]")
                for w, v in top_words.items():
                    print(f"  {w}: {v:.3f}")
        else:
            print("TF-IDF: 未提取到足够关键词")

    except Exception as e:
        print(f"TF-IDF分析出错: {e}")


# ============================================================
# 图4: K-Means 文本聚类
# ============================================================
def fig_clustering(comments_df):
    stop_words = build_stop_words()

    # 用TF-IDF向量化
    tfidf = TfidfVectorizer(
        max_features=100,
        tokenizer=lambda x: [w for w in jieba.lcut(x) if w not in stop_words and len(w) > 1],
        max_df=0.8, min_df=2
    )

    try:
        comments_text = comments_df['comment'].tolist()
        X = tfidf.fit_transform(comments_text)

        if X.shape[0] < 15 or X.shape[1] < 5:
            print("聚类: 数据量不足以进行有意义的聚类")
            return

        # K-Means (k=4)
        n_clusters = 4
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        comments_df['cluster'] = kmeans.fit_predict(X)

        # PCA降维可视化
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X.toarray())

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        # 聚类散点图
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
        for c in range(n_clusters):
            mask = (comments_df['cluster'] == c).values
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                        c=colors[c], label=f'聚类{c+1}', alpha=0.6, s=30)
        ax1.set_xlabel('PCA 维度1', fontsize=11)
        ax1.set_ylabel('PCA 维度2', fontsize=11)
        ax1.set_title(f'K-Means 文本聚类 (k={n_clusters})', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=9)

        # 各聚类数量分布
        cluster_counts = comments_df['cluster'].value_counts().sort_index()
        bars = ax2.bar([f'聚类{i+1}' for i in cluster_counts.index],
                       cluster_counts.values, color=colors, edgecolor='white')
        for bar, v in zip(bars, cluster_counts.values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     str(v), ha='center', fontsize=10, fontweight='bold')
        ax2.set_ylabel('评论数量', fontsize=11)
        ax2.set_title('各聚类评论数量', fontsize=13, fontweight='bold')

        # 输出每个聚类的Top词
        feature_names = tfidf.get_feature_names_out()
        print("\n--- K-Means 聚类关键词 ---")
        for c in range(n_clusters):
            mask = (comments_df['cluster'] == c).values
            if mask.sum() > 0:
                centroid = X[mask].mean(axis=0).A1
                top_indices = centroid.argsort()[-5:][::-1]
                top_words = [(feature_names[i], centroid[i]) for i in top_indices]
                print(f"\n聚类{c+1} ({mask.sum()}条评论):")
                for w, v in top_words:
                    if v > 0:
                        print(f"  {w}: {v:.3f}")

        fig.suptitle('图13：评论文本聚类分析', fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        save_fig('fig13_clustering.png')

        print(f"\nPCA 解释方差比: {pca.explained_variance_ratio_}")
        print(f"前2个主成分累计解释: {pca.explained_variance_ratio_.sum():.1%}")

    except Exception as e:
        print(f"聚类分析出错: {e}")


# ============================================================
# 图5: 各分区评论数量与互动关系
# ============================================================
def fig_comment_vs_engagement(comments_df, ranking_df):
    cat_comment_count = comments_df.groupby('tname').size().sort_values(ascending=False).head(10)
    cat_engagement = ranking_df.groupby('tname').agg(
        平均播放量=('view', 'mean'),
        平均评论数=('reply', 'mean'),
    ).loc[cat_comment_count.index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 各分区评论数
    bars = ax1.bar(cat_comment_count.index, cat_comment_count.values,
                   color=plt.cm.viridis(np.linspace(0.2, 0.9, len(cat_comment_count))))
    ax1.set_xticklabels(cat_comment_count.index, rotation=30, ha='right', fontsize=9)
    ax1.set_ylabel('模拟评论数', fontsize=11)
    ax1.set_title('各分区评论数量分布', fontsize=12, fontweight='bold')

    # 平均播放量 vs 平均评论数
    for i, cat in enumerate(cat_engagement.index):
        ax2.scatter(cat_engagement.loc[cat, '平均播放量'] / 1e4,
                    cat_engagement.loc[cat, '平均评论数'] / 1000,
                    s=100, label=cat, alpha=0.7)
    ax2.set_xlabel('平均播放量（万）', fontsize=11)
    ax2.set_ylabel('平均评论数（千）', fontsize=11)
    ax2.set_title('分区平均播放量 vs 评论数', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=7, loc='upper left', ncol=2)

    fig.suptitle('图14：评论与互动关系分析', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig14_comment_vs_engagement.png')


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("  作业二 - Step 3: 评论多维分析")
    print("=" * 60)

    # 加载数据
    comments_df = pd.read_csv(os.path.join(DATA_DIR, 'all_comments.csv'))
    ranking_df = pd.read_csv(os.path.join(DATA_DIR, 'ranking_data.csv'))
    print(f"\n加载评论数据: {len(comments_df)} 条")

    # 情感分析
    print("\n[1] 情感分析...")
    comments_df = analyze_sentiment(comments_df)
    pos_pct = (comments_df['sentiment'] == 'pos').mean() * 100
    print(f"  正面评论占比: {pos_pct:.1f}%")
    fig_sentiment_analysis(comments_df)

    # 词云
    print("\n[2] 生成词云...")
    fig_wordcloud(comments_df)

    # TF-IDF
    print("\n[3] TF-IDF 关键词分析...")
    fig_tfidf_heatmap(comments_df)

    # 聚类
    print("\n[4] K-Means 聚类...")
    fig_clustering(comments_df)

    # 评论与互动
    print("\n[5] 评论与互动关系...")
    fig_comment_vs_engagement(comments_df, ranking_df)

    print(f"\n{'='*60}")
    print(f"  评论分析完成！图表已保存到: {FIG_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
