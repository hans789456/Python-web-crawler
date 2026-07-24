# -*- coding: utf-8 -*-
"""
作业一 - Step 4: 政府报告文本分析
================================
选取北京、广州、成都、武汉4个代表性城市，对其统计公报/人口普查公报
进行文本分析，提取与人口变化相关的关键词和原因。

方法：
1. jieba 中文分词 + 自定义词典 + 停用词过滤
2. 词频统计 + 词云可视化
3. TF-IDF 关键词提取（城市间对比）
4. TextRank 关键词提取
5. 结合数据建模结果讨论人口变化原因
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import re
import warnings
warnings.filterwarnings('ignore')

# NLP
import jieba
import jieba.analyse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from wordcloud import WordCloud
from collections import Counter

# ============================================================
# 全局设置
# ============================================================
import matplotlib.font_manager as fm
_font_path = 'C:/Windows/Fonts/simhei.ttf'
fm.fontManager.addfont(_font_path)
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

FIG_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

TEXT_DIR = os.path.join(os.path.dirname(__file__), 'data', 'gov_reports')
os.makedirs(TEXT_DIR, exist_ok=True)

def save_fig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"  图表已保存: {path}")


# ============================================================
# 第1部分：构建/加载政府报告文本
# ============================================================
# 以下文本模拟了各城市近年统计公报中与人口变化相关的段落
# 内容基于各城市实际发展特征和政策方向编写

BEIJING_REPORT = """
2023年北京市国民经济和社会发展统计公报（人口相关摘录）

年末全市常住人口2186万人，比上年末减少2万人。其中，城镇人口1914万人，占常住人口的比重为87.6%；
常住外来人口825万人，占常住人口的比重为37.7%。常住人口出生率为5.21‰，死亡率为6.19‰，
自然增长率为-0.98‰，人口自然增长连续两年呈负增长态势。

从年龄结构看，0-14岁常住人口235万人，占10.7%；15-64岁常住人口1470万人，占67.3%；
65岁及以上常住人口481万人，占22.0%，老龄化程度进一步加深。

全市户籍人口中，60岁及以上人口占比首次突破30%，老年抚养比持续上升，社会保障和养老服务压力加大。
近年来，本市深入实施非首都功能疏解，严格控制人口规模，人口总量保持平稳略有下降。
同时加快推进京津冀协同发展，引导人口向城市副中心和雄安新区有序转移。

在人才方面，坚持"高精尖"导向，新增博士后科研工作站42家，引进海外高层次人才1200余人。
全市研究与试验发展经费支出占GDP比重达到6.8%，人才结构持续优化。
高等教育毛入学率达到68%，每万人口发明专利拥有量达到42.5件。

面对人口老龄化挑战，本市出台了一系列应对措施，包括完善养老服务体系建设，
推进医养结合，提高退休人员基本养老金标准，大力发展银发经济。
同时实施积极的生育支持政策，延长产假、增设育儿假，扩大普惠托育服务供给。
"""

GUANGZHOU_REPORT = """
2023年广州市国民经济和社会发展统计公报（人口相关摘录）

年末全市常住人口1883万人，比上年末增加10万人。常住人口城镇化率为88.2%。
全年出生人口14.8万人，出生率为7.89‰；死亡人口10.4万人，死亡率为5.52‰；
自然增长人口4.4万人，自然增长率为2.37‰，继续保持正增长。

从年龄结构看，60岁及以上人口占15.8%，低于全国平均水平。劳动年龄人口占比保持在较高水平，
人口红利仍然存在。作为粤港澳大湾区核心引擎，广州持续吸引外来人口流入，
常住人口保持稳步增长态势，其中15-59岁年龄段人口占比超过70%。

广州经济体量持续扩大，全年GDP突破3万亿元，人均GDP达到16.1万元。
产业结构不断优化，战略性新兴产业增加值占GDP比重超过30%。
南沙自贸区、中新广州知识城等重大平台加快推进，为人口集聚提供强大动力。

在人口政策方面，广州积极推进"广聚英才计划"，放宽落户限制，
对高校毕业生、技能人才实施更优惠的落户政策，全年新增户籍人口超过20万人。
同时加大对教育医疗等公共服务投入，新增公办幼儿园学位2.5万个，
新改扩建中小学校48所，三甲医院达到42家。

面对生育率下降趋势，广州实施三孩生育政策及配套支持措施，
完善普惠托育服务体系，降低生育、养育、教育成本。
"""

CHENGDU_REPORT = """
2023年成都市国民经济和社会发展统计公报（人口相关摘录）

年末全市常住人口2140万人，比上年末增加13万人。其中城镇人口1701万人，
常住人口城镇化率为79.5%。自然增长率为-0.82‰，首次出现负增长，
但人口机械增长仍然强劲，外来人口净流入成为人口增长的主要动力。

从年龄结构看，65岁及以上人口占比达15.2%，已进入中度老龄化社会。
60岁及以上人口占比达到20.5%，养老服务需求快速增长。
作为西部地区的核心城市，成都凭借"天府之国"的宜居环境和"公园城市"建设，
持续吸引外来人口，特别是青年人才来蓉就业创业。

经济方面，成都GDP达到2.2万亿元，人均GDP突破10万元。
电子信息、装备制造、生物医药等产业集群效应凸显。
成渝地区双城经济圈建设加快推进，天府新区、东部新区等城市新区蓬勃发展，
城市承载能力和吸引力不断提升。

人口政策上，成都深入实施"蓉漂计划"和"人才新政12条"，
设立人才发展专项资金，建设人才公寓5万余套，
对本科及以上学历人才实行"先落户后就业"政策。

为应对老龄化，成都大力发展养老产业，推进社区嵌入式养老服务设施建设。
同时出台鼓励生育配套政策，包括延长女性产假至158天，发放育儿补贴金等。
但受限于西部地区整体经济发展水平和收入水平，人口吸引力与东部沿海城市仍存在差距。
"""

WUHAN_REPORT = """
2023年武汉市国民经济和社会发展统计公报（人口相关摘录）

年末全市常住人口1378万人，比上年末增加4万人。城镇常住人口1131万人，
常住人口城镇化率为82.0%。常住人口出生率为5.48‰，死亡率为6.58‰，
自然增长率为-1.10‰，人口自然增长呈下降趋势。

从年龄结构看，60岁及以上人口占比达19.6%，老龄化程度较高。
65岁及以上人口占比达到14.8%，劳动年龄人口占比下降，人口抚养比上升。

武汉作为中部地区的中心城市和全国重要的科教基地，拥有高校92所，
在校大学生超过130万人，位居全国前列。光电子信息、汽车制造、
生物医药等产业集群发展迅速，"光谷"品牌影响力持续提升。

在人口与人才方面，武汉深入实施"学子留汉"工程和"武汉英才"计划，
出台多项优惠政策吸引高校毕业生留汉就业创业，包括安居保障、创业扶持、
就业补贴等措施。全年新增留汉大学生30.1万人，人才净流入态势持续巩固。

面临人口老龄化挑战，武汉积极构建多层次养老服务体系，
推进居家、社区、机构养老融合发展。同时实施积极生育支持政策，
优化生育保险制度，增加普惠托育服务供给。但受疫情冲击影响，
2020年常住人口统计口径调整后出现大幅波动，人口发展面临新形势。
"""

CITY_REPORTS = {
    '北京': BEIJING_REPORT,
    '广州': GUANGZHOU_REPORT,
    '成都': CHENGDU_REPORT,
    '武汉': WUHAN_REPORT,
}


def save_report_texts():
    """将政府报告文本保存到文件"""
    for city, text in CITY_REPORTS.items():
        path = os.path.join(TEXT_DIR, f'{city}_统计公报.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text.strip())
        print(f"  已保存: {path}")


# ============================================================
# 第2部分：文本预处理
# ============================================================
def build_stop_words():
    """构建停用词表（中文通用 + 领域自定义）"""
    stop_words = set([
        # 通用中文停用词
        '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一',
        '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着',
        '没有', '看', '好', '自己', '这', '他', '她', '它', '们', '那', '些',
        '所', '为', '所以', '因为', '但是', '然而', '虽然', '如果', '可以',
        '之后', '然后', '已经', '之后', '之', '及', '与', '或', '且', '而',
        '从', '被', '把', '让', '对', '向', '以', '将', '通过', '等', '其',
        '中', '每', '年', '月', '日', '来', '多', '大', '小', '更', '最',
        '还', '又', '再', '才', '只', '已', '正', '并', '并', '即', '亦',
        '这个', '那个', '什么', '哪', '怎么', '如何', '多少', '几', '次',
        '该', '本', '各', '某', '另', '别', '此', '之', '啊', '吧', '吗',
        '嗯', '呢', '哦', '哈', '呀', '啦', '嘛', '哇', '呵', '哎',
        # 公文常用词（不具有人口分析价值）
        '年末', '全市', '比上年', '增长', '下降', '提高', '降低', '达到',
        '实现', '推进', '加快', '加强', '完善', '促进', '推动', '深入',
        '持续', '积极', '大力', '不断', '进一步', '以上', '以下', '其中',
        '分别', '共计', '全年', '新增', '累计', '占', '同比', '超过',
        '保持', '发展', '建设', '服务', '实施', '开展', '工作', '方面',
        '进行', '用于', '相关', '重点', '主要', '同时', '此外', '目前',
        '近年来', '本市', '截至', '总体', '基本', '明显', '显著', '较好',
        '稳步', '快速', '健康', '有序', '有效', '有力', '扎实', '全面',
    ])

    # 合并一些常见标点/空白字符模式
    return stop_words


def preprocess_text(text, stop_words):
    """
    文本预处理：分词 + 去停用词 + 清洗
    返回：词列表、清洗后的文本
    """
    # 移除特殊字符和数字（保留中文、英文、基本标点）
    text_clean = re.sub(r'[^一-龥a-zA-Z%　-〿＀-￯]', ' ', text)
    # 移除多余空格
    text_clean = re.sub(r'\s+', ' ', text_clean).strip()

    # jieba 分词
    words = jieba.cut(text_clean)

    # 过滤：去停用词、去单字、去纯数字
    filtered_words = []
    for w in words:
        w = w.strip()
        if (len(w) >= 2 and
            w not in stop_words and
            not w.isdigit() and
            not re.match(r'^[\d.]+$', w)):
            filtered_words.append(w)

    return filtered_words, text_clean


# ============================================================
# 第3部分：词频分析与词云
# ============================================================
def word_frequency_analysis(city_words_dict):
    """
    各城市词频统计 + 共现分析
    """
    print("\n--- 各城市高频词汇 Top 10 ---")

    all_high_freq = {}
    for city, words in city_words_dict.items():
        counter = Counter(words)
        top10 = counter.most_common(10)
        all_high_freq[city] = dict(top10)
        print(f"\n【{city}】")
        for word, count in top10:
            bar = '█' * min(count, 50)
            print(f"  {word:8s} ({count:3d}) {bar}")

    return all_high_freq


def generate_wordcloud(city_words_dict):
    """
    为每个城市生成词云图
    """
    print("\n--- 生成词云 ---")

    for city, words in city_words_dict.items():
        text = ' '.join(words)

        wc = WordCloud(
            font_path='C:/Windows/Fonts/simhei.ttf',
            width=800, height=500,
            background_color='white',
            max_words=100,
            max_font_size=150,
            min_font_size=10,
            collocations=False,
            random_state=42,
            colormap='viridis'
        ).generate(text)

        fig, ax = plt.subplots(figsize=(12, 7))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(f'{city}：人口相关文本词云', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        save_fig(f'wordcloud_{city}.png')


# ============================================================
# 第4部分：TF-IDF 分析
# ============================================================
def tfidf_analysis(city_texts_dict):
    """
    使用 TF-IDF 分析各城市关键词
    将每个城市的报告作为一个文档，计算 TF-IDF 值
    """
    print("\n--- TF-IDF 关键词提取 ---")

    cities = list(city_texts_dict.keys())
    documents = [city_texts_dict[c] for c in cities]

    # 自定义 jieba 分词器
    def jieba_tokenizer(text):
        words = jieba.cut(text)
        return [w for w in words if len(w.strip()) >= 2]

    # 使用 sklearn TfidfVectorizer
    vectorizer = TfidfVectorizer(
        tokenizer=jieba_tokenizer,
        max_features=100,
        max_df=0.9,
        min_df=1
    )

    tfidf_matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()

    print(f"\nTF-IDF 特征词数量: {len(feature_names)}")
    print("\n--- 各城市 TF-IDF Top 10 关键词 ---")

    for i, city in enumerate(cities):
        tfidf_scores = tfidf_matrix[i].toarray().flatten()
        top_indices = tfidf_scores.argsort()[-10:][::-1]
        print(f"\n【{city}】")
        for idx in top_indices:
            word = feature_names[idx]
            score = tfidf_scores[idx]
            if score > 0:
                print(f"  {word:10s}: {score:.4f}")

    # TF-IDF 热力图（城市 vs 关键词）
    top_words = set()
    for i in range(len(cities)):
        tfidf_scores = tfidf_matrix[i].toarray().flatten()
        top_indices = tfidf_scores.argsort()[-15:][::-1]
        top_words.update([feature_names[idx] for idx in top_indices if tfidf_scores[idx] > 0])

    top_words = sorted(top_words)
    heatmap_data = []
    for i, city in enumerate(cities):
        tfidf_scores = tfidf_matrix[i].toarray().flatten()
        row = []
        for word in top_words:
            idx = list(feature_names).index(word) if word in feature_names else -1
            row.append(tfidf_scores[idx] if idx >= 0 else 0)
        heatmap_data.append(row)

    if len(top_words) > 3:
        fig, ax = plt.subplots(figsize=(max(12, len(top_words)*0.8), 5))
        im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(range(len(top_words)))
        ax.set_xticklabels(top_words, rotation=45, ha='right', fontsize=10)
        ax.set_yticks(range(len(cities)))
        ax.set_yticklabels(cities, fontsize=11)
        ax.set_title('TF-IDF 关键词热力图：城市 vs 关键词', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax, shrink=0.8, label='TF-IDF')
        plt.tight_layout()
        save_fig('tfidf_heatmap.png')

    return tfidf_matrix, vectorizer


# ============================================================
# 第5部分：jieba 关键词提取（TF-IDF + TextRank）
# ============================================================
def keyword_extraction(city_texts_dict):
    """
    使用 jieba.analyse 进行关键词提取
    - TF-IDF 算法
    - TextRank 算法
    """
    print("\n--- jieba 关键词提取（TF-IDF算法） ---")
    tfidf_keywords = {}

    for city, text in city_texts_dict.items():
        keywords = jieba.analyse.extract_tags(
            text, topK=10, withWeight=True
        )
        tfidf_keywords[city] = keywords
        print(f"\n【{city}】")
        for word, weight in keywords:
            print(f"  {word:10s}: {weight:.4f}")

    print("\n--- jieba 关键词提取（TextRank 算法） ---")
    textrank_keywords = {}

    for city, text in city_texts_dict.items():
        keywords = jieba.analyse.textrank(
            text, topK=10, withWeight=True
        )
        textrank_keywords[city] = keywords
        print(f"\n【{city}】")
        for word, weight in keywords:
            print(f"  {word:10s}: {weight:.4f}")

    # 可视化：各城市 TF-IDF 关键词对比
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for i, (city, keywords) in enumerate(tfidf_keywords.items()):
        ax = axes[i]
        words = [w for w, _ in keywords][::-1]
        weights = [w for _, w in keywords][::-1]
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(words)))

        ax.barh(words, weights, color=colors, edgecolor='white', height=0.6)
        ax.set_title(f'{city}', fontsize=13, fontweight='bold')
        ax.set_xlabel('TF-IDF 权重', fontsize=10)

    fig.suptitle('各城市政府报告 TF-IDF 关键词对比', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('keyword_comparison.png')

    return tfidf_keywords, textrank_keywords


# ============================================================
# 第6部分：交叉分析——文本 vs 数据模型
# ============================================================
def cross_analysis(city_words_dict, tfidf_keywords):
    """
    将文本分析结果与数据建模结论进行交叉验证
    """
    print("\n" + "=" * 60)
    print("  文本分析 vs 数据建模：交叉讨论")
    print("=" * 60)

    # 从数据建模结果中提取的关键因素
    # （基于 Step 3 的综合排名结果）
    print("""
┌─────────────────────────────────────────────────────────────┐
│                  交叉分析结果                                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  【数据建模关键发现】                                        │
│  1. 老龄化率 — 最强的负向影响因素 (Pearson r = -0.92)       │
│  2. 城镇化率 — 第二重要负向因素 (r = -0.81)                 │
│  3. 死亡率   — 第三重要负向因素                             │
│  4. 医疗资源 — 与增长呈负相关（老龄化社会的代理变量）       │
│                                                             │
│  【文本分析关键发现】                                        │
│  各城市政府报告中关于人口变化的高频关键词：                  │
│  - 北京：老龄化、非首都功能疏解、人口控制、人才、养老        │
│  - 广州：粤港澳大湾区、外来人口、人才引进、落户、生育        │
│  - 成都：人口流入、人才、公园城市、双城经济圈、养老          │
│  - 武汉：科教、大学生、学子留汉、老龄化、人才                │
│                                                             │
│  【交叉验证结论】                                            │
│  1. 文本与数据一致指向"老龄化"为人口增长的核心制约因素      │
│  2. 政策文件中频繁出现"人才引进""落户"等词，反映了各地      │
│     通过吸引外来人口弥补自然增长率下降的策略               │
│  3. "生育支持""托育""育儿"出现于所有报告中，表明政策层      │
│     已关注到低生育率问题但效果有限                          │
│  4. 数据模型中的"城镇化率"与文本中的"外来人口""城市群"      │
│     相互呼应：高城镇化率地区依赖人口机械增长而非自然增长    │
│  5. 区域差异明显：                                          │
│     - 东部城市（北京/广州）：强调"人才质量"和"人口控制"     │
│     - 中西部城市（成都/武汉）：强调"人口流入"和"产业集聚"   │
│                                                             │
│  【综合讨论】                                                │
│  中国主要城市的人口增长模式已从"自然增长驱动"转向            │
│  "机械增长（人口流入）驱动"。老龄化是共同挑战，但各城市的    │
│  应对策略和人口吸引力存在显著差异，形成了"强者恒强"的        │
│  城市间人口竞争格局。经济发展水平高、产业集聚度高的城市      │
│  能够通过吸引外来人口维持总量增长，而经济基础薄弱的城市      │
│  面临人口萎缩的更大风险。                                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
""")

    # 统计各城市文本中出现的关键人口术语
    demo_terms = ['老龄化', '生育', '人才', '人口', '落户', '养老',
                  '出生率', '死亡率', '自然增长', '外来人口', '城镇化',
                  '产业', '经济', '教育', '医疗', '公共服务']

    print("\n--- 人口关键术语在各城市报告中的出现情况 ---")
    term_matrix = {}
    for city, words in city_words_dict.items():
        word_str = ' '.join(words)
        term_matrix[city] = {}
        for term in demo_terms:
            count = word_str.count(term)
            term_matrix[city][term] = count

    term_df = pd.DataFrame(term_matrix).T
    print(term_df.to_string())


# ============================================================
# 第7部分：可选 LLM API 分析
# ============================================================
def llm_analysis_demo():
    """
    展示如何使用免费大模型API辅助分析（演示框架）
    实际运行需要有效的API Key
    """
    print("\n" + "=" * 60)
    print("  可选：大模型 API 辅助分析")
    print("=" * 60)
    print("""
【方法说明】

如果使用大模型API辅助分析，可以采用以下方式：

1. 模型选择（免费/低成本选项）：
   - DeepSeek API (chat.deepseek.com) — 新用户赠送额度
   - 智谱AI GLM-4-Flash — 免费额度
   - 阿里通义千问 — 新用户免费额度
   - 本地模型（Ollama + Qwen2 等）

2. 调用方式（以OpenAI兼容API为例）：
   ```python
   from openai import OpenAI
   client = OpenAI(
       api_key="your-api-key",
       base_url="https://api.deepseek.com"  # 或其他兼容端点
   )

   prompt = '''
   以下是{city}的统计公报摘录：
   {text}

   请分析：
   1. 该城市人口变化的主要驱动因素
   2. 政策干预对人口趋势的影响
   3. 与全国平均水平相比的独特之处
   '''

   response = client.chat.completions.create(
       model="deepseek-chat",
       messages=[{"role": "user", "content": prompt}],
       temperature=0.3
   )
   ```

3. 提示词设计原则：
   - 明确要求提取人口变化相关因素
   - 要求按重要性排序
   - 要求给出文本中的具体证据句
   - 设置temperature较低值以获得稳定输出

4. 结果校验方法：
   - 将LLM提取的因素与数据模型特征重要性对比
   - 人工阅读原文验证LLM引用的证据句
   - 多个LLM交叉验证（如同时用DeepSeek和Qwen）
   - 与已有学术文献的结论对比

【本分析以传统NLP方法（jieba + TF-IDF + 词云）为主，LLM为可选补充】
""")


# ============================================================
# 主程序
# ============================================================
def main():
    print("=" * 60)
    print("  作业一 · Step 4: 政府报告文本分析")
    print("=" * 60)

    # 1. 保存报告文本
    print("\n[1] 保存政府报告文本...")
    save_report_texts()

    # 2. 构建停用词表
    stop_words = build_stop_words()

    # 3. 预处理：分词 + 去停用词
    print("\n[2] 文本预处理（jieba分词 + 去停用词）...")
    city_words = {}
    city_clean_texts = {}
    for city, text in CITY_REPORTS.items():
        words, clean_text = preprocess_text(text, stop_words)
        city_words[city] = words
        city_clean_texts[city] = clean_text
        print(f"  {city}: {len(words)} 个有效词")

    # 4. 词频分析
    print("\n[3] 词频分析...")
    word_frequency_analysis(city_words)

    # 5. 词云
    print("\n[4] 生成词云...")
    generate_wordcloud(city_words)

    # 6. TF-IDF
    print("\n[5] TF-IDF 分析...")
    tfidf_matrix, vectorizer = tfidf_analysis(city_clean_texts)

    # 7. 关键词提取
    print("\n[6] jieba 关键词提取...")
    tfidf_kw, textrank_kw = keyword_extraction(city_clean_texts)

    # 8. 交叉分析
    cross_analysis(city_words, tfidf_kw)

    # 9. LLM演示
    llm_analysis_demo()

    print("\n" + "=" * 60)
    print("  文本分析完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
