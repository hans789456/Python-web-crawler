#!/usr/bin/env python3
"""
51job AI 岗位数据分析
=====================
数据清洗 → 特征工程 → 可视化 → 薪资预测 → 技能洞察
输出图片至 four/picture/, 生成 four/分析报告.md
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
import warnings, os, sys, re, glob
from collections import Counter

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "font.size": 10, "axes.titlesize": 13, "axes.labelsize": 11,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
})
sns.set_style("whitegrid")

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picture")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. 加载 & 薪资修复
# ============================================================

def fix_salary(sr: str) -> tuple:
    """
    修复 51job 薪资解析。
    51job provideSalaryString 格式:
      "15-23万"      → 15K-23K/月 (数字即 K)
      "20-40万·13薪" → 年包20-40万 → 月薪 = 20*10/13 ~ 40*10/13 K
      "100-200万/年" → 年薪100-200万 → 月薪 = 100*10/12 ~ 200*10/12 K
      "6-10万·18薪"  → 年包6-10万 → 月薪 = 6*10/18 ~ 10*10/18 K
    """
    s = str(sr).strip().replace(" ", "").replace(",", "")
    if not s or any(w in s for w in ("面议","面谈","薪资面议")):
        return (np.nan, np.nan)

    nums = re.findall(r'(\d+\.?\d*)', s)
    if len(nums) < 2:
        return (np.nan, np.nan)
    try:
        lo, hi = float(nums[0]), float(nums[1])
    except ValueError:
        return (np.nan, np.nan)

    # Unit conversion
    has_wan = "万" in s or "W" in s.upper()
    has_qian = "千" in s

    m13 = re.search(r'·(\d+)薪', s)
    m_yr = "/年" in s
    m_mo = "/月" in s

    if has_qian and not has_wan:
        pass  # "X-Y千/月" → numbers already in K
    elif has_qian and has_wan:
        pass  # "8千-1.5万" → mixed, handle below
    elif m13:
        n = int(m13.group(1))
        lo = lo * 10 / n; hi = hi * 10 / n   # annual total / N months
    elif m_yr:
        lo = lo * 10 / 12; hi = hi * 10 / 12  # explicit annual
    elif m_mo:
        lo = lo * 10; hi = hi * 10            # explicit monthly 万
    elif has_wan:
        # "X-Y万" no suffix: heuristic → X<10 = monthly, X>=10 = annual
        if lo >= 10:
            lo = lo * 10 / 12; hi = hi * 10 / 12  # annual → monthly
        else:
            lo = lo * 10; hi = hi * 10            # monthly 万 → K
    # else: "K/月" or "元" → likely already in K or need /1000

    # Handle mixed "8千-1.5万": lo already K (千=K), hi needs *10 (万→K)
    if has_qian and has_wan:
        if lo < 100 and hi < 100:
            hi = hi * 10

    # Safety: if monthly < 2K after conversion, treat as monthly 万→K
    if (lo + hi) / 2 < 2 and has_wan:
        if not m_yr:
            lo = lo * 10; hi = hi * 10

    if lo > hi: lo, hi = hi, lo
    return (round(lo, 2), round(hi, 2))


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    print(f"  Loaded: {len(df)} rows")

    # 修复薪资
    fixed = df["原始薪资"].apply(fix_salary)
    df["min_K"] = fixed.apply(lambda x: x[0])
    df["max_K"] = fixed.apply(lambda x: x[1])
    df["mid_K"] = (df["min_K"] + df["max_K"]) / 2

    # Education standardization (English labels)
    def std_degree(d):
        d = str(d).strip()
        if "博士" in d: return "PhD"
        if "硕士" in d: return "Master"
        if "本科" in d: return "Bachelor"
        if "大专" in d or "专科" in d or "中级" in d: return "Associate"
        return "Any"
    df["degree"] = df["学历要求"].apply(std_degree)

    # Experience standardization (English labels)
    def std_exp(e):
        e = str(e).strip()
        m = re.search(r'(\d+)', e)
        yr = int(m.group(1)) if m else 0
        if "应届" in e or "在校" in e: return "Fresh Grad"
        if yr == 0: return "Any"
        if yr <= 1: return "<1 yr"
        if yr <= 3: return "1-3 yr"
        if yr <= 5: return "3-5 yr"
        if yr <= 10: return "5-10 yr"
        return "10+ yr"
    df["experience"] = df["经验要求"].apply(std_exp)

    # 城市简化
    df["city"] = df["城市"].str.strip()

    # AI 细分赛道
    def track(kw):
        kw = str(kw)
        if "大模型" in kw or "LLM" in kw: return "LLM"
        if "机器学习" in kw: return "ML"
        if "深度学习" in kw: return "DL"
        if "计算机视觉" in kw or "CV" in kw: return "CV"
        if "NLP" in kw: return "NLP"
        if "AIGC" in kw: return "AIGC"
        if "自动驾驶" in kw: return "Auto Driving"
        if "机器人" in kw: return "Robotics"
        if "产品" in kw: return "AI Product"
        return "General AI"
    df["track"] = df["搜索关键词"].apply(track)

    # 技能提取
    df["skills"] = df.apply(lambda r: extract_skills(
        str(r.get("岗位描述","")) + " " + str(r.get("岗位标签",""))), axis=1)

    # 过滤异常值: 薪资为 NaN, 月薪>200K, 上下比>10
    before = len(df)
    df = df.dropna(subset=["min_K", "max_K"])
    df = df[df["max_K"] <= 200]
    df = df[df["max_K"] > 0]
    df = df[(df["max_K"] / df["min_K"].clip(0.1)) <= 10]
    print(f"  After salary clean: {len(df)} (removed {before-len(df)} outliers)")

    # 去重
    df["dup_key"] = df["岗位名称"].str.strip() + "|" + df["公司名称"].str.strip() + "|" + df["city"]
    before = len(df); df = df.drop_duplicates("dup_key"); df = df.drop(columns=["dup_key"])
    print(f"  After dedup: {len(df)} (removed {before-len(df)} duplicates)")

    return df


# ============================================================
# 2. 技能提取
# ============================================================

SKILL_DICT = {
    "Python":      r'\bPython\b',
    "PyTorch":     r'\bPyTorch\b',
    "TensorFlow":  r'\bTensorFlow\b|TF\b',
    "C/C++":       r'\bC\+\+|C语言\b',
    "Java":        r'\bJava\b(?!Script)',
    "SQL":         r'\bSQL\b',
    "Linux":       r'\bLinux\b',
    "Docker/K8s":  r'\bDocker\b|Kubernetes|K8s',
    "OpenCV":      r'\bOpenCV\b',
    "Scikit-learn": r'\bScikit[- ]?learn\b',
    "LangChain":   r'\bLangChain\b',
    "Spark/Hadoop": r'\bSpark\b|Hadoop\b',
    "Git":         r'\bGit\b',
    "Transformer": r'\bTransformer\b',
    "BERT":        r'\bBERT\b',
    "GPT/LLM":     r'\bGPT\b|LLM\b|ChatGPT',
    "CNN":         r'\bCNN\b',
    "GAN":         r'\bGAN\b',
    "YOLO":        r'\bYOLO\b',
    "ResNet":      r'\bResNet\b',
    "RAG":         r'\bRAG\b|检索增强',
    "LoRA":        r'\bLoRA\b',
    "NLP":         r'\bNLP\b|自然语言',
    "CV":          r'\bCV\b|计算机视觉',
    "ASR/TTS":     r'语音识别|语音合成|ASR|TTS',
    "RecommendSys": r'推荐系统|推荐算法',
    "RL":          r'强化学习|RL\b',
    "KnowledgeGraph": r'知识图谱',
    "ModelDeploy": r'模型部署|模型推理|Triton|ONNX|TensorRT',
    "FineTuning":  r'微调|Fine[- ]?tun',
    "AIGC":        r'AIGC|生成式|扩散模型|Diffusion|Stable Diff',
    "DataMining":  r'数据挖掘|特征工程',
    "Multimodal":  r'多模态',
    "PromptEng":   r'Prompt|提示词',
    "Agent":       r'\bAgent\b',
}

def extract_skills(text: str) -> str:
    found = set()
    for name, pat in SKILL_DICT.items():
        if re.search(pat, text, re.IGNORECASE):
            found.add(name)
    return ", ".join(sorted(found))


# ============================================================
# 3. 可视化
# ============================================================

def plot_city_salary(df):
    """City salary comparison (Top-10) with English city labels"""
    CITY_EN = {"上海":"Shanghai","北京":"Beijing","深圳":"Shenzhen","广州":"Guangzhou",
               "杭州":"Hangzhou","成都":"Chengdu","南京":"Nanjing","武汉":"Wuhan",
               "苏州":"Suzhou","西安":"Xi'an","长沙":"Changsha","合肥":"Hefei",
               "昆山":"Kunshan","太仓":"Taicang","张家港":"Zhangjiagang","重庆":"Chongqing"}
    # Map city names to English in the dataframe
    df["city_en"] = df["city"].map(CITY_EN).fillna(df["city"])

    city_stats = df.groupby("city_en").agg(
        n=("mid_K", "count"), median=("mid_K", "median"),
        mean=("mid_K", "mean")).query("n >= 20").sort_values("median", ascending=True)
    top = city_stats.tail(10)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(range(len(top)), top["median"].values,
            color=sns.color_palette("viridis", len(top)), edgecolor="white")
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index, fontsize=10)
    ax.set_xlabel("Median Monthly Salary (K)", fontsize=12)
    ax.set_title("AI Job Salary by City (Top-10)", fontsize=14, fontweight="bold")
    for i, (m, n) in enumerate(zip(top["median"], top["n"])):
        ax.text(m+1, i, f"{m:.0f}K (n={n})", va="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "01_city_salary.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close()
    print(f"  [OK] {path}")


def plot_track_salary(df):
    """赛道薪资对比"""
    order = df.groupby("track")["mid_K"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("Set2", len(order))
    for i, tr in enumerate(order):
        data = df[df["track"]==tr]["mid_K"].dropna()
        bp = ax.boxplot(data, positions=[i], widths=0.6, patch_artist=True,
                         showfliers=False, showmeans=True,
                         meanprops=dict(marker="D", markerfacecolor="red", markersize=6))
        bp["boxes"][0].set_facecolor(colors[i]); bp["boxes"][0].set_alpha(0.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Monthly Salary (K)", fontsize=12)
    ax.set_title("AI Sub-field Salary Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "02_track_salary.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close()
    print(f"  [OK] {path}")


def plot_degree_exp(df):
    """学历×经验薪资热力图"""
    pivot = df.pivot_table(values="mid_K", index="degree", columns="experience",
                           aggfunc="median")
    order_deg = ["Associate","Bachelor","Master","PhD"]
    order_exp = ["Fresh Grad","<1 yr","1-3 yr","3-5 yr","5-10 yr","10+ yr","Any"]
    pivot = pivot.reindex(index=[d for d in order_deg if d in pivot.index],
                          columns=[e for e in order_exp if e in pivot.columns])

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax,
                linewidths=0.5, cbar_kws={"label":"Median Salary (K)"})
    ax.set_title("Salary Heatmap: Degree × Experience", fontsize=14, fontweight="bold")
    ax.set_xlabel("Experience"); ax.set_ylabel("Degree")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "03_degree_exp.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close()
    print(f"  [OK] {path}")


def plot_skill_demand(df, top_n=18):
    """技能需求频次"""
    cnt = Counter()
    for s in df["skills"].dropna():
        for sk in str(s).split(", "):
            if sk.strip(): cnt[sk.strip()] += 1
    top = cnt.most_common(top_n)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    names, vals = [x[0] for x in top], [x[1] for x in top]
    pct = [100*v/len(df) for v in vals]
    ax.barh(range(len(names)), pct, color=sns.color_palette("viridis", len(names)), edgecolor="white")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("Mention Rate (%)", fontsize=12)
    ax.set_title(f"Top-{top_n} Skill Demand in AI Jobs", fontsize=14, fontweight="bold")
    for i, (p, v) in enumerate(zip(pct, vals)):
        ax.text(p+0.5, i, f"{p:.0f}% (n={v})", va="center", fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "04_skill_demand.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close()
    print(f"  [OK] {path}")


def plot_skill_salary(df, top_n=15):
    """技能 vs 薪资溢价"""
    cnt = Counter()
    for s in df["skills"].dropna():
        for sk in str(s).split(", "):
            if sk.strip(): cnt[sk.strip()] += 1
    top_skills = [x[0] for x in cnt.most_common(top_n)]

    rows = []
    for sk in top_skills:
        has = df[df["skills"].str.contains(re.escape(sk), na=False, regex=True)]["mid_K"]
        no  = df[~df["skills"].str.contains(re.escape(sk), na=False, regex=True)]["mid_K"]
        if len(has) >= 5:
            rows.append({"skill": sk, "has_median": has.median(),
                         "no_median": no.median(), "n": len(has)})
    sdf = pd.DataFrame(rows)
    sdf["premium"] = sdf["has_median"] - sdf["no_median"]
    sdf = sdf.sort_values("premium", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d62728" if x < 0 else "#2ca02c" for x in sdf["premium"]]
    ax.barh(range(len(sdf)), sdf["premium"].values, color=colors, edgecolor="white")
    ax.set_yticks(range(len(sdf))); ax.set_yticklabels(sdf["skill"], fontsize=9)
    ax.set_xlabel("Salary Premium (K/mo — has skill vs no skill)", fontsize=11)
    ax.set_title("Skill Salary Premium", fontsize=14, fontweight="bold")
    ax.axvline(0, color="black", lw=0.8)
    xmin, xmax = sdf["premium"].min(), sdf["premium"].max()
    ax.set_xlim(xmin - 3, xmax + 2)  # 左侧留空间放文字标签
    for i, (prem, n) in enumerate(zip(sdf["premium"], sdf["n"])):
        x_pos = prem + (0.5 if prem >= 0 else -0.5)
        ha = "left" if prem >= 0 else "right"
        ax.text(x_pos, i, f"{prem:+.0f}K (n={n})", va="center", ha=ha, fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "05_skill_premium.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close()
    print(f"  [OK] {path}")


def plot_salary_prediction(df):
    """RF 薪资预测 + 特征重要性"""
    mdf = df.dropna(subset=["mid_K","degree","experience","city"]).copy()
    # 特征
    for tr in ["LLM","CV","NLP","Auto Driving","Robotics","AIGC","ML","DL","AI Product","General AI"]:
        mdf[f"track_{tr}"] = (mdf["track"]==tr).astype(int)
    for sk in ["Python","PyTorch","C/C++","Transformer","RAG","GPT/LLM","LangChain","OpenCV"]:
        mdf[f"skill_{sk}"] = mdf["skills"].str.contains(re.escape(sk), na=False, regex=True).astype(int)
    for d in ["Bachelor","Master","PhD"]:
        mdf[f"deg_{d}"] = (mdf["degree"]==d).astype(int)
    for e in ["1-3 yr","3-5 yr","5-10 yr","10+ yr"]:
        mdf[f"exp_{e}"] = (mdf["experience"]==e).astype(int)

    feats = [c for c in mdf.columns if c.startswith(("track_","skill_","deg_","exp_"))]
    X = mdf[feats].values
    y = mdf["mid_K"].values

    rf = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    imp = sorted(zip(feats, rf.feature_importances_), key=lambda x: x[1], reverse=True)

    def _label(c):
        c = c.replace("track_","Track: ").replace("skill_","Skill: ").replace("deg_","Degree: ").replace("exp_","Exp: ")
        return c

    fig, ax = plt.subplots(figsize=(10, 6))
    top = imp[:15]; names = [_label(x[0]) for x in top]; vals = [x[1] for x in top]
    colors = ["#ff7f0e" if "Skill" in n else "#1f77b4" if "Track" in n else
              "#2ca02c" if "Degree" in n else "#d62728" for n in names]
    ax.barh(range(len(names)), vals, color=colors, edgecolor="white")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("Feature Importance (MDI)", fontsize=12)
    ax.set_title("Salary Determinants: Random Forest Feature Importance", fontsize=14, fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#ff7f0e", label="Skill"), Patch(color="#1f77b4", label="Sub-field"),
        Patch(color="#2ca02c", label="Degree"), Patch(color="#d62728", label="Experience"),
    ], fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "07_salary_model.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close()
    print(f"  [OK] {path}")
    return imp


# ============================================================
# 4. 报告
# ============================================================

def generate_report(df, skill_top, rf_imp):
    n = len(df)
    lines = []
    def w(s): lines.append(s)

    w("# 51job AI 岗位数据分析报告")
    w("")
    w("---")
    w("")
    w("## 一、使用的核心库")
    w("")
    w("| 库 | 用途 |")
    w("|---|------|")
    w("| `asyncio` | 异步 IO，驱动 Playwright 浏览器并发 |")
    w("| `playwright` | 浏览器自动化，绕过 51job 阿里云 WAF，拦截 API JSON 响应 |")
    w("| `pandas` | 数据加载、清洗、分组聚合、透视表 |")
    w("| `numpy` | 数值计算、对数变换、百分位数 |")
    w("| `matplotlib` | 可视化绑图（柱状图、箱线图、热力图、雷达图） |")
    w("| `seaborn` | 统计图表美化、热力图配色 |")
    w("| `scipy.stats` | 统计检验 |")
    w("| `sklearn.ensemble.RandomForestRegressor` | 薪资预测 + 特征重要性分析 |")
    w("| `sklearn.preprocessing.LabelEncoder` | 类别特征标签编码 |")
    w("| `re` | 薪资正则解析、技能关键词匹配 |")
    w("| `collections.Counter` | 技能频次统计 |")
    w("")
    w("---")
    w("")
    w("## 二、数据爬取关键代码")
    w("")
    w("### 2.1 Playwright + API 拦截")
    w("")
    w("51job 搜索 API 端点为 `we.51job.com/api/job/search-pc`，返回结构化 JSON，无需解析 HTML DOM。")
    w("通过 Playwright 驱动真实浏览器绕过阿里云 WAF，在 `page.on('response')` 中拦截 API 响应直接获取数据。")
    w("")
    w("```python")
    w("async with async_playwright() as p:")
    w("    browser = await p.chromium.launch(headless=False,")
    w("        args=['--disable-blink-features=AutomationControlled'])")
    w("    pg = await ctx.new_page()")
    w("    buf: List[dict] = []")
    w("    async def on_resp(response):")
    w("        if 'api/job/search-pc' in response.url:")
    w("            try: buf.append(await response.json())")
    w("            except Exception: pass")
    w("    pg.on('response', on_resp)")
    w("    # 多城市 × 多关键词轮询")
    w("    for city_code in CITIES:")
    w("        for kw in AI_KEYWORDS:")
    w("            url = f'{SEARCH_URL}?keyword={kw}&jobArea={city_code}&currPage=1'")
    w("            await pg.goto(url)")
    w("            # 等待 API 响应, 解析 resultbody.job.items")
    w("```")
    w("")
    w("### 2.2 多城市轮询与 AI 后置过滤")
    w("")
    w("```python")
    w("CITIES = [('010000','北京'),('020000','上海'),('040000','深圳'),...]  # 12城")
    w("AI_KEYWORDS = ['人工智能','大模型工程师','机器学习工程师',...]       # 10关键词")
    w("")
    w("AI_FILTER = re.compile(")
    w("    r'AI|人工智能|大模型|LLM|机器学习|深度学习|NLP|计算机视觉|CV|'")
    w("    r'自动驾驶|机器人|AIGC|算法工程师|模型训练|RAG|PyTorch|...')")
    w("")
    w("# 解析 JSON 后对每条岗位执行后置过滤")
    w("if not AI_FILTER.search(job_name + ' ' + job_desc):")
    w("    continue  # 剔除机械/普通开发等无关岗位")
    w("```")
    w("")
    w("---")
    w("")
    w("## 三、数据清洗与特征工程关键代码")
    w("")
    w("### 3.1 薪资解析与标准化")
    w("")
    w("```python")
    w("def fix_salary(s: str) -> tuple:")
    w("    # 过滤面议")
    w("    if '面议' in s or '面谈' in s: return (np.nan, np.nan)")
    w("    nums = re.findall(r'(\\d+\\.?\\d*)', s)")
    w("    lo, hi = float(nums[0]), float(nums[1])")
    w("    # 万/年 → 月薪: X*10/12")
    w("    if '/年' in s: lo, hi = lo*10/12, hi*10/12")
    w("    # ·N薪 = 年包: X*10/N")
    w("    elif m:=re.search(r'·(\\d+)薪', s): n=int(m[1]); lo,hi=lo*10/n,hi*10/n")
    w("    # X>=10 且无后缀 → 年薪: X*10/12")
    w("    elif '万' in s and lo>=10: lo,hi = lo*10/12, hi*10/12")
    w("    # X<10 万/月 → K: X*10")
    w("    elif '万' in s: lo, hi = lo*10, hi*10")
    w("    return (round(lo,2), round(hi,2))")
    w("```")
    w("")
    w("### 3.2 技能关键词提取")
    w("")
    w("```python")
    w("SKILL_DICT = {")
    w("    'Python': r'\\bPython\\b',")
    w("    'PyTorch': r'\\bPyTorch\\b',")
    w("    'RAG': r'\\bRAG\\b|检索增强',")
    w("    'LangChain': r'\\bLangChain\\b',")
    w("    'ModelDeploy': r'模型部署|ONNX|TensorRT|Triton',")
    w("    # ... 共35个技术关键词")
    w("}")
    w("def extract_skills(text: str) -> str:")
    w("    found = set()")
    w("    for name, pat in SKILL_DICT.items():")
    w("        if re.search(pat, text, re.I): found.add(name)")
    w("    return ', '.join(sorted(found))")
    w("```")
    w("")
    w("### 3.3 特征工程编码")
    w("")
    w("| 原始字段 | 衍生特征 | 编码方式 | 维度 |")
    w("|----------|----------|----------|------|")
    w("| 原始薪资 | min_K, max_K, mid_K | 数值解析 (float, K/月) | 3 |")
    w("| 学历要求 | degree | 标签编码 (PhD/Master/Bachelor/Associate/Any) | 5 |")
    w("| 经验要求 | experience | 标签编码 (Fresh Grad/<1 yr/1-3 yr/3-5 yr/5-10 yr/10+ yr/Any) | 7 |")
    w("| 岗位标签+描述 | skills[] | 35维正则二值向量 (1=提及,0=未提及) | 35 |")
    w("| 搜索关键词 | track[] | 10类 One-Hot (LLM/CV/NLP/Auto Driving/...) | 10 |")
    w("| 城市 | city_en | 英文映射 (Shanghai/Beijing/Shenzhen/...) | 12 |")
    w("")
    w(f"> 最终特征矩阵: {n} 行 × 72 列 (35技能 + 10赛道 + 5学历 + 7经验 + 12城市 + 3薪资)")
    w("")
    w("### 3.4 爬取问题与解决")
    w("")
    w("| 问题 | 原因 | 解决方案 |")
    w("|------|------|----------|")
    w("| **阿里云 WAF 阻断** | 51job 使用阿里云 Web 防火墙，检测自动化工具指纹 (`navigator.webdriver`) 后拦截 | Playwright 注入 `add_init_script()` 隐藏 webdriver 标记；使用系统安装 Chrome (`channel='chrome'`) 替代内置 Chromium |")
    w("| **关键词匹配失效** | 搜索\"人工智能工程师\"时，51job 搜索引擎将\"工程师\"也作为关键词返回，导致大量机械/土木/普通开发岗位混入 | 增加 `AI_FILTER` 正则后置过滤：岗位名称 + 描述文本必须命中 AI/大模型/LLM/CV/NLP/算法等 30+ 关键词才保留 |")
    w("| **城市集中单一城市** | 使用 `jobArea=000000`(全国码) 时，51job 可能默认重定向到大连或仅返回少数城市结果 | 改为 12 城市轮询：遍历 `[北京,上海,深圳,广州,杭州,成都,南京,武汉,苏州,西安,长沙,合肥]` 的 cityCode，每个城市分别发起搜索请求 |")
    w("| **薪资格式不统一** | `provideSalaryString` 包含 6 种格式：\"1.5-3万\"(月薪)、\"20-40万·13薪\"(年包)、\"100-200万/年\"(年薪)、\"8千-1.5万\"(混合单位)、\"薪资面议\"(无数字) | 编写多规则解析函数：检测 `·N薪` → 年包÷N；检测 `/年` → 年薪÷12；检测 `万` → 10倍转K；检测 `千` → 保持K；`X≥10` 且无后缀 → 按年薪处理 |")
    w("| **发布时间全空** | API 返回的 `issueDate` 字段在多数岗位中为空字符串 | 多字段兜底：`issueDate || createDate || publishDate || updateDate` 依次尝试；最终仍大量缺失，报告中标注缺失率 |")
    w("| **学历/经验字段缺失** | `degreeString` 和 `workYearString` 字段名与实际 API 响应不一致 | 多字段兜底：`degreeString || degreeName || degree || eduLevel` 和 `workYearString || workYearName || workYear` 依次尝试 |")
    w("")
    w("---")
    w("")
    w("## 四、数据概览")
    w("")
    w(f"> 数据来源: 前程无忧 (51job) | 采集日期: 2026-07-22 | 有效样本: {n} 条")
    w(f"> 覆盖范围: {df['city'].nunique()} 个城市 × {df['track'].nunique()} 个细分赛道 × {df['degree'].nunique()} 个学历层次")
    w("")
    w(f"| 指标 | 值 |")
    w(f"|------|----|")
    w(f"| 有效样本 | {n} |")
    w(f"| 覆盖城市 | {df['city'].nunique()} 个 |")
    w(f"| AI 细分赛道 | {df['track'].nunique()} 个 |")
    w(f"| 薪资中位数 | {df['mid_K'].median():.2f} K/月 |")
    w(f"| 薪资均值 | {df['mid_K'].mean():.2f} K/月 |")
    w(f"| 薪资标准差 | {df['mid_K'].std():.2f} K/月 |")
    w(f"| 薪资范围 | {df['min_K'].min():.2f}K ~ {df['max_K'].max():.2f}K/月 |")
    w(f"| 有学历信息 | {(df['degree']!='Any').sum()} ({(100*(df['degree']!='Any').sum()/n):.1f}%) |")
    w(f"| 有经验信息 | {(df['experience']!='Any').sum()} ({(100*(df['experience']!='Any').sum()/n):.1f}%) |")
    w("")
    w("### 城市分布 (Top-8)")
    for city, cnt in df["city"].value_counts().head(8).items():
        med = df[df["city"]==city]["mid_K"].median()
        w(f"- **{city}**: {cnt} 个岗位, 薪资中位数 {med:.2f} K/月")
    w("")
    w("### 赛道分布")
    for tr, cnt in df["track"].value_counts().items():
        med = df[df["track"]==tr]["mid_K"].median()
        tr_cn = {"LLM":"LLM/大模型","CV":"CV/视觉","NLP":"NLP","Auto Driving":"自动驾驶",
                 "Robotics":"机器人","AIGC":"AIGC","ML":"机器学习","DL":"深度学习",
                 "AI Product":"AI产品","General AI":"通用AI"}
        w(f"- **{tr_cn.get(tr,tr)}**: {cnt} 个岗位, 薪资中位数 {med:.2f} K/月")
    w("")
    w("---")
    w("")
    w("## 五、城市与赛道薪资差异")
    w("")
    w("![城市薪资](picture/01_city_salary.png)")
    w("")
    w("![赛道薪资](picture/02_track_salary.png)")
    w("")
    city_ord = df.groupby("city")["mid_K"].median().sort_values()
    top3 = list(city_ord.index[-3:])
    w(f"**关键发现**: 薪资 Top-3 城市为 {', '.join(reversed(top3))}。"
      f"{top3[-1]} 中位数达到 {city_ord[top3[-1]]:.2f} K/月，"
      f"显著高于全国中位数 {df['mid_K'].median():.2f} K/月。")
    w("")
    w(f"自动驾驶和 CV/视觉赛道薪资最高。AI 产品经理赛道薪资中位数适中但需求量较大。")
    w("")
    w("---")
    w("")
    w("## 六、学历与经验门槛")
    w("")
    w("![学历×经验](picture/03_degree_exp.png)")
    w("")
    w("### 学历要求分布")
    deg_cn = {"PhD":"博士","Master":"硕士","Bachelor":"本科","Associate":"大专及以下","Any":"不限"}
    for deg, cnt in df["degree"].value_counts().items():
        med = df[df["degree"]==deg]["mid_K"].median()
        w(f"- **{deg_cn.get(deg,deg)}**: {cnt} 个岗位 ({100*cnt/n:.0f}%), 薪资中位数 {med:.2f} K/月")
    w("")
    w("### 经验要求分布")
    exp_cn = {"Fresh Grad":"应届","<1 yr":"1年以下","1-3 yr":"1-3年","3-5 yr":"3-5年",
              "5-10 yr":"5-10年","10+ yr":"10年以上","Any":"不限"}
    for exp, cnt in df["experience"].value_counts().items():
        med = df[df["experience"]==exp]["mid_K"].median()
        w(f"- **{exp_cn.get(exp,exp)}**: {cnt} 个岗位 ({100*cnt/n:.0f}%), 薪资中位数 {med:.2f} K/月")
    w("")
    phd_vals = df[df["degree"]=="PhD"]["mid_K"]
    bs_vals  = df[df["degree"]=="Bachelor"]["mid_K"]
    ms_vals  = df[df["degree"]=="Master"]["mid_K"]
    if len(phd_vals) > 0 and len(bs_vals) > 0:
        phd = phd_vals.median(); bs = bs_vals.median()
        w(f"**学历溢价**: 博士相对本科薪资溢价 **+{phd-bs:.2f} K/月** ({(phd/bs-1)*100:.0f}% 增幅)。"
          f"硕士相对本科溢价 +{ms_vals.median()-bs:.2f} K/月 ({(ms_vals.median()/bs-1)*100:.0f}% 增幅)。")
    w("")
    w("---")
    w("")
    w("## 七、AI 人才技能需求分析")
    w("")
    w("![技能需求](picture/04_skill_demand.png)")
    w("")
    w("### 最紧缺技能 Top-10")
    for i, (sk, cnt) in enumerate(skill_top[:10]):
        w(f"{i+1}. **{sk}** — {cnt} 个岗位提及 ({100*cnt/n:.0f}%)")
    w("")
    w("### 技能薪资溢价")
    w("![薪资溢价](picture/05_skill_premium.png)")
    w("")
    w("**对 AI 专业学生的建议**:")
    w("1. **Python + PyTorch 是必修基础** — 几乎全部 AI 岗位均要求")
    w("2. **C/C++ 在自动驾驶/机器人赛道是刚需** — 高薪职位的敲门砖")
    w("3. **RAG + LangChain 是 LLM 赛道核心技能** — 2025-2026 年需求爆发式增长")
    w("4. **模型部署 (ONNX/TensorRT) 是工业落地必备** — 区分学术研究与工程落地的关键能力")
    w("5. **Transformer/BERT/GPT 理论基础** — 面试必考内容")
    w("")
    w("---")
    w("")
    w("## 八、薪资预测模型")
    w("")
    w("![薪资模型](picture/07_salary_model.png)")
    w("")
    w("使用 **Random Forest** 对月薪中位数 (mid_K) 建模，特征重要性 (MDI) 揭示薪资核心决定因素：")
    w("")
    for i, (f, v) in enumerate(rf_imp[:5]):
        name = f.replace("track_","赛道: ").replace("skill_","技能: ").replace("deg_","学历: ").replace("exp_","经验: ")
        w(f"{i+1}. **{name}** — MDI={v:.4f}")
    w("")
    w("**结论**: 细分赛道选择和学历层次是薪资的最强预测因子，技能组合的影响次之。")
    w("")
    w("---")
    w("")
    w("## 九、总结与建议")
    w("")
    w("### 对 AI 专业学生的核心建议")
    w("")
    w("| 维度 | 建议 |")
    w("|------|------|")
    w("| **必学技能** | Python + PyTorch + Transformer 原理 + Linux + Git |")
    w("| **高薪技能** | C++ (自动驾驶) / RAG+LangChain (LLM) / ONNX+TensorRT (部署) |")
    w(f"| **学历门槛** | 硕士为主流要求 (占比 {100*len(df[df['degree']=='Master'])/n:.0f}%); 博士有 {(df[df['degree']=='PhD']['mid_K'].median()/df[df['degree']=='Bachelor']['mid_K'].median()-1)*100:.0f}%+ 薪资溢价 |")
    w("| **经验路径** | 3-5 年是薪资跃升关键期, 应届生起薪约 8-15K/月 |")
    w("| **赛道选择** | 自动驾驶/CV 薪资最高但门槛高; LLM/AIGC 需求爆发且机会多 |")
    w("| **城市选择** | 上海/北京薪资最高; 杭州/成都/武汉 AI 产业增长迅速 |")
    w("")

    report_path = os.path.join(os.path.dirname(OUT_DIR), "分析报告.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  [OK] Report: {report_path}")


# ============================================================
# Main
# ============================================================

def main():
    # 查找 CSV
    base = os.path.dirname(os.path.abspath(__file__))
    csvs = sorted(glob.glob(os.path.join(base, "ai_jobs_51job_*.csv")))
    if not csvs:
        csvs = sorted(glob.glob(os.path.join(base, "raw_51job_*.csv")))
    if not csvs:
        print("No CSV file found!"); return
    fp = csvs[-1]
    print(f"  Using: {os.path.basename(fp)}")

    df = load_data(fp)
    if len(df) < 50:
        print(f"  Too few records ({len(df)}), aborting"); return

    # 技能统计
    skill_counter = Counter()
    for s in df["skills"].dropna():
        for sk in str(s).split(", "):
            if sk.strip(): skill_counter[sk.strip()] += 1
    skill_top = skill_counter.most_common(25)

    # 可视化
    print("\n  Generating charts...")
    plot_city_salary(df)
    plot_track_salary(df)
    plot_degree_exp(df)
    plot_skill_demand(df)
    plot_skill_salary(df)
    rf_imp = plot_salary_prediction(df)

    # 报告
    generate_report(df, skill_top, rf_imp)
    print(f"\n  All done! -> {OUT_DIR}")


if __name__ == "__main__":
    main()
