# -*- coding: utf-8 -*-
"""
作业一 - Step 3: 人口增长率影响因素建模
========================================
使用多种方法分析各因素对人口自然增长率的影响：

方法体系：
1. Pearson/Spearman 相关系数 → 基础关系强度
2. 多元线性回归 + VIF共线性诊断 → 线性关系量化 + p值显著性
3. 随机森林回归 → 非线性特征重要性
4. XGBoost回归 → 梯度提升特征重要性
5. SHAP值分析 → 模型无关的特征影响方向和大小

目标变量：自然增长率_千分比
"""

import matplotlib
matplotlib.use('Agg')  # 必须在 import pyplot 之前，避免 tkinter 线程错误
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# 机器学习库
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import partial_dependence, PartialDependenceDisplay
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
import xgboost as xgb
import shap

# ============================================================
# 全局设置
# ============================================================
import matplotlib.font_manager as fm
_font_path = 'C:/Windows/Fonts/simhei.ttf'
fm.fontManager.addfont(_font_path)
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'SimHei'                # seaborn后二次确认

FIG_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

RESULT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(RESULT_DIR, exist_ok=True)

def save_fig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"  图表已保存: {path}")
    plt.close()


# ============================================================
# 第1部分：数据准备
# ============================================================
def prepare_modeling_data():
    """加载数据并准备建模特征矩阵"""
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'population_data.csv')
    df = pd.read_csv(data_path, encoding='utf-8-sig')

    # ---- 特征工程 ----
    # 添加交互特征和衍生特征
    df['log_人均GDP'] = np.log(df['人均GDP_元'])
    df['log_可支配收入'] = np.log(df['居民人均可支配收入_元'])

    # 经济-老龄化交互项
    df['GDP×老龄化'] = df['人均GDP_元'] * df['老龄化率_百分比'] / 10000

    # 定义特征集
    feature_cols = [
        '人均GDP_元', 'log_人均GDP',
        '城镇化率_百分比', '老龄化率_百分比',
        '居民人均可支配收入_元', 'log_可支配收入',
        '万人医院床位数_张', '死亡率_千分比',
        'GDP×老龄化'
    ]

    feature_labels = [
        '人均GDP', 'log人均GDP',
        '城镇化率', '老龄化率',
        '可支配收入', 'log可支配收入',
        '医疗资源', '死亡率',
        'GDP×老龄化'
    ]

    target_col = '自然增长率_千分比'

    # 去除包含NaN的行
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    valid_mask = ~(X.isna().any(axis=1) | y.isna())
    X = X[valid_mask]
    y = y[valid_mask]

    print(f"特征矩阵维度: {X.shape}")
    print(f"目标变量: {target_col}")
    print(f"特征变量: {feature_cols}")

    return X, y, feature_labels, df


# ============================================================
# 第2部分：相关性分析
# ============================================================
def correlation_analysis(X, y, feature_labels):
    """
    计算每个特征与目标变量的 Pearson 和 Spearman 相关系数
    """
    print("\n" + "=" * 60)
    print("  2.1 相关性分析（Pearson & Spearman）")
    print("=" * 60)

    results = []
    for i, col in enumerate(X.columns):
        mask = ~(X[col].isna() | y.isna())
        r_pearson, p_pearson = pearsonr(X[col][mask], y[mask])
        r_spearman, p_spearman = spearmanr(X[col][mask], y[mask])
        results.append({
            '特征': feature_labels[i],
            'Pearson_r': round(r_pearson, 4),
            'Pearson_p': round(p_pearson, 4),
            'Spearman_r': round(r_spearman, 4),
            'Spearman_p': round(p_spearman, 4),
        })

    corr_df = pd.DataFrame(results).sort_values('Pearson_r', key=abs, ascending=False)
    print(corr_df.to_string(index=False))

    # 可视化
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#e74c3c' if v < 0 else '#2ecc71' for v in corr_df['Pearson_r']]
    ax.barh(corr_df['特征'][::-1], corr_df['Pearson_r'][::-1], color=colors[::-1],
            edgecolor='white', height=0.6)
    ax.set_xlabel('Pearson 相关系数', fontsize=12)
    ax.set_title('特征与自然增长率的 Pearson 相关系数', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='gray', linestyle='--')
    for i, (v, p) in enumerate(zip(corr_df['Pearson_r'][::-1], corr_df['Pearson_p'][::-1])):
        sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
        ax.text(v + (0.02 if v >= 0 else -0.08), i, f'{v:.3f}{sig}', va='center', fontsize=10)
    plt.tight_layout()
    save_fig('fig_m1_correlation.png')

    return corr_df


# ============================================================
# 第3部分：多元线性回归 + VIF
# ============================================================
def linear_regression_analysis(X, y, feature_labels):
    """
    多元线性回归分析：
    - 标准化系数（效应大小）
    - p值（显著性）
    - VIF（多重共线性诊断）
    """
    print("\n" + "=" * 60)
    print("  2.2 多元线性回归 + VIF 共线性诊断")
    print("=" * 60)

    # 标准化
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # 添加截距项
    X_sm = sm.add_constant(X_scaled)

    # OLS
    model = sm.OLS(y.values, X_sm).fit()

    # 提取关键信息
    coef_df = pd.DataFrame({
        '特征': ['截距'] + feature_labels,
        '标准化系数': model.params.round(4),
        '标准误': model.bse.round(4),
        't值': model.tvalues.round(3),
        'p值': model.pvalues.round(4),
        '显著性': ['***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else '不显著'))
                   for p in model.pvalues]
    })
    print("\n--- OLS回归结果 ---")
    print(coef_df.to_string(index=False))

    # VIF 诊断（排除截距项）
    print("\n--- VIF 多重共线性诊断 ---")
    print("（VIF > 10 表示严重共线性，VIF > 5 需要关注）")
    vif_data = pd.DataFrame({
        '特征': feature_labels,
        'VIF': [round(variance_inflation_factor(X_scaled.values, i), 2) for i in range(len(feature_labels))]
    })
    print(vif_data.to_string(index=False))

    # 详细统计
    print(f"\nR^2 = {model.rsquared:.4f}")
    print(f"调整 R^2 = {model.rsquared_adj:.4f}")
    print(f"F统计量 = {model.fvalue:.2f}, p值 = {model.f_pvalue:.4e}")
    print(f"AIC = {model.aic:.2f}")

    # 可视化：系数森林图
    sig_data = coef_df[coef_df['特征'] != '截距'].copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#e74c3c' if v < 0 else '#3498db' for v in sig_data['标准化系数']]
    ax.barh(sig_data['特征'][::-1], sig_data['标准化系数'][::-1],
            color=colors[::-1], edgecolor='white', height=0.6)
    ax.set_xlabel('标准化回归系数', fontsize=12)
    ax.set_title('多元线性回归：标准化系数（效应大小与方向）', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='gray', linestyle='--')
    for i, (coef, p) in enumerate(zip(sig_data['标准化系数'][::-1], sig_data['显著性'][::-1])):
        ax.text(coef + (0.05 if coef >= 0 else -0.15), i,
                f'{coef:.3f} ({p})', va='center', fontsize=9)
    plt.tight_layout()
    save_fig('fig_m2_linear_coefficients.png')

    return model, coef_df, vif_data


# ============================================================
# 第4部分：随机森林回归
# ============================================================
def random_forest_analysis(X, y, feature_labels):
    """
    随机森林回归：
    - 特征重要性（基于 impurity decrease）
    - 交叉验证评估
    """
    print("\n" + "=" * 60)
    print("  2.3 随机森林回归")
    print("=" * 60)

    # 划分数据集（按城市分层不现实，用随机划分）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 训练模型
    rf = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=3,
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # 评估
    y_pred_train = rf.predict(X_train)
    y_pred_test = rf.predict(X_test)

    print(f"训练集 R^2: {r2_score(y_train, y_pred_train):.4f}")
    print(f"测试集 R^2: {r2_score(y_test, y_pred_test):.4f}")
    print(f"测试集 MAE: {mean_absolute_error(y_test, y_pred_test):.4f}")
    print(f"测试集 RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")

    # 5折交叉验证
    cv_scores = cross_val_score(rf, X, y, cv=5, scoring='r2')
    print(f"5折CV R^2: {cv_scores.mean():.4f} (+/-{cv_scores.std():.4f})")

    # 特征重要性
    importance_df = pd.DataFrame({
        '特征': feature_labels,
        '重要性': rf.feature_importances_.round(4)
    }).sort_values('重要性', ascending=True)

    print("\n--- 随机森林特征重要性 ---")
    for _, row in importance_df.iterrows():
        bar = '█' * int(row['重要性'] * 100)
        print(f"  {row['特征']:15s}: {row['重要性']:.4f} {bar}")

    # 可视化
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(importance_df['特征'], importance_df['重要性'],
            color='#3498db', edgecolor='white', height=0.6)
    ax.set_xlabel('特征重要性（MDI）', fontsize=12)
    ax.set_title('随机森林：特征重要性排序', fontsize=14, fontweight='bold')
    for i, v in enumerate(importance_df['重要性']):
        ax.text(v + 0.002, i, f'{v:.4f}', va='center', fontsize=10)
    plt.tight_layout()
    save_fig('fig_m3_rf_importance.png')

    return rf, importance_df


# ============================================================
# 第5部分：XGBoost 回归
# ============================================================
def xgboost_analysis(X, y, feature_labels):
    """
    XGBoost 梯度提升回归：
    - 更强的非线性拟合
    - 特征重要性（基于 gain）
    """
    print("\n" + "=" * 60)
    print("  2.4 XGBoost 梯度提升回归")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 训练
    xgb_model = xgb.XGBRegressor(
        n_estimators=150, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
        random_state=42
    )
    xgb_model.fit(X_train, y_train)

    # 评估
    y_pred_test = xgb_model.predict(X_test)
    print(f"测试集 R^2: {r2_score(y_test, y_pred_test):.4f}")
    print(f"测试集 MAE: {mean_absolute_error(y_test, y_pred_test):.4f}")
    print(f"测试集 RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")

    cv_scores = cross_val_score(xgb_model, X, y, cv=5, scoring='r2')
    print(f"5折CV R^2: {cv_scores.mean():.4f} (+/-{cv_scores.std():.4f})")

    # 特征重要性（多种方式）
    # 方式1: feature_importances_ 属性
    xgb_imp = pd.DataFrame({
        '特征': feature_labels,
        'Gain重要性': xgb_model.feature_importances_.round(4)
    }).sort_values('Gain重要性', ascending=True)

    # 方式2: 尝试 get_score (可能因特征名不匹配返回空)
    booster_scores = xgb_model.get_booster().get_score(importance_type='gain')
    if booster_scores:
        print(f"  [调试] booster特征名示例: {list(booster_scores.keys())[:3]}")
    else:
        print("  [提示] booster.get_score返回空，使用feature_importances_代替")

    print("\n--- XGBoost 特征重要性（Gain） ---")
    for _, row in xgb_imp.iterrows():
        print(f"  {row['特征']:15s}: {row['Gain重要性']:.4f}")

    # 可视化
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(xgb_imp['特征'], xgb_imp['Gain重要性'],
            color='#2ecc71', edgecolor='white', height=0.6)
    ax.set_xlabel('特征重要性（Gain）', fontsize=12)
    ax.set_title('XGBoost：特征重要性排序（基于 gain）', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_fig('fig_m4_xgb_importance.png')

    return xgb_model, xgb_imp


# ============================================================
# 第6部分：Lasso 回归（特征选择）
# ============================================================
def lasso_analysis(X, y, feature_labels):
    """
    使用 Lasso (L1正则化) 进行特征选择
    系数被压缩至0的特征对目标变量的影响可以忽略
    """
    print("\n" + "=" * 60)
    print("  2.5 Lasso 回归（L1 正则化特征选择）")
    print("=" * 60)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 尝试不同的 alpha
    alphas = np.logspace(-3, 1, 50)
    coef_path = []

    for alpha in alphas:
        lasso = Lasso(alpha=alpha, max_iter=10000, random_state=42)
        lasso.fit(X_scaled, y)
        coef_path.append(lasso.coef_)

    coef_path = np.array(coef_path)

    # 找最佳 alpha（通过交叉验证的简单近似）
    from sklearn.linear_model import LassoCV
    lasso_cv = LassoCV(alphas=alphas, cv=5, max_iter=10000, random_state=42)
    lasso_cv.fit(X_scaled, y)

    print(f"最佳 alpha: {lasso_cv.alpha_:.4f}")
    print(f"训练集 R^2: {lasso_cv.score(X_scaled, y):.4f}")

    # 最终模型系数
    lasso_final = Lasso(alpha=lasso_cv.alpha_, max_iter=10000, random_state=42)
    lasso_final.fit(X_scaled, y)

    lasso_coef = pd.DataFrame({
        '特征': feature_labels,
        'Lasso系数': lasso_final.coef_.round(4)
    }).sort_values('Lasso系数', key=abs, ascending=True)

    print("\n--- Lasso 系数 ---")
    for _, row in lasso_coef.iterrows():
        status = '[保留]' if abs(row['Lasso系数']) > 0.001 else '[剔除]'
        print(f"  {row['特征']:15s}: {row['Lasso系数']:.4f}  {status}")

    # 系数路径图
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, label in enumerate(feature_labels):
        ax.plot(alphas, coef_path[:, i], label=label, linewidth=2)
    ax.axvline(x=lasso_cv.alpha_, color='red', linestyle='--',
               label=f'最佳alpha={lasso_cv.alpha_:.3f}')
    ax.set_xscale('log')
    ax.set_xlabel('Alpha（正则化强度）', fontsize=12)
    ax.set_ylabel('系数值', fontsize=12)
    ax.set_title('Lasso 系数路径图', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig('fig_m5_lasso_path.png')

    return lasso_final, lasso_coef


# ============================================================
# 第7部分：SHAP 值分析
# ============================================================
def shap_analysis(rf_model, X, feature_labels):
    """
    使用 SHAP 值解释随机森林模型：
    - 各特征对预测的贡献方向和大小
    - 超越简单的特征重要性，展示非线性影响模式
    """
    print("\n" + "=" * 60)
    print("  2.6 SHAP 值分析（模型可解释性）")
    print("=" * 60)

    # 使用 TreeExplainer
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X)

    # 汇总各特征SHAP值的绝对均值
    shap_importance = pd.DataFrame({
        '特征': feature_labels,
        'SHAP重要性': np.abs(shap_values).mean(axis=0).round(4)
    }).sort_values('SHAP重要性', ascending=True)

    print("\n--- SHAP 特征重要性 ---")
    for _, row in shap_importance.iterrows():
        print(f"  {row['特征']:15s}: {row['SHAP重要性']:.4f}")

    # 图1：SHAP Summary（蜜蜂图）
    fig, ax = plt.subplots(figsize=(11, 7))
    shap.summary_plot(shap_values, X, feature_names=feature_labels,
                      show=False, max_display=len(feature_labels))
    plt.title('SHAP 值概要图：各特征对自然增长率预测的贡献', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_fig('fig_m6_shap_summary.png')

    # 图2：SHAP 条形图
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X, feature_names=feature_labels,
                      plot_type='bar', show=False, max_display=len(feature_labels))
    plt.title('SHAP 特征重要性条形图', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_fig('fig_m7_shap_bar.png')

    # 图3：Top 3 特征的 SHAP Dependence Plot
    top3 = shap_importance.sort_values('SHAP重要性', ascending=False).head(3)['特征'].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, feat_name in enumerate(top3):
        feat_idx = feature_labels.index(feat_name)
        plt.sca(axes[i])
        shap.dependence_plot(feat_idx, shap_values, X, feature_names=feature_labels,
                             show=False, ax=axes[i])
        axes[i].set_title(f'{feat_name}的SHAP依赖图', fontsize=12, fontweight='bold')
    plt.tight_layout()
    save_fig('fig_m8_shap_dependence.png')

    return shap_values, shap_importance


# ============================================================
# 第8部分：综合对比与结论
# ============================================================
def comprehensive_comparison(corr_df, coef_df, rf_imp, xgb_imp, lasso_coef, shap_imp, feature_labels):
    """
    将所有方法的特征重要性/相关性进行横向对比，得出综合排序
    """
    print("\n" + "=" * 60)
    print("  2.7 综合对比：各方法特征重要性排名汇总")
    print("=" * 60)

    # Pearson |r| 排名
    corr_abs = corr_df.set_index('特征')['Pearson_r'].abs().to_dict()

    # 标准化系数 |beta|
    coef_abs = {}
    for _, row in coef_df.iterrows():
        if row['特征'] != '截距':
            coef_abs[row['特征']] = abs(row['标准化系数'])

    # RF 重要性
    rf_dict = dict(zip(rf_imp['特征'], rf_imp['重要性']))

    # XGBoost Gain
    xgb_dict = dict(zip(xgb_imp['特征'], xgb_imp['Gain重要性']))

    # Lasso |系数|
    lasso_dict = {}
    for _, row in lasso_coef.iterrows():
        lasso_dict[row['特征']] = abs(row['Lasso系数'])

    # SHAP
    shap_dict = dict(zip(shap_imp['特征'], shap_imp['SHAP重要性']))

    # 汇总
    summary = pd.DataFrame({'特征': feature_labels})
    summary['Pearson|r|'] = summary['特征'].map(corr_abs)
    summary['OLS|beta|'] = summary['特征'].map(coef_abs)
    summary['RF重要性'] = summary['特征'].map(rf_dict)
    summary['XGBoost_Gain'] = summary['特征'].map(xgb_dict)
    summary['LASSO|beta|'] = summary['特征'].map(lasso_dict)
    summary['SHAP重要性'] = summary['特征'].map(shap_dict)

    # 每列排名（值越大排名越高）
    rank_cols = ['Pearson|r|', 'OLS|beta|', 'RF重要性', 'XGBoost_Gain', 'SHAP重要性']
    for col in rank_cols:
        summary[f'{col}_排名'] = summary[col].rank(ascending=False).astype(int)

    # 平均排名
    rank_columns = [f'{col}_排名' for col in rank_cols]
    summary['平均排名'] = summary[rank_columns].mean(axis=1).round(1)
    summary = summary.sort_values('平均排名')

    print("\n--- 多方法特征重要性综合排名 ---")
    print(summary[['特征', '平均排名'] + rank_columns].to_string(index=False))

    # 可视化：综合排名
    fig, ax = plt.subplots(figsize=(12, 7))
    summary_sorted = summary.sort_values('平均排名', ascending=True)

    methods = ['Pearson', 'OLS', '随机森林', 'XGBoost', 'SHAP']
    rank_data = summary_sorted[rank_columns].values
    rank_data = rank_data[:, ::-1]  # 翻转以匹配水平条形图

    x = np.arange(len(summary_sorted))
    width = 0.15
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    for i, (method, color) in enumerate(zip(methods, colors)):
        bars = ax.barh(x - (2 - i) * width, rank_data[:, i], width,
                       label=method, color=color, alpha=0.85, edgecolor='white')
        for bar, rank_val in zip(bars, rank_data[:, i]):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                    str(int(rank_val)), va='center', fontsize=7)

    ax.set_yticks(x)
    ax.set_yticklabels(summary_sorted['特征'])
    ax.set_xlabel('排名（1=最重要）', fontsize=12)
    ax.set_title('图13：各方法特征重要性排名对比', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.invert_xaxis()  # 1在左边（更重要）
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    save_fig('fig_m9_comprehensive_rank.png')

    # 保存综合排名表
    rank_path = os.path.join(RESULT_DIR, 'feature_importance_ranking.csv')
    summary.to_csv(rank_path, index=False, encoding='utf-8-sig')
    print(f"\n综合排名表已保存: {rank_path}")

    return summary


# ============================================================
# 主程序
# ============================================================
def main():
    print("=" * 60)
    print("  作业一 · Step 3: 人口增长率影响因素建模")
    print("=" * 60)

    # 1. 数据准备
    X, y, feature_labels, df = prepare_modeling_data()

    # 2. 相关性分析
    corr_df = correlation_analysis(X, y, feature_labels)

    # 3. 多元线性回归
    ols_model, coef_df, vif_data = linear_regression_analysis(X, y, feature_labels)

    # 4. 随机森林
    rf_model, rf_imp = random_forest_analysis(X, y, feature_labels)

    # 5. XGBoost
    xgb_model, xgb_imp = xgboost_analysis(X, y, feature_labels)

    # 6. Lasso
    lasso_model, lasso_coef = lasso_analysis(X, y, feature_labels)

    # 7. SHAP
    shap_values, shap_imp = shap_analysis(rf_model, X, feature_labels)

    # 8. 综合对比
    summary = comprehensive_comparison(corr_df, coef_df, rf_imp, xgb_imp, lasso_coef, shap_imp, feature_labels)

    print("\n" + "=" * 60)
    print("  建模完成！所有图表和结果已保存到 outputs/ 目录")
    print("=" * 60)


if __name__ == '__main__':
    main()
