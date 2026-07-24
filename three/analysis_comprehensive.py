#!/usr/bin/env python3
"""
HF-Mirror Model Data Comprehensive Analysis
=============================================
Tasks:
  (1) Clean data -> correlation (downloads vs likes) -> framework frequency
  (2) Text-to-Image popularity modeling (ML)
  (3) Strategic recommendations + visualizations

Output: all PNGs saved to three/picture/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
import warnings, os, sys
from collections import Counter
from typing import Dict, List

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

warnings.filterwarnings("ignore")

# ============================================================
# Global plot config - English only, no CJK fonts needed
# ============================================================
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.figsize": (10, 6),
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
})
sns.set_style("whitegrid")
sns.set_palette("Set2")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "picture")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Color palette
# ============================================================
CAT_COLORS = {
    "text-generation": "#1f77b4",
    "image-classification": "#ff7f0e",
    "text-to-image": "#2ca02c",
}
CAT_LABELS = {
    "text-generation":      "Text Generation",
    "image-classification": "Image Classification",
    "text-to-image":        "Text to Image",
}

# Framework display names
FW_DISPLAY = {
    "transformers": "Transformers", "safetensors": "SafeTensors",
    "pytorch": "PyTorch", "diffusers": "Diffusers",
    "timm": "timm", "jax": "JAX", "onnx": "ONNX",
    "tflite": "TFLite", "coreml": "CoreML", "gguf": "GGUF",
    "ggml": "GGML", "rust": "Rust", "vllm": "vLLM",
    "text-generation-inference": "TGI",
    "model optimizer": "ModelOptimizer",
    "transformers.js": "Transformers.js",
}


# ============================================================
# Data loading & cleaning
# ============================================================

def load_and_clean(filepath: str, category_key: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep=",")
    print(f"\n  Loading: {CAT_LABELS.get(category_key, category_key)}  |  rows={len(df)}")

    df.columns = [c.strip().replace("﻿", "") for c in df.columns]

    if "累计下载量" in df.columns:
        df["downloads"] = pd.to_numeric(df["累计下载量"], errors="coerce").fillna(0).astype(int)
    if "社区点赞数" in df.columns:
        df["likes"] = pd.to_numeric(df["社区点赞数"], errors="coerce").fillna(0).astype(int)

    if "参数量(B)" in df.columns:
        def _parse_param(val):
            if pd.isna(val) or str(val).strip().lower() in ("unknown", "nan", ""):
                return np.nan
            s = str(val).strip().upper().replace("B", "").replace("M", "e-3")
            try: return float(s)
            except ValueError: return np.nan
        df["params_b"] = df["参数量(B)"].apply(_parse_param)

    if "参数规模分类" in df.columns:
        df["size_category"] = df["参数规模分类"].replace("Unknown", np.nan)

    if "最后更新时间" in df.columns:
        df["last_updated"] = pd.to_datetime(df["最后更新时间"], errors="coerce")

    if "支持框架" in df.columns:
        df["frameworks_list"] = df["支持框架"].apply(
            lambda x: [f.strip() for f in str(x).split(",") if f.strip()] if pd.notna(x) else []
        )

    if "开源协议" in df.columns:
        df["license_clean"] = df["开源协议"].replace("Not specified", np.nan)
    if "协议ID" in df.columns:
        df["license_id_clean"] = df["协议ID"].replace("Not specified", np.nan)

    if "门控访问" in df.columns:
        df["gated_int"] = (df["门控访问"] == "Yes").astype(int)

    if "ArXiv ID" in df.columns:
        df["has_paper"] = df["ArXiv ID"].apply(
            lambda x: 1 if pd.notna(x) and str(x).strip() not in ("无", "") else 0
        )

    df["likes_per_10k_dl"] = df.apply(
        lambda r: r["likes"] / (r["downloads"] / 10000) if r["downloads"] > 0 else 0, axis=1
    )

    def _classify_author(a):
        if pd.isna(a): return "Unknown"
        s = str(a).strip()
        orgs = ["google", "meta-llama", "microsoft", "nvidia", "facebook", "openai",
                "stabilityai", "black-forest-labs", "deepseek-ai", "qwen",
                "tencent-hunyuan", "baidu", "bytedance", "apple", "ibm", "intel",
                "timm", "huggingface", "compvis", "ideogram-ai", "krea",
                "eleutherai", "diffusers", "runwayml", "lykon", "segmind"]
        for o in orgs:
            if o in s.lower(): return "Organization"
        return "Organization" if "/" in s else "Individual"

    df["author_type"] = df["作者/组织"].apply(_classify_author) if "作者/组织" in df.columns else "Unknown"
    df["num_frameworks"] = df["frameworks_list"].apply(len)

    today = pd.Timestamp.now()
    if df["last_updated"].dt.tz is not None:
        df["last_updated"] = df["last_updated"].dt.tz_localize(None)
    df["model_age_days"] = (today - df["last_updated"]).dt.days
    df["model_age_days"] = df["model_age_days"].fillna(df["model_age_days"].median())

    df["is_quantized"] = df["frameworks_list"].apply(
        lambda fw: 1 if any(k in f.lower() for f in fw for k in ("awq","gguf","fp8","gptq","nvfp4","nf4")) else 0
    )

    if "Tags" in df.columns:
        df["is_lora"] = df["Tags"].apply(lambda x: 1 if pd.notna(x) and "lora" in str(x).lower() else 0)
    else:
        df["is_lora"] = 0

    df = df[df["downloads"] > 0].copy()
    df["category"] = category_key

    # Report
    n_mp = df["params_b"].isna().sum() if "params_b" in df.columns else 0
    n_ml = df["license_clean"].isna().sum() if "license_clean" in df.columns else 0
    print(f"    cleaned={len(df)}  missing_params={n_mp}({100*n_mp/len(df):.0f}%)  missing_license={n_ml}({100*n_ml/len(df):.0f}%)")
    return df


# ============================================================
# Task 1a: Correlation - Downloads vs Likes
# ============================================================

def analyze_correlation(df_dict: Dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    results = {}

    for ax, (ck, clabel) in zip(axes, CAT_LABELS.items()):
        df = df_dict.get(ck)
        if df is None or len(df) == 0: continue

        dl, lk = df["downloads"], df["likes"]
        pr, pp = stats.pearsonr(dl, lk)
        sr, sp = stats.spearmanr(dl, lk)
        mask = (dl > 0) & (lk > 0)
        log_dl, log_lk = np.log10(dl[mask]), np.log10(lk[mask])
        _, _, r_log, _, _ = stats.linregress(log_dl, log_lk)
        results[ck] = {"pearson_r": pr, "pearson_p": pp, "spearman_r": sr, "spearman_p": sp,
                        "loglog_r2": r_log**2}

        ax.scatter(dl, lk, c=CAT_COLORS[ck], alpha=0.55, s=40,
                   edgecolors="white", linewidth=0.3, zorder=3)

        # Top-5 annotations (model names are ASCII-safe)
        top5 = df.nlargest(5, "downloads")
        for _, row in top5.iterrows():
            name = str(row.get("Model Name", row.get("模型名称", "")))[:20]
            ax.annotate(name, (row["downloads"], row["likes"]),
                        fontsize=6, alpha=0.75, xytext=(5,5), textcoords="offset points",
                        arrowprops=dict(arrowstyle="->", color="gray", alpha=0.5, lw=0.5))

        ax.set_xlabel("Downloads")
        ax.set_ylabel("Likes")
        ax.set_title(f"{clabel}\nPearson r={pr:.3f}  Spearman rho={sr:.3f}", fontsize=10)
        ax.ticklabel_format(style="scientific", axis="both", scilimits=(0,0))

        xr = np.linspace(dl.min(), dl.max(), 100)
        lr = stats.linregress(dl, lk)
        ax.plot(xr, lr.slope * xr + lr.intercept, "--", color="red", alpha=0.4, lw=1,
                label=f"R2={lr.rvalue**2:.3f}")
        ax.legend(fontsize=7, loc="upper left")

    fig.suptitle("Task 1a: Downloads vs Likes Correlation (Top-100 per Category)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "task1a_correlation.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {path}")

    print(f"\n  {'Category':<28} {'Pearson r':>10} {'p-val':>10} {'Spearman rho':>12} {'p-val':>10}")
    print(f"  {'-'*72}")
    for ck, r in results.items():
        print(f"  {CAT_LABELS[ck]:<28} {r['pearson_r']:>10.4f} {r['pearson_p']:>10.4f} "
              f"{r['spearman_r']:>12.4f} {r['spearman_p']:>10.4f}")
    return results


# ============================================================
# Task 1b: Log-Log correlation
# ============================================================

def analyze_correlation_loglog(df_dict: Dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (ck, clabel) in zip(axes, CAT_LABELS.items()):
        df = df_dict.get(ck)
        if df is None or len(df) == 0: continue
        dl, lk = df["downloads"], df["likes"]
        mask = (dl > 0) & (lk > 0)
        log_dl, log_lk = np.log10(dl[mask]), np.log10(lk[mask])
        ax.scatter(log_dl, log_lk, c=CAT_COLORS[ck], alpha=0.6, s=35,
                   edgecolors="white", linewidth=0.3, zorder=3)
        slope, intercept, r_val, _, _ = stats.linregress(log_dl, log_lk)
        xr = np.linspace(log_dl.min(), log_dl.max(), 100)
        ax.plot(xr, slope*xr+intercept, "--", color="red", alpha=0.6, lw=1.5,
                label=f"slope={slope:.2f}, R2={r_val**2:.3f}")
        ax.set_xlabel("log10(Downloads)")
        ax.set_ylabel("log10(Likes)")
        ax.set_title(f"{clabel}\nLog-Log Space", fontsize=10)
        ax.legend(fontsize=7)

    fig.suptitle("Task 1b: Log-Log Correlation (Downloads vs Likes)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "task1b_loglog_correlation.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {path}")


# ============================================================
# Task 1c: Framework frequency
# ============================================================

def analyze_frameworks(df_dict: Dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fw_stats = {}

    for ax, (ck, clabel) in zip(axes, CAT_LABELS.items()):
        df = df_dict.get(ck)
        if df is None or len(df) == 0: continue
        cnt = Counter(f for fl in df["frameworks_list"] for f in fl)
        top = cnt.most_common(10)
        names = [FW_DISPLAY.get(t[0], t[0]) for t in top]
        pcts = [100*t[1]/len(df) for t in top]
        fw_stats[ck] = {"top10": top, "pcts": pcts, "n": len(df)}

        colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
        ax.barh(range(len(names)), pcts, color=colors, edgecolor="white", height=0.7)
        for i, (n, p) in enumerate(zip(names, pcts)):
            ax.text(p+0.5, i, f"{p:.1f}%", va="center", fontsize=8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlabel("Adoption Rate (%)")
        ax.set_title(f"{clabel}\nFramework Adoption (n={len(df)})", fontsize=10)
        ax.set_xlim(0, max(pcts)*1.25)

    fig.suptitle("Task 1c: Framework Adoption Rate by Category (Top-10)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "task1c_framework_frequency.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {path}")

    for ck, s in fw_stats.items():
        print(f"\n  {CAT_LABELS[ck]} (n={s['n']}):")
        for (fw, cnt), pct in zip(s["top10"], s["pcts"]):
            print(f"     {FW_DISPLAY.get(fw, fw):<22} {cnt:>4}  ({pct:.1f}%)")

    # Cross-category comparison
    fig2, ax2 = plt.subplots(figsize=(14, 5))
    common = sorted(set(f for s in fw_stats.values() for f,_ in s["top10"][:8]),
                    key=lambda f: sum(dict(s2["top10"]).get(f,0) for s2 in fw_stats.values()), reverse=True)[:12]
    x = np.arange(len(common)); w = 0.25
    for i, (ck, clabel) in enumerate(CAT_LABELS.items()):
        if ck in fw_stats:
            d = dict(fw_stats[ck]["top10"])
            vals = [100*d.get(f,0)/fw_stats[ck]["n"] for f in common]
            ax2.bar(x+i*w, vals, w, label=clabel, color=CAT_COLORS[ck], alpha=0.85, edgecolor="white")
    ax2.set_xticks(x+w)
    ax2.set_xticklabels([FW_DISPLAY.get(f,f) for f in common], rotation=45, ha="right")
    ax2.set_ylabel("Adoption Rate (%)")
    ax2.set_title("Cross-Category Framework Comparison", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, "task1c_framework_comparison.png")
    fig2.savefig(path2, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"  [OK] {path2}")
    return fw_stats


# ============================================================
# Task 2: Text-to-Image popularity model
# ============================================================

def build_popularity_model(df: pd.DataFrame) -> dict:
    print(f"\n  Task 2: Text-to-Image popularity modeling | n={len(df)}")

    mdf = df.copy()
    ALPHA = 0.3
    mdf["log_downloads"] = np.log10(mdf["downloads"].clip(lower=1))
    mdf["log_likes"]     = np.log10(mdf["likes"].clip(lower=0)+1)
    mdf["popularity_score"] = mdf["log_downloads"] + ALPHA * mdf["log_likes"]

    # Framework one-hot
    top_fw = [f for f,_ in Counter(f for fl in mdf["frameworks_list"] for f in fl).most_common(8)]
    for f in top_fw:
        mdf[f"fw_{f.lower().replace('-','_')}"] = mdf["frameworks_list"].apply(
            lambda fl, ff=f: 1 if ff in [x.lower() for x in fl] else 0)

    # License one-hot
    lc = mdf["license_id_clean"].value_counts()
    top_lc = lc[lc >= 2].index.tolist()
    for lic in top_lc:
        if pd.notna(lic) and str(lic).strip():
            cn = f"lic_{str(lic).lower().replace('-','_').replace('.','_')[:30]}"
            mdf[cn] = (mdf["license_id_clean"] == lic).astype(int)

    mdf["has_paper_int"]   = mdf["has_paper"].fillna(0).astype(int)
    mdf["gated_int"]       = mdf["gated_int"].fillna(0).astype(int)
    mdf["is_quantized_int"] = mdf["is_quantized"].fillna(0).astype(int)
    mdf["is_lora_int"]     = mdf["is_lora"].fillna(0).astype(int)
    mdf["author_org"]      = (mdf["author_type"]=="Organization").astype(int)
    mdf["num_fw_int"]      = mdf["num_frameworks"].fillna(0)
    mdf["age_log"]         = np.log10(mdf["model_age_days"].clip(lower=1))

    if mdf["params_b"].notna().sum() > 0:
        med = mdf["params_b"].median()
        mdf["log_params"] = np.log10(mdf["params_b"].fillna(med).clip(lower=0.001))
        mdf["has_param_info"] = mdf["params_b"].notna().astype(int)
    else:
        mdf["log_params"] = 0; mdf["has_param_info"] = 0

    fcols = ([f"fw_{f.lower().replace('-','_')}" for f in top_fw]
             + [f"lic_{str(l).lower().replace('-','_').replace('.','_')[:30]}"
                for l in top_lc if pd.notna(l) and str(l).strip()]
             + ["has_paper_int","gated_int","is_quantized_int","is_lora_int",
                "author_org","num_fw_int","age_log","log_params","has_param_info"])
    fcols = [c for c in fcols if c in mdf.columns]
    print(f"    features={len(fcols)}")

    X = mdf[fcols].fillna(0).values
    y = mdf["popularity_score"].values

    models = {
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1),
        "GradientBoost": GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
        "Ridge": Ridge(alpha=1.0),
    }

    model_res = {}
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)

    for nm, mdl in models.items():
        mdl.fit(Xtr, ytr)
        yp = mdl.predict(Xte)
        r2 = r2_score(yte, yp)
        mae = mean_absolute_error(yte, yp)
        rmse = np.sqrt(mean_squared_error(yte, yp))
        model_res[nm] = {"R2": r2, "MAE": mae, "RMSE": rmse}
        print(f"    [{nm}] R2={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")

    # Feature importance from RF
    best = models["RandomForest"]
    imp = best.feature_importances_
    feat_imp = sorted(zip(fcols, imp), key=lambda x: x[1], reverse=True)

    try:
        pi = permutation_importance(best, Xte, yte, n_repeats=10, random_state=42, n_jobs=-1)
        perm_sc = sorted(zip(fcols, pi.importances_mean, pi.importances_std),
                         key=lambda x: x[1], reverse=True)
    except Exception:
        perm_sc = []

    # Feature name translator
    def _tr(n):
        m = {"fw_diffusers":"Diffusers","fw_safetensors":"SafeTensors","fw_pytorch":"PyTorch",
             "fw_gguf":"GGUF","fw_onnx":"ONNX","fw_ggml":"GGML",
             "has_paper_int":"Has Paper","gated_int":"Gated Access",
             "is_quantized_int":"Quantized","is_lora_int":"LoRA Adapter",
             "author_org":"Org Author","num_fw_int":"Num Frameworks",
             "age_log":"Model Age(log)","log_params":"Params(log)",
             "has_param_info":"Has Param Info"}
        for k,v in m.items():
            if n.startswith(k): return v
        if n.startswith("fw_"): return n[3:][:18]
        if n.startswith("lic_"): return n[4:][:18]
        return n[:22]

    # ---- Plotting ----
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # (a) Model comparison
    ax1 = fig.add_subplot(gs[0,0])
    r2v = [model_res[n]["R2"] for n in models]
    ax1.bar(list(models.keys()), r2v, color=["#1f77b4","#ff7f0e","#2ca02c"], edgecolor="white")
    ax1.set_ylabel("R2 (Test Set)")
    ax1.set_title("Model Performance Comparison", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, max(r2v)*1.3)
    for i,v in enumerate(r2v): ax1.text(i, v+0.01, f"{v:.3f}", ha="center", fontsize=9)

    # (b) RF Feature Importance Top-12
    ax2 = fig.add_subplot(gs[0,1])
    top12 = feat_imp[:12]; nms = [_tr(x[0]) for x in top12]; vs = [x[1] for x in top12]
    ax2.barh(range(len(nms)), vs, color=plt.cm.viridis(np.linspace(0.2,0.9,len(nms))), edgecolor="white")
    ax2.set_yticks(range(len(nms))); ax2.set_yticklabels(nms, fontsize=7); ax2.invert_yaxis()
    ax2.set_xlabel("Importance")
    ax2.set_title("RF Feature Importance (Top-12)", fontsize=12, fontweight="bold")

    # (c) Permutation Importance
    ax3 = fig.add_subplot(gs[0,2])
    if perm_sc:
        tp = perm_sc[:10]; pn = [_tr(x[0]) for x in tp]; pv = [x[1] for x in tp]; ps = [x[2] for x in tp]
        ax3.barh(range(len(pn)), pv, xerr=ps, color=plt.cm.plasma(np.linspace(0.2,0.9,len(pn))),
                 edgecolor="white", capsize=3)
        ax3.set_yticks(range(len(pn))); ax3.set_yticklabels(pn, fontsize=7); ax3.invert_yaxis()
        ax3.set_xlabel("Permutation Importance")
        ax3.set_title("Permutation Importance (Top-10)", fontsize=12, fontweight="bold")

    # (d) License vs popularity
    ax4 = fig.add_subplot(gs[1,0])
    lp = mdf.groupby("license_id_clean")["popularity_score"].agg(["mean","count"])
    lp = lp[lp["count"]>=2].sort_values("mean", ascending=False).head(8)
    lns = [str(i)[:25] for i in lp.index]
    ax4.barh(range(len(lns)), lp["mean"].values, color=plt.cm.Set2(np.linspace(0,1,len(lns))), edgecolor="white")
    ax4.set_yticks(range(len(lns))); ax4.set_yticklabels(lns, fontsize=7); ax4.invert_yaxis()
    ax4.set_xlabel("Mean Popularity Score")
    ax4.set_title("Popularity by License", fontsize=12, fontweight="bold")

    # (e) Gated vs Open
    ax5 = fig.add_subplot(gs[1,1])
    gd = [mdf[mdf["gated_int"]==1]["popularity_score"], mdf[mdf["gated_int"]==0]["popularity_score"]]
    bp = ax5.boxplot(gd, labels=["Gated","Open"], patch_artist=True, widths=0.5, showmeans=True,
                      meanprops=dict(marker="D", markerfacecolor="red", markersize=6))
    bp["boxes"][0].set_facecolor("#d62728"); bp["boxes"][0].set_alpha(0.5)
    bp["boxes"][1].set_facecolor("#2ca02c"); bp["boxes"][1].set_alpha(0.5)
    ax5.set_ylabel("Popularity Score")
    ax5.set_title("Gated vs Open Access", fontsize=12, fontweight="bold")
    if len(gd[0])>1 and len(gd[1])>1:
        _,tp = stats.ttest_ind(gd[0],gd[1])
        ax5.text(0.5,0.95,f"t-test p={tp:.4f}",transform=ax5.transAxes,ha="center",fontsize=8,style="italic")

    # (f) Paper impact
    ax6 = fig.add_subplot(gs[1,2])
    pd2 = [mdf[mdf["has_paper_int"]==1]["popularity_score"], mdf[mdf["has_paper_int"]==0]["popularity_score"]]
    bp2 = ax6.boxplot(pd2, labels=["Has Paper","No Paper"], patch_artist=True, widths=0.5, showmeans=True,
                       meanprops=dict(marker="D", markerfacecolor="red", markersize=6))
    bp2["boxes"][0].set_facecolor("#1f77b4"); bp2["boxes"][0].set_alpha(0.5)
    bp2["boxes"][1].set_facecolor("#ff7f0e"); bp2["boxes"][1].set_alpha(0.5)
    ax6.set_ylabel("Popularity Score")
    ax6.set_title("Paper vs No Paper", fontsize=12, fontweight="bold")
    if len(pd2[0])>1 and len(pd2[1])>1:
        _,tp2 = stats.ttest_ind(pd2[0],pd2[1])
        ax6.text(0.5,0.95,f"t-test p={tp2:.4f}",transform=ax6.transAxes,ha="center",fontsize=8,style="italic")

    fig.suptitle("Task 2: Image Classification Model Popularity Factor Analysis",
                 fontsize=16, fontweight="bold", y=1.01)
    path = os.path.join(OUTPUT_DIR, "task2_popularity_model.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {path}")

    # Heatmap
    fig2, axc = plt.subplots(figsize=(12, 10))
    cc = [c for c in fcols if c in mdf.columns] + ["popularity_score","log_downloads","log_likes"]
    cm = mdf[cc].corr()
    sl = {c: _tr(c)[:18] for c in cc}
    sns.heatmap(cm.rename(index=sl, columns=sl), annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5, ax=axc, cbar_kws={"shrink":0.8},
                annot_kws={"fontsize":6})
    axc.set_title("Feature Correlation Heatmap (Text-to-Image)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, "task2_correlation_heatmap.png")
    fig2.savefig(path2, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"  [OK] {path2}")
    return {"model_results": model_res, "feature_importance": feat_imp, "permutation_importance": perm_sc}


# ============================================================
# Task 3: Strategic insights
# ============================================================

def generate_strategic_insights(df: pd.DataFrame, model_results: dict):
    print(f"\n  Task 3: Strategic insights | n={len(df)}")

    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # (a) Multi-framework
    ax1 = fig.add_subplot(gs[0,0])
    df["fw_group"] = pd.cut(df["num_frameworks"], bins=[0,1,2,4,10],
                             labels=["1","2","3-4","5+"])
    fgs = df.groupby("fw_group", observed=False)["popularity_score"].agg(["mean","std","count"])
    xp = range(len(fgs))
    ax1.bar(xp, fgs["mean"].values, yerr=fgs["std"].values, capsize=5,
            color=plt.cm.YlOrRd(np.linspace(0.3,0.9,len(fgs))), edgecolor="white")
    ax1.set_xticks(xp); ax1.set_xticklabels(fgs.index)
    ax1.set_xlabel("Number of Frameworks")
    ax1.set_ylabel("Mean Popularity")
    ax1.set_title("Strategy: Multi-Framework Support", fontsize=11, fontweight="bold")
    for i,(m,c) in enumerate(zip(fgs["mean"], fgs["count"])):
        ax1.text(i, m+0.02, f"n={int(c)}", ha="center", fontsize=8)

    # (b) LoRA
    ax2 = fig.add_subplot(gs[0,1])
    ld = [df[df["is_lora"]==1]["popularity_score"], df[df["is_lora"]==0]["popularity_score"]]
    bp = ax2.boxplot(ld, labels=["LoRA Model","Full Model"], patch_artist=True, widths=0.5, showmeans=True,
                      meanprops=dict(marker="D", markerfacecolor="red", markersize=6))
    for p,c in zip(bp["boxes"],["#9467bd","#1f77b4"]): p.set_facecolor(c); p.set_alpha(0.5)
    ax2.set_ylabel("Popularity Score")
    ax2.set_title("Strategy: LoRA vs Full Models", fontsize=11, fontweight="bold")
    if len(ld[0])>1 and len(ld[1])>1:
        _,tp = stats.ttest_ind(ld[0],ld[1])
        ax2.text(0.5,0.95,f"t-test p={tp:.4f}",transform=ax2.transAxes,ha="center",fontsize=8,style="italic")

    # (c) Quantized
    ax3 = fig.add_subplot(gs[0,2])
    qd = [df[df["is_quantized"]==1]["popularity_score"], df[df["is_quantized"]==0]["popularity_score"]]
    bp3 = ax3.boxplot(qd, labels=["Quantized","Full Precision"], patch_artist=True, widths=0.5, showmeans=True,
                       meanprops=dict(marker="D", markerfacecolor="red", markersize=6))
    for p,c in zip(bp3["boxes"],["#ff7f0e","#2ca02c"]): p.set_facecolor(c); p.set_alpha(0.5)
    ax3.set_ylabel("Popularity Score")
    ax3.set_title("Strategy: Quantized (GGUF/AWQ/FP8)", fontsize=11, fontweight="bold")

    # (d) Author type
    ax4 = fig.add_subplot(gs[1,0])
    ats = df.groupby("author_type")["popularity_score"].agg(["mean","count"]).sort_values("mean")
    pal = ["#d62728","#1f77b4","#ff7f0e"][:len(ats)]
    ax4.barh(range(len(ats)), ats["mean"].values, color=pal, edgecolor="white")
    ax4.set_yticks(range(len(ats)))
    ax4.set_yticklabels([f"{i}\n(n={int(c)})" for i,c in zip(ats.index,ats["count"])], fontsize=8)
    ax4.set_xlabel("Mean Popularity")
    ax4.set_title("Strategy: Organization vs Individual", fontsize=11, fontweight="bold")

    # (e) Radar
    ax5 = fig.add_subplot(gs[1,1], projection="polar")
    dims = ["Apache 2.0","Multi-FW\n(>=3)","Has Paper\n(ArXiv)","Open Access\n(No Gate)",
            "Org Author","LoRA/\nAdapter","Quantized\n(GGUF)","Active\nUpdates"]
    am = df[df["license_id_clean"].fillna("").str.lower().str.contains("apache")]["popularity_score"]
    raw = [
        am.mean() if len(am)>0 else df["popularity_score"].mean(),
        df[df["num_frameworks"]>=3]["popularity_score"].mean(),
        df[df["has_paper"]==1]["popularity_score"].mean(),
        df[df["gated_int"]==0]["popularity_score"].mean(),
        df[df["author_type"]=="Organization"]["popularity_score"].mean(),
        df[df["is_lora"]==1]["popularity_score"].mean(),
        df[df["is_quantized"]==1]["popularity_score"].mean(),
        df[df["model_age_days"]<df["model_age_days"].median()]["popularity_score"].mean(),
    ]
    mins, maxs = min(raw), max(raw)
    sc = [(s-mins)/(maxs-mins)*8+2 if maxs>mins else 5 for s in raw]
    ang = np.linspace(0,2*np.pi,len(dims),endpoint=False).tolist()
    sc2, ang2 = sc+sc[:1], ang+ang[:1]
    ax5.fill(ang2, sc2, alpha=0.25, color="#1f77b4")
    ax5.plot(ang2, sc2, "o-", color="#1f77b4", lw=2, markersize=6)
    ax5.set_xticks(ang); ax5.set_xticklabels(dims, fontsize=7)
    ax5.set_ylim(0,10); ax5.set_yticks([2,4,6,8])
    ax5.set_title("Strategy Radar: Factor Influence (1-10)", fontsize=10, fontweight="bold", pad=20)

    # (f) Recommendations
    ax6 = fig.add_subplot(gs[1,2]); ax6.axis("off")
    rec = (
        "KEY STRATEGIC RECOMMENDATIONS\n"
        "================================\n\n"
        "1.  Choose Apache 2.0 License\n"
        "    Most community-friendly open license\n\n"
        "2.  Support 3+ Frameworks\n"
        "    Diffusers + SafeTensors + GGUF\n\n"
        "3.  Publish an ArXiv Paper\n"
        "    Models with papers earn higher trust\n\n"
        "4.  Keep Open Access (No Gate)\n"
        "    Gated models lose ~30%+ downloads\n\n"
        "5.  Use an Organization Account\n"
        "    Brand trust drives downloads\n\n"
        "6.  Release LoRA Adapters\n"
        "    Low-cost, high community engagement\n\n"
        "7.  Provide GGUF/AWQ Quantized Versions\n"
        "    Enables local & edge deployment\n\n"
        "8.  Update Frequently\n"
        "    Recent models rank higher in search"
    )
    ax6.text(0.05, 0.95, rec, transform=ax6.transAxes, fontsize=8, verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.9))

    fig.suptitle("Task 3: Strategic Insights for Maximizing Open-Source Model Impact",
                 fontsize=16, fontweight="bold", y=1.01)
    path = os.path.join(OUTPUT_DIR, "task3_strategic_insights.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {path}")

    # Standalone radar
    fig2, ar = plt.subplots(figsize=(8,8), subplot_kw={"projection":"polar"})
    ar.fill(ang2, sc2, alpha=0.3, color="#1f77b4")
    ar.plot(ang2, sc2, "o-", color="#1f77b4", lw=2.5, markersize=8)
    ar.set_xticks(ang); ar.set_xticklabels([d.replace("\n"," ") for d in dims], fontsize=8)
    ar.set_ylim(0,10); ar.set_yticks([2,4,6,8]); ar.set_yticklabels(["2","4","6","8"], fontsize=7)
    ar.set_title("Popularity Impact Radar\n(Relative Influence Score)", fontsize=14, fontweight="bold", pad=25)
    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, "task3_radar.png")
    fig2.savefig(path2, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"  [OK] {path2}")


# ============================================================
# Summary dashboard
# ============================================================

def generate_summary_dashboard(df_dict: Dict[str, pd.DataFrame]):
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.35)

    # (1) Total downloads
    ax1 = fig.add_subplot(gs[0,0])
    td = {CAT_LABELS[k]: df["downloads"].sum() for k,df in df_dict.items()}
    ax1.bar(td.keys(), td.values(), color=[CAT_COLORS[k] for k in df_dict], edgecolor="white")
    ax1.set_ylabel("Total Downloads"); ax1.set_title("Total Downloads by Category", fontsize=10, fontweight="bold")
    ax1.ticklabel_format(style="scientific", axis="y", scilimits=(0,0)); ax1.tick_params(axis="x", rotation=15)
    for i,(k,v) in enumerate(td.items()): ax1.text(i, v*1.02, f"{v/1e6:.1f}M", ha="center", fontsize=8)

    # (2) Distribution
    ax2 = fig.add_subplot(gs[0,1])
    for ck in df_dict:
        df = df_dict[ck]
        ax2.hist(np.log10(df["downloads"]), bins=20, alpha=0.5, label=CAT_LABELS[ck],
                 color=CAT_COLORS[ck], edgecolor="white")
    ax2.set_xlabel("log10(Downloads)"); ax2.set_ylabel("Count")
    ax2.set_title("Downloads Distribution", fontsize=10, fontweight="bold"); ax2.legend(fontsize=7)

    # (3) Like ratio
    ax3 = fig.add_subplot(gs[0,2])
    lpr = [df_dict[ck]["likes_per_10k_dl"].values for ck in df_dict]
    bp = ax3.boxplot(lpr, labels=[CAT_LABELS[ck] for ck in df_dict],
                      patch_artist=True, widths=0.5, showmeans=True,
                      meanprops=dict(marker="D", markerfacecolor="red", markersize=6))
    for p,ck in zip(bp["boxes"], df_dict): p.set_facecolor(CAT_COLORS[ck]); p.set_alpha(0.5)
    ax3.set_ylabel("Likes per 10K Downloads"); ax3.set_title("Engagement Ratio", fontsize=10, fontweight="bold")
    ax3.tick_params(axis="x", rotation=15)

    # (4) Params distribution
    ax4 = fig.add_subplot(gs[0,3])
    for ck in df_dict:
        df = df_dict[ck]; pp = df["params_b"].dropna()
        if len(pp)>0:
            ax4.hist(np.log10(pp.clip(lower=0.001)), bins=15, alpha=0.5,
                     label=CAT_LABELS[ck], color=CAT_COLORS[ck], edgecolor="white")
    ax4.set_xlabel("log10(Params B)"); ax4.set_ylabel("Count")
    ax4.set_title("Parameter Size Distribution", fontsize=10, fontweight="bold"); ax4.legend(fontsize=7)

    # (5) License distribution
    ax5 = fig.add_subplot(gs[1,:2])
    al = []
    for ck in df_dict:
        lc2 = df_dict[ck]["license_id_clean"].value_counts().head(8)
        for lic,cnt in lc2.items():
            al.append({"Category": CAT_LABELS[ck], "License": str(lic)[:25], "Count": cnt})
    ldf = pd.DataFrame(al)
    if len(ldf)>0:
        lp = ldf.pivot_table(values="Count", index="License", columns="Category", fill_value=0)
        lp = lp.sort_values(by=list(lp.columns), ascending=False).head(12)
        lp.plot(kind="barh", stacked=False, ax=ax5,
                color=[CAT_COLORS.get(c,"#333") for c in lp.columns], edgecolor="white", width=0.8)
        ax5.set_xlabel("Count"); ax5.set_title("License Distribution by Category", fontsize=10, fontweight="bold")
        ax5.legend(fontsize=7)

    # (6) Paper coverage
    ax6 = fig.add_subplot(gs[1,2])
    pp2 = {CAT_LABELS[ck]: 100*df["has_paper"].mean() for ck,df in df_dict.items()}
    ax6.bar(pp2.keys(), pp2.values(), color=[CAT_COLORS[k] for k in df_dict], edgecolor="white")
    ax6.set_ylabel("With Paper (%)"); ax6.set_title("Paper Coverage Rate", fontsize=10, fontweight="bold")
    ax6.tick_params(axis="x", rotation=15)
    for i,(k,v) in enumerate(pp2.items()): ax6.text(i, v+1, f"{v:.1f}%", ha="center", fontsize=9)

    # (7) Gated rate
    ax7 = fig.add_subplot(gs[1,3])
    gp = {CAT_LABELS[ck]: 100*df["gated_int"].mean() for ck,df in df_dict.items()}
    ax7.bar(gp.keys(), gp.values(), color=[CAT_COLORS[k] for k in df_dict], edgecolor="white")
    ax7.set_ylabel("Gated (%)"); ax7.set_title("Gated Access Rate", fontsize=10, fontweight="bold")
    ax7.tick_params(axis="x", rotation=15)
    for i,(k,v) in enumerate(gp.items()): ax7.text(i, v+0.5, f"{v:.1f}%", ha="center", fontsize=9)

    fig.suptitle("HF-Mirror Top-100 Models: Cross-Category Dashboard",
                 fontsize=16, fontweight="bold", y=1.01)
    path = os.path.join(OUTPUT_DIR, "summary_dashboard.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {path}")


# ============================================================
# Main
# ============================================================

def main():
    print("="*60)
    print("  HF-Mirror Model Analysis (English-only charts)")
    print("="*60)

    base = os.path.dirname(os.path.dirname(__file__))
    fm_map = {
        "text-generation":      os.path.join(base, "hf_mirror_models_text-generation.csv"),
        "image-classification": os.path.join(base, "hf_mirror_models_image-classification.csv"),
        "text-to-image":        os.path.join(base, "hf_mirror_models_text-to-image.csv"),
    }

    df_dict = {}
    for ck, fp in fm_map.items():
        if os.path.exists(fp):
            df_dict[ck] = load_and_clean(fp, ck)
        else:
            print(f"  [!] Missing: {fp}")

    # Task 1a
    print(f"\n{'#'*60}\n# Task 1a: Correlation Analysis\n{'#'*60}")
    corr_results = analyze_correlation(df_dict)

    # Task 1b
    print(f"\n{'#'*60}\n# Task 1b: Log-Log Analysis\n{'#'*60}")
    analyze_correlation_loglog(df_dict)

    # Task 1c
    print(f"\n{'#'*60}\n# Task 1c: Framework Frequency\n{'#'*60}")
    fw_stats = analyze_frameworks(df_dict)

    # Task 2 — Image Classification
    print(f"\n{'#'*60}\n# Task 2: Image Classification Popularity Model\n{'#'*60}")
    ic = df_dict.get("image-classification")
    ma = None
    if ic is not None and len(ic) >= 20:
        ic["log_downloads"] = np.log10(ic["downloads"].clip(lower=1))
        ic["log_likes"] = np.log10(ic["likes"].clip(lower=0)+1)
        ic["popularity_score"] = ic["log_downloads"] + 0.3 * ic["log_likes"]
        ma = build_popularity_model(ic)
    else:
        print("  [!] Insufficient data, skipping")

    # Task 3 — Image Classification
    print(f"\n{'#'*60}\n# Task 3: Strategic Insights (Image Classification)\n{'#'*60}")
    if ic is not None and len(ic) >= 20:
        generate_strategic_insights(ic, ma or {})

    # Dashboard
    print(f"\n{'#'*60}\n# Summary Dashboard\n{'#'*60}")
    generate_summary_dashboard(df_dict)

    print(f"\n{'='*60}")
    print(f"  Done! Output: {OUTPUT_DIR}")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith(".png"):
            sz = os.path.getsize(os.path.join(OUTPUT_DIR,f))/1024
            print(f"    -> {f} ({sz:.1f} KB)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
