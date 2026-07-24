#!/usr/bin/env python3
"""
前程无忧 (51job) AI 岗位数据采集 — 改进版
=========================================
Playwright + API 拦截, 反检测 JS 注入绕过 WAF。
10 关键词 × 12 城市 × 2 页/城市。

采集字段：岗位名称 / 城市 / 薪资上下限 / 学历 / 经验 / 标签 / 描述 / 发布时间

改进点（相对原版）:
  1. 更完善的字段 fallback — 降低发布时间/区县/学历空值率
  2. 首条 API 响应结构诊断 — 打印实际字段名辅助调试
  3. 输出到 four/ 目录

使用方法:
  pip install playwright && playwright install chromium
  python four/scrape_51job.py                      # 有头模式
  python four/scrape_51job.py --headless            # 无头模式
"""

import asyncio
import re
import csv
import os
import sys
import random
import logging
import argparse
from datetime import datetime
from typing import List, Set, Tuple, Optional
from dataclasses import dataclass

# ============================================================
# 配置
# ============================================================

AI_KEYWORDS = [
    "人工智能",           # 通用 AI
    "大模型工程师",       # LLM
    "机器学习工程师",     # ML
    "深度学习工程师",     # DL
    "计算机视觉工程师",   # CV
    "NLP 工程师",         # NLP
    "AIGC 工程师",        # 生成式 AI
    "自动驾驶算法",       # 自动驾驶
    "机器人算法",         # 机器人
    "AI 产品经理",        # AI 产品
]

CITIES = [
    ("010000", "北京"), ("020000", "上海"), ("030200", "广州"),
    ("040000", "深圳"), ("080200", "杭州"), ("090200", "成都"),
    ("070200", "南京"), ("180200", "武汉"), ("070300", "苏州"),
    ("270200", "西安"), ("190200", "长沙"), ("220200", "合肥"),
]

DEFAULT_PAGES = 2
PAGE_DELAY = (4, 8)          # 关键词间随机延时 (秒)

SEARCH_URL = "https://we.51job.com/pc/search"
API_PATH   = "api/job/search-pc"

# AI 关键词过滤 — 岗位名或描述必须命中以下之一才保留
AI_FILTER = re.compile(
    r'AI|人工智能|大模型|LLM|大语言模型|机器学习|深度学习|NLP|自然语言|'
    r'计算机视觉|CV|图像识别|图像算法|目标检测|OCR|语音识别|语音合成|'
    r'语音算法|ASR|TTS|推荐算法|推荐系统|自动驾驶|无人驾驶|感知算法|'
    r'机器人|SLAM|AIGC|生成式|扩散模型|Diffusion|GAN|知识图谱|'
    r'强化学习|RL|数据挖掘|算法工程师|模型训练|模型部署|模型优化|'
    r'推理优化|RAG|LoRA|微调|多模态|Transformer|BERT|GPT|'
    r'PyTorch|TensorFlow|神经网络|联邦学习|MLOps|向量数据库'
)

# 脚本所在目录的父目录 (项目根)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "four")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
)
logger = logging.getLogger("51job")


# ============================================================
# 数据模型
# ============================================================

@dataclass
class JobItem:
    keyword: str = ""
    job_id: str = ""
    job_name: str = ""
    company: str = ""
    city: str = ""
    district: str = ""
    salary_raw: str = ""
    salary_min: float = 0.0
    salary_max: float = 0.0
    degree: str = ""
    experience: str = ""
    tags: str = ""
    desc: str = ""
    publish_date: str = ""
    crawl_time: str = ""

    CSV_HEADER = [
        "搜索关键词", "岗位ID", "岗位名称", "公司名称",
        "城市", "区县", "原始薪资", "月薪下限(K)", "月薪上限(K)",
        "学历要求", "经验要求", "岗位标签", "岗位描述",
        "发布时间", "采集时间",
    ]

    def to_row(self) -> list:
        return [
            self.keyword, self.job_id, self.job_name, self.company,
            self.city, self.district, self.salary_raw,
            self.salary_min, self.salary_max,
            self.degree, self.experience, self.tags, self.desc,
            self.publish_date, self.crawl_time,
        ]


# ============================================================
# 薪资解析
# ============================================================

def parse_salary(s: str) -> Tuple[float, float]:
    """解析薪资字符串 -> (下限K, 上限K); 面议返回(0,0)"""
    s = str(s).strip().replace(" ", "").replace(",", "")
    if not s or any(w in s for w in ("面议", "面谈", "薪资面议")):
        return (0, 0)
    nums = re.findall(r'(\d+\.?\d*)', s)
    if len(nums) < 2:
        return (0, 0)
    try:
        lo, hi = float(nums[0]), float(nums[1])
    except ValueError:
        return (0, 0)
    # 单位转换 -> K/月
    if "千" in s or "K" in s.upper():
        pass
    elif "万/年" in s:
        lo, hi = lo * 10 / 12, hi * 10 / 12
    elif "万" in s:
        lo, hi = lo * 10, hi * 10
    elif "元/天" in s:
        lo, hi = lo * 22 / 1000, hi * 22 / 1000
    elif "元" in s:
        lo, hi = lo / 1000, hi / 1000
    if lo > hi:
        lo, hi = hi, lo
    return (round(lo, 2), round(hi, 2))


# ============================================================
# 字段提取辅助 — 多 fallback 降低空值
# ============================================================

def extract_degree(job: dict) -> str:
    """学历 — 按优先级尝试多个字段名"""
    for key in ("degreeString", "degreeName", "degree", "eduLevel",
                "education", "eduLevelName", "educationName",
                "minEduLevel", "reqDegree"):
        v = job.get(key)
        if v and str(v).strip():
            return str(v).strip()
    return ""


def extract_experience(job: dict) -> str:
    """经验 — 按优先级尝试多个字段名"""
    for key in ("workYearString", "workYearName", "workYear",
                "experience", "expRequire", "reqWorkYear",
                "workYearText", "yearRequired"):
        v = job.get(key)
        if v and str(v).strip():
            return str(v).strip()
    return ""


def extract_publish_date(job: dict) -> str:
    """发布时间 — 按优先级尝试多个字段名"""
    for key in ("issueDate", "createDate", "publishDate", "postDate",
                "refreshDate", "updateDate", "issuedate", "createdate",
                "pubDate", "releaseDate", "publishTime", "createTime"):
        v = job.get(key)
        if v and str(v).strip():
            val = str(v).strip()
            # 统一截断到日期部分 "2025-01-15" 或 "2025-01-15 10:30:00"
            if len(val) >= 10:
                return val[:10] if " " not in val or len(val) <= 10 else val[:19]
            return val
    return ""


def extract_district(job: dict) -> Tuple[str, str]:
    """从 job 中提取 (城市, 区县) — 兼容多种字段格式"""
    # 主字段: jobAreaString (格式: "北京·海淀区")
    area = str(job.get("jobAreaString", ""))
    if not area:
        # fallback: 尝试其他字段
        for key in ("jobArea", "area", "city", "location", "workCity",
                    "cityName", "region"):
            v = job.get(key)
            if v and str(v).strip():
                area = str(v).strip()
                break

    if not area:
        return ("", "")

    # 尝试多种分隔符
    if "·" in area:
        parts = area.split("·", 1)
        return (parts[0].strip(), parts[1].strip() if len(parts) > 1 else "")
    elif "-" in area:
        parts = area.split("-", 1)
        return (parts[0].strip(), parts[1].strip() if len(parts) > 1 else "")
    elif " " in area:
        parts = area.split(" ", 1)
        return (parts[0].strip(), parts[1].strip() if len(parts) > 1 else "")

    # 单段 — 尝试从 city 字段补区县
    district_raw = str(job.get("district", "") or
                       job.get("districtName", "") or
                       job.get("areaDetail", ""))
    if district_raw:
        return (area.strip(), district_raw.strip())
    return (area.strip(), "")


def extract_tags(job: dict) -> str:
    """岗位标签 — 从多种字段聚合"""
    tags = []
    # jobTags 列表
    tag_list = job.get("jobTags", []) or []
    if isinstance(tag_list, list):
        tags.extend(str(t) for t in tag_list if t)

    # 补充: 属性标签 (五险一金、双休等)
    attr_list = job.get("attribute", []) or []
    if isinstance(attr_list, list):
        tags.extend(str(a) for a in attr_list if a)

    # 补充: 福利标签
    welfare = job.get("welfare", []) or job.get("welfareList", []) or []
    if isinstance(welfare, list):
        tags.extend(str(w) for w in welfare[:5])

    return ", ".join(tags[:15])


# ============================================================
# API 响应诊断 (首条响应打印字段名辅助调试)
# ============================================================

_diagnosed: bool = False


def diagnose_response(data: dict):
    """打印首条 API 响应中 job item 的所有字段名，辅助发现可用字段"""
    global _diagnosed
    if _diagnosed:
        return
    _diagnosed = True
    try:
        job_list = data.get("resultbody", {}).get("job", {}).get("items", [])
        if not job_list:
            logger.warning("[诊断] API 响应中无 job items")
            return
        first = job_list[0]
        keys = sorted(first.keys())
        logger.info(f"[诊断] 首条 job item 共 {len(keys)} 个字段: {keys}")

        # 针对性检查目标字段
        targets = {
            "发布时间": ["issueDate", "createDate", "publishDate", "postDate",
                       "refreshDate", "updateDate", "issuedate"],
            "区县": ["jobAreaString", "jobArea", "district", "districtName", "areaDetail"],
            "学历": ["degreeString", "degreeName", "degree", "eduLevel", "education"],
            "经验": ["workYearString", "workYearName", "workYear", "experience"],
        }
        for label, fields in targets.items():
            found = [(f, first.get(f)) for f in fields if first.get(f)]
            if found:
                logger.info(f"[诊断] {label} 命中: {found[:3]}")
            else:
                logger.warning(f"[诊断] {label} 全部为空!")
    except Exception as e:
        logger.warning(f"[诊断] 响应结构解析失败: {e}")


# ============================================================
# 爬虫核心
# ============================================================

class Job51Scraper:
    def __init__(self, headless: bool = False):
        self.headless = headless
        self.results: List[JobItem] = []
        self.seen: Set[str] = set()

    async def run(self, keywords: List[str], pages: int,
                  cities: List[Tuple[str, str]]) -> List[JobItem]:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            # 优先使用系统 Chrome (指纹真实, WAF 不易识别)
            try:
                browser = await p.chromium.launch(
                    headless=self.headless,
                    channel="chrome",
                    args=["--disable-blink-features=AutomationControlled"],
                )
                logger.info("使用系统 Chrome")
            except Exception:
                logger.warning("系统 Chrome 不可用, 回退内置 Chromium")
                browser = await p.chromium.launch(
                    headless=self.headless,
                    args=["--disable-blink-features=AutomationControlled",
                          "--no-sandbox"],
                )

            ctx = await browser.new_context(
                viewport={"width": 1920, "height": 1080},
                locale="zh-CN",
            )
            pg = await ctx.new_page()

            # === API 响应拦截 ===
            buf: List[dict] = []

            async def on_resp(response):
                if API_PATH in response.url:
                    try:
                        buf.append(await response.json())
                    except Exception:
                        pass

            pg.on("response", on_resp)

            total = len(keywords) * len(cities)
            idx = 0
            for city_code, city_name in cities:
                for kw in keywords:
                    idx += 1
                    logger.info(f"[{idx}/{total}] {kw} @ {city_name}")
                    await self._crawl(pg, kw, city_code, pages, buf)
                    # 关键词间随机延时
                    await asyncio.sleep(random.uniform(*PAGE_DELAY))

            await browser.close()

        # 按薪资中位数降序排列
        self.results.sort(
            key=lambda x: (x.salary_max + x.salary_min) / 2
            if (x.salary_max + x.salary_min) > 0 else 0,
            reverse=True,
        )
        return self.results

    async def _crawl(self, pg, kw: str, city_code: str,
                     pages: int, buf: list):
        """抓取单个 (关键词, 城市) 组合"""
        buf.clear()

        # --- 第1页 ---
        url = (f"{SEARCH_URL}?keyword={kw}&jobArea={city_code}"
               f"&searchType=2&currPage=1")
        try:
            await pg.goto(url, wait_until="domcontentloaded", timeout=60000)
        except Exception:
            pass
        await self._wait_for_api(buf)

        if not buf:
            logger.warning(f"    无 API 响应, 跳过")
            return

        # 诊断首条响应
        diagnose_response(buf[0])

        items = self._parse(buf[0], kw)
        self._add(items)
        logger.info(f"    第1页: {len(items)}条 | 累计 {len(self.results)}")

        # --- 第2+页 ---
        for pn in range(2, pages + 1):
            await asyncio.sleep(random.uniform(2, 5))
            buf.clear()
            pu = (f"{SEARCH_URL}?keyword={kw}&jobArea={city_code}"
                  f"&searchType=2&currPage={pn}")
            try:
                await pg.goto(pu, wait_until="domcontentloaded", timeout=30000)
            except Exception:
                pass
            await self._wait_for_api(buf, timeout=15)
            if buf:
                items = self._parse(buf[0], kw)
                self._add(items)
                if not items:
                    break  # 无结果或全部重复, 提前终止
            else:
                break

    # ── 解析 ──────────────────────────────────────────────

    def _parse(self, data: dict, keyword: str) -> List[JobItem]:
        """解析单页 API 响应 JSON -> JobItem 列表"""
        items: List[JobItem] = []
        try:
            jlist = data["resultbody"]["job"]["items"]
        except (KeyError, TypeError):
            return items

        ct = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for j in jlist:
            # 岗位名 & 描述
            name = str(j.get("jobName", ""))
            desc_raw = str(j.get("jobDescribe", ""))
            # HTML 标签清理
            desc = re.sub(r'<[^>]+>', ' ', desc_raw)
            desc = re.sub(r'\s+', ' ', desc).strip()

            # ── AI 过滤 ──
            if not AI_FILTER.search(name + " " + desc):
                continue

            # ── 薪资 ──
            sr = str(j.get("provideSalaryString", ""))
            lo, hi = parse_salary(sr)
            if lo == 0 and hi == 0:
                continue  # 跳过面议/无效薪资

            # ── 城市 & 区县 (多 fallback) ──
            city, district = extract_district(j)

            # ── 学历 (多 fallback) ──
            degree = extract_degree(j)

            # ── 经验 (多 fallback) ──
            exp = extract_experience(j)

            # ── 发布时间 (多 fallback) ──
            pub = extract_publish_date(j)

            # ── 标签 ──
            tags = extract_tags(j)

            items.append(JobItem(
                keyword=keyword,
                job_id=str(j.get("jobId", "")),
                job_name=name,
                company=str(j.get("companyName", "")),
                city=city,
                district=district,
                salary_raw=sr,
                salary_min=lo,
                salary_max=hi,
                degree=degree,
                experience=exp,
                tags=tags,
                desc=desc[:600],
                publish_date=pub,
                crawl_time=ct,
            ))

        return items

    # ── 去重 & 累加 ──────────────────────────────────────

    def _add(self, items: List[JobItem]):
        for it in items:
            if it.job_id and it.job_id not in self.seen:
                self.seen.add(it.job_id)
                self.results.append(it)

    # ── 等待 API 响应 ────────────────────────────────────

    async def _wait_for_api(self, buf: list, timeout: int = 25):
        """轮询等待 API 拦截到响应"""
        for _ in range(timeout * 2):
            await asyncio.sleep(0.5)
            if buf:
                return


# ============================================================
# CSV 导出 & 统计
# ============================================================

def export_csv(jobs: List[JobItem], filepath: str):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(JobItem.CSV_HEADER)
        for j in jobs:
            w.writerow(j.to_row())

    n = len(jobs)
    n_sal = sum(1 for j in jobs if j.salary_max > 0)
    n_district = sum(1 for j in jobs if j.district)
    n_degree = sum(1 for j in jobs if j.degree)
    n_date = sum(1 for j in jobs if j.publish_date)
    cities_set = sorted(set(j.city for j in jobs if j.city))
    track: dict = {}
    for j in jobs:
        track[j.keyword] = track.get(j.keyword, 0) + 1

    print(f"\n{'='*60}")
    print(f"  51job AI 岗位采集 — 完成!")
    print(f"{'='*60}")
    print(f"  总岗位数:       {n}")
    print(f"  有效薪资:       {n_sal} ({100*n_sal//max(n,1)}%)")
    print(f"  有区县:         {n_district} ({100*n_district//max(n,1)}%)")
    print(f"  有学历:         {n_degree} ({100*n_degree//max(n,1)}%)")
    print(f"  有发布时间:     {n_date} ({100*n_date//max(n,1)}%)")
    print(f"  覆盖城市:       {len(cities_set)} — {', '.join(cities_set[:12])}")
    if n > 0:
        lo_min = min(j.salary_min for j in jobs if j.salary_min > 0)
        hi_max = max(j.salary_max for j in jobs if j.salary_max > 0)
        print(f"  薪资范围:       {lo_min:.0f}K ~ {hi_max:.0f}K")
    print(f"\n  各赛道样本量:")
    for kw, cnt in sorted(track.items(), key=lambda x: x[1], reverse=True):
        flag = " ⚠ <30" if cnt < 30 else ""
        print(f"    {kw:<22} {cnt:>4}{flag}")
    print(f"\n  输出文件: {filepath}")
    print(f"{'='*60}")


# ============================================================
# CLI 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="前程无忧 AI 岗位采集 — 10 关键词 × 12 城市"
    )
    parser.add_argument("--pages", type=int, default=DEFAULT_PAGES,
                        help=f"每(关键词×城市)抓取页数 (默认 {DEFAULT_PAGES})")
    parser.add_argument("--headless", action="store_true",
                        help="无头模式运行")
    parser.add_argument("--keywords", type=str, default="all",
                        help="逗号分隔关键词, 或 'all' 使用全部 10 个")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 CSV 路径 (默认 four/ai_jobs_<时间戳>.csv)")
    args = parser.parse_args()

    keywords = (AI_KEYWORDS if args.keywords == "all"
                else [k.strip() for k in args.keywords.split(",")])

    print(f"{'='*60}")
    print(f"  前程无忧 (51job) AI 岗位数据采集")
    print(f"{'='*60}")
    print(f"  关键词: {len(keywords)} 个")
    print(f"  城市数: {len(CITIES)} 个")
    print(f"  每组合页数: {args.pages}")
    print(f"  预计最多请求: {len(keywords) * len(CITIES) * args.pages}")
    print(f"  模式: {'无头' if args.headless else '有头'}")
    print(f"{'='*60}\n")

    scraper = Job51Scraper(headless=args.headless)
    jobs = asyncio.run(scraper.run(keywords, args.pages, CITIES))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_out = os.path.join(OUTPUT_DIR, f"ai_jobs_51job_{ts}.csv")
    fp = args.output or default_out
    export_csv(jobs, fp)


if __name__ == "__main__":
    main()
