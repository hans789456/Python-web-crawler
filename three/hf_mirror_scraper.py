#!/usr/bin/env python3
"""
HF-Mirror 模型数据爬取工具
==========================
针对 Hugging Face Mirror (hf-mirror.com) 平台，爬取以下三个技术方向
下载量排名前 100 的模型数据：

  ① 文本生成     (Text Generation)     → pipeline_tag: text-generation
  ② 图像分类     (Image Classification) → pipeline_tag: image-classification
  ③ 文本生成图像 (Text to Image)        → pipeline_tag: text-to-image

采集字段：
  - 模型名称         (Model Name)
  - 累计下载量       (Downloads)
  - 社区点赞数       (Likes)
  - 参数规模         (Parameter Size + Size Category)
  - 最后更新时间     (Last Modified)
  - 支持框架         (Frameworks)
  - 开源协议         (License)
  - 关联学术论文     (ArXiv ID / Paper Link)
  - 模型作者         (Author)
  - Pipeline Tag     (任务标签)
  - Tags             (模型标签)

使用方式：
  python hf_mirror_scraper.py                          # 使用默认配置
  python hf_mirror_scraper.py --workers 10             # 10 并发
  python hf_mirror_scraper.py --output ./results       # 自定义输出目录
  python hf_mirror_scraper.py --base-url https://hf-mirror.com  # 镜像站点
  python hf_mirror_scraper.py --categories all         # 爬取全部三个类别
  python hf_mirror_scraper.py --categories text-generation  # 仅爬取一个类别

依赖安装：
  pip install requests tqdm

参考文档：
  - Hugging Face Hub API: https://huggingface.co/docs/hub/api
  - HF-Mirror: https://hf-mirror.com
"""

import requests
import json
import csv
import time
import re
import os
import sys
import argparse
import logging
from datetime import datetime
from typing import Optional, Dict, List, Any, Tuple, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse
from collections import OrderedDict

# ---------------------------------------------------------------------------
# 可选依赖
# ---------------------------------------------------------------------------
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    # 提供简易占位
    def tqdm(iterable, **kwargs):
        return iterable

# ---------------------------------------------------------------------------
# 配置常量
# ---------------------------------------------------------------------------
HF_MIRROR_BASE = "https://hf-mirror.com"
HF_OFFICIAL_BASE = "https://huggingface.co"

# 三个目标技术方向 → pipeline_tag 映射
CATEGORIES: Dict[str, Dict[str, str]] = OrderedDict({
    "text-generation": {
        "pipeline_tag": "text-generation",
        "name_cn": "文本生成",
        "name_en": "Text Generation",
    },
    "image-classification": {
        "pipeline_tag": "image-classification",
        "name_cn": "图像分类",
        "name_en": "Image Classification",
    },
    "text-to-image": {
        "pipeline_tag": "text-to-image",
        "name_cn": "文本生成图像",
        "name_en": "Text to Image",
    },
})

# 请求配置
DEFAULT_WORKERS = 8          # 并发数
DEFAULT_TIMEOUT = 30         # 请求超时 (秒)
DEFAULT_RETRIES = 3          # 重试次数
DEFAULT_RETRY_DELAY = 1.0    # 重试间隔 (秒)
DEFAULT_LIMIT = 100          # 每类爬取数量
DEFAULT_PAGE_SIZE = 50       # 每页数量（API 单次请求）

# 参数量级标签 (Size Categories)
SIZE_CATEGORY_PATTERNS = [
    (r"(?i)\b(\d+)b\b",                       1),  # "7B" → 7B parameters
    (r"(?i)\b(\d+(?:\.\d+)?)\s*billion\b",     1),  # "7 billion"
    (r"(?i)\b(\d+(?:\.\d+)?)\s*[bB]\s*param",  1),  # "7B params"
    (r"(?i)\b(\d+)m\b",                       0.001),  # "350M" → 0.35B
    (r"(?i)\b(\d+(?:\.\d+)?)\s*million\b",     0.001),  # "350 million" → 0.35B
    (r"(?i)\b(x{0,2}s)m?all\b",               None),  # "small" → no numeric
    (r"(?i)\b(x{0,2}s)m?all\b",               None),  # "xl" → no numeric
    (r"(?i)\b(tiny|mini|small|medium|base|large|x{0,2}l(?:arge)?|x{0,2}xl|xxl|gigantic|huge)\b", None),
]

# ArXiv 链接模式
ARXIV_PATTERNS = [
    # arxiv.org/abs/XXXX.XXXXX
    re.compile(r"arxiv\.org/abs/(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE),
    # arxiv.org/pdf/XXXX.XXXXX
    re.compile(r"arxiv\.org/pdf/(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE),
    # arxiv:XXXX.XXXXX
    re.compile(r"arxiv[:\s]+(\d{4}\.\d{4,5})", re.IGNORECASE),
    # arXiv ID in YAML metadata
    re.compile(r"(?:^|\n)\s*arxiv\s*:\s*[\"']?(\d{4}\.\d{4,5})[\"']?", re.IGNORECASE | re.MULTILINE),
]

# 支持的框架标签 (library tags)
KNOWN_LIBRARIES = {
    "transformers", "diffusers", "pytorch", "tensorflow", "jax", "flax",
    "keras", "onnx", "tflite", "safetensors", "gguf", "ggml", "mlx",
    "coreml", "paddlepaddle", "mindspore", "openvino", "tensorrt",
    "spacy", "sklearn", "fastai", "timm", "adapter-transformers",
    "sentence-transformers", "transformers.js", "rust", "candle",
    "peft", "lorax", "vllm", "text-generation-inference",
    "llama.cpp", "exllama", "exllamav2", "auto-gptq", "auto-awq",
}

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hf_scraper")


# ===================================================================
# 工具函数
# ===================================================================

def format_number(n: Optional[int]) -> str:
    """将整数格式化为人类可读的数字（如 1.2M, 3.4B）"""
    if n is None:
        return "N/A"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)


def parse_date(d: Optional[str]) -> str:
    """解析 ISO 日期字符串为统一格式"""
    if not d:
        return "N/A"
    try:
        dt = datetime.fromisoformat(d.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, AttributeError):
        return d[:19] if len(d) >= 19 else d


def extract_arxiv_ids(text: str) -> List[str]:
    """从文本中提取所有 ArXiv ID"""
    ids: Set[str] = set()
    for pattern in ARXIV_PATTERNS:
        for match in pattern.finditer(text):
            arxiv_id = match.group(1).rstrip("v1234567890")  # 去掉版本号
            ids.add(arxiv_id)
    return sorted(ids)


def classify_param_size(params_billions: Optional[float]) -> str:
    """根据参数量（单位：B）返回 Size Category"""
    if params_billions is None:
        return "Unknown"
    b = params_billions
    if b < 0.1:
        return "Tiny (<100M)"
    if b < 0.5:
        return "Small (100M–500M)"
    if b < 1.5:
        return "Base (500M–1.5B)"
    if b < 4:
        return "Medium (1.5B–4B)"
    if b < 10:
        return "Large (4B–10B)"
    if b < 30:
        return "XL (10B–30B)"
    if b < 70:
        return "XXL (30B–70B)"
    return "Giant (>70B)"


# ===================================================================
# HF-Mirror API 客户端
# ===================================================================

class HFMirrorClient:
    """Hugging Face Mirror API 客户端，支持重试与并发控制"""

    def __init__(
        self,
        base_url: str = HF_MIRROR_BASE,
        timeout: int = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "HF-Mirror-Scraper/1.0 (Research; Python)",
            "Accept": "application/json",
        })
        # 连接池配置
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=20,
            pool_maxsize=20,
            max_retries=0,  # 我们自己控制重试
        )
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _request(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Dict]:
        """发送 GET 请求，带自动重试"""
        url = urljoin(self.base_url, endpoint)
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(
                    url, params=params, timeout=self.timeout
                )
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 429:
                    # 限流 → 等比退避
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    logger.warning(f"Rate limited (429), waiting {wait:.1f}s...")
                    time.sleep(wait)
                elif resp.status_code >= 500:
                    logger.warning(
                        f"Server error {resp.status_code} on {url} "
                        f"(attempt {attempt}/{self.max_retries})"
                    )
                    time.sleep(self.retry_delay * attempt)
                elif resp.status_code == 404:
                    logger.debug(f"404 Not Found: {url}")
                    return None
                else:
                    logger.warning(
                        f"HTTP {resp.status_code} on {url} "
                        f"(attempt {attempt}/{self.max_retries})"
                    )
                    time.sleep(self.retry_delay)
            except requests.exceptions.Timeout:
                logger.warning(
                    f"Timeout on {url} (attempt {attempt}/{self.max_retries})"
                )
                time.sleep(self.retry_delay * attempt)
            except requests.exceptions.ConnectionError as e:
                logger.warning(
                    f"Connection error on {url}: {e} "
                    f"(attempt {attempt}/{self.max_retries})"
                )
                time.sleep(self.retry_delay * attempt)
            except requests.exceptions.RequestException as e:
                logger.error(f"Request error on {url}: {e}")
                time.sleep(self.retry_delay * attempt)
        logger.error(f"All {self.max_retries} attempts failed for {url}")
        return None

    # ---- 模型列表 ----

    def get_models_list(
        self,
        pipeline_tag: str,
        limit: int = DEFAULT_LIMIT,
        sort: str = "downloads",
        direction: int = -1,
    ) -> List[Dict]:
        """
        获取指定 pipeline_tag 的模型列表，按下载量降序。
        使用 /api/models 端点分页获取。
        """
        all_models: List[Dict] = []
        # Hugging Face Hub API 使用 skip/limit 分页
        # 每页最大约 100 条，我们分两次请求 (0..49, 50..99)
        pages = (limit + DEFAULT_PAGE_SIZE - 1) // DEFAULT_PAGE_SIZE

        for page in range(pages):
            skip = page * DEFAULT_PAGE_SIZE
            fetch_count = min(DEFAULT_PAGE_SIZE, limit - skip)
            params = {
                "pipeline_tag": pipeline_tag,
                "sort": sort,
                "direction": direction,
                "limit": fetch_count,
                "full": "true",       # 返回完整元数据
                "config": "true",     # 包含模型配置
            }
            # 注意：某些版本的 HF API 使用 skip，某些使用 start
            # 我们尝试 skip
            params["skip"] = skip

            logger.info(
                f"  Fetching {pipeline_tag}: offset={skip}, limit={fetch_count}"
            )
            data = self._request("/api/models", params=params)

            if data is None:
                logger.error(f"  Failed to fetch page {page} for {pipeline_tag}")
                continue

            # 响应可能是列表，也可能包裹在对象中
            if isinstance(data, list):
                models = data
            elif isinstance(data, dict):
                # 兼容不同的响应格式
                models = data.get("models") or data.get("data") or []
            else:
                logger.warning(f"  Unexpected response type: {type(data)}")
                continue

            if not models:
                logger.info(f"  No more models at offset {skip}, stopping.")
                break

            all_models.extend(models)
            logger.info(f"  Got {len(models)} models (total: {len(all_models)})")

            # 如果返回数量不足 fetch_count，说明已到底
            if len(models) < fetch_count:
                break

            # 礼貌延迟，避免被限流
            time.sleep(0.5)

        return all_models[:limit]

    # ---- 模型详情 (补充信息) ----

    def get_model_detail(self, repo_id: str) -> Optional[Dict]:
        """获取单个模型的完整详情"""
        return self._request(f"/api/models/{repo_id}")

    def get_model_readme(self, repo_id: str) -> Optional[str]:
        """获取模型 README.md 文本内容"""
        # 通过 raw 端点获取 README
        # HF API: /{repo_id}/raw/main/README.md
        url = urljoin(self.base_url, f"/{repo_id}/raw/main/README.md")
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.text
                elif resp.status_code == 404:
                    # 尝试 resolve/main 路径
                    url2 = urljoin(self.base_url, f"/{repo_id}/resolve/main/README.md")
                    resp2 = self.session.get(url2, timeout=self.timeout)
                    if resp2.status_code == 200:
                        return resp2.text
                    return None
                else:
                    time.sleep(self.retry_delay)
            except requests.exceptions.RequestException:
                time.sleep(self.retry_delay)
        return None

    def get_safetensors_index(self, repo_id: str) -> Optional[Dict]:
        """
        获取 model.safetensors.index.json，其中包含总参数量级信息。
        文件位置在 repo 的根目录下。
        """
        url = urljoin(
            self.base_url,
            f"/{repo_id}/raw/main/model.safetensors.index.json"
        )
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 404:
                    # 尝试 resolve 路径
                    url2 = urljoin(
                        self.base_url,
                        f"/{repo_id}/resolve/main/model.safetensors.index.json"
                    )
                    resp2 = self.session.get(url2, timeout=self.timeout)
                    if resp2.status_code == 200:
                        return resp2.json()
                    return None
                else:
                    time.sleep(self.retry_delay)
            except requests.exceptions.RequestException:
                time.sleep(self.retry_delay)
        return None

    def get_config_json(self, repo_id: str) -> Optional[Dict]:
        """获取 config.json（模型架构配置）"""
        url = urljoin(self.base_url, f"/{repo_id}/raw/main/config.json")
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 404:
                    url2 = urljoin(self.base_url, f"/{repo_id}/resolve/main/config.json")
                    resp2 = self.session.get(url2, timeout=self.timeout)
                    if resp2.status_code == 200:
                        return resp2.json()
                    return None
                else:
                    time.sleep(self.retry_delay)
            except requests.exceptions.RequestException:
                time.sleep(self.retry_delay)
        return None


# ===================================================================
# 数据提取函数
# ===================================================================

def extract_param_size_billions(model: Dict, config: Optional[Dict]) -> Optional[float]:
    """
    从模型数据中提取参数量（单位：十亿 / Billions）。

    提取优先级：
      1. safetensors.index.json 的 metadata.total_size
      2. API 响应中的 safetensors 字段
      3. config.json 中的 num_parameters / n_params 等
      4. 模型名称/Tags 中的参数量提示（如 "7B"）
    """
    # ---- 方法 1: API 响应中的 safetensors 字段 ----
    safetensors = model.get("safetensors")
    if isinstance(safetensors, dict):
        params = safetensors.get("parameters")
        if isinstance(params, dict) and params:
            total = sum(v for v in params.values() if isinstance(v, (int, float)))
            if total > 0:
                return total / 1_000_000_000
        # 某些版本使用 total 字段
        total = safetensors.get("total")
        if isinstance(total, (int, float)) and total > 0:
            return total / 1_000_000_000

    # ---- 方法 2: 从 siblings 中解析 model.safetensors.index.json ----
    siblings = model.get("siblings") or []
    for sib in siblings:
        fname = sib.get("rfilename", "")
        if fname.endswith(".safetensors.index.json"):
            # siblings 中可能记录了文件大小等
            pass

    # ---- 方法 3: config.json ----
    if config:
        for key in (
            "num_parameters", "n_params", "num_params",
            "total_params", "model_size",
        ):
            val = config.get(key)
            if isinstance(val, (int, float)) and val > 0:
                if val < 1_000_000:  # 可能以百万为单位
                    return val / 1000
                return val / 1_000_000_000

        # 从隐藏层维度估算 (粗略)
        hidden_size = config.get("hidden_size") or config.get("d_model") or 0
        num_layers = (
            config.get("num_hidden_layers")
            or config.get("n_layers")
            or config.get("num_layers")
            or config.get("n_layer")
            or 0
        )
        if hidden_size > 0 and num_layers > 0:
            # 粗略估算: params ≈ 12 * n_layers * hidden_size^2
            estimated = 12 * num_layers * (hidden_size ** 2)
            return estimated / 1_000_000_000

    # ---- 方法 4: 从模型名称和 Tags 中解析 ----
    name_text = model.get("id", "") + " " + model.get("modelId", "")
    tags = model.get("tags") or []

    # 构建搜索文本
    search_text = name_text + " " + " ".join(tags)

    # 匹配 "7B", "13B", "70B" 等
    m = re.search(r"(?i)\b(\d+(?:\.\d+)?)\s*[bB]\b", search_text)
    if m:
        return float(m.group(1))

    # 匹配 "350M", "1.5M" 等
    m = re.search(r"(?i)\b(\d+(?:\.\d+)?)\s*[mM]\b", search_text)
    if m:
        return float(m.group(1)) / 1000

    # 匹配 "7 billion", "70 billion"
    m = re.search(r"(?i)\b(\d+(?:\.\d+)?)\s*billion\b", search_text)
    if m:
        return float(m.group(1))

    # 匹配 "350 million"
    m = re.search(r"(?i)\b(\d+(?:\.\d+)?)\s*million\b", search_text)
    if m:
        return float(m.group(1)) / 1000

    return None


def extract_license_info(model: Dict) -> Tuple[str, str]:
    """
    提取开源协议信息。
    返回 (license_id, license_name_or_url)
    """
    card_data = model.get("cardData") or {}

    # 直接从 cardData 获取
    license_id = card_data.get("license") or ""
    license_name = card_data.get("license_name") or ""
    license_link = card_data.get("license_link") or ""

    # 从 tags 中查找协议
    if not license_id:
        tags = model.get("tags") or []
        known_licenses = {
            "mit", "apache-2.0", "apache 2.0", "gpl-3.0", "gpl",
            "bsd", "cc-by-4.0", "cc-by-nc-4.0", "cc-by-sa-4.0",
            "cc0-1.0", "mpl-2.0", "agpl-3.0", "wtfpl",
            "openrail", "bigcode-openrail-m", "bigscience-openrail-m",
            "llama2", "llama3", "llama3.1", "llama3.2",
            "gemma", "falcon-license", "mistral",
        }
        for tag in tags:
            tag_lower = tag.lower().replace(" ", "-").replace("_", "-")
            if tag_lower in known_licenses:
                license_id = tag
                break

    # 构建完整的协议字符串
    if license_name and license_link:
        full_license = f"{license_name} ({license_link})"
    elif license_name:
        full_license = license_name
    elif license_id:
        full_license = license_id
    else:
        full_license = "Not specified"

    return (license_id or "Not specified", full_license)


def extract_frameworks(model: Dict) -> List[str]:
    """从模型数据中提取支持的框架"""
    frameworks: Set[str] = set()

    # 1. library_name
    lib = model.get("library_name") or model.get("libraryName")
    if lib:
        frameworks.add(lib.lower())

    # 2. 从 tags 中匹配已知框架
    tags = [t.lower().replace(" ", "-") for t in (model.get("tags") or [])]
    for tag in tags:
        if tag in KNOWN_LIBRARIES:
            frameworks.add(tag)

    # 3. 从 cardData 的 library_name
    card_data = model.get("cardData") or {}
    cd_lib = card_data.get("library_name")
    if cd_lib:
        frameworks.add(cd_lib.lower())

    # 4. 从 siblings 中的文件推断
    siblings = model.get("siblings") or []
    has_safetensors = False
    has_pytorch_bin = False
    has_gguf = False
    has_onnx = False
    has_tflite = False
    has_coreml = False
    has_mlx = False

    for sib in siblings:
        fname = sib.get("rfilename", "").lower()
        if fname.endswith(".safetensors"):
            has_safetensors = True
        if fname.endswith(".bin") or fname.endswith(".pt"):
            has_pytorch_bin = True
        if fname.endswith(".gguf"):
            has_gguf = True
        if fname.endswith(".onnx"):
            has_onnx = True
        if fname.endswith(".tflite"):
            has_tflite = True
        if fname.endswith(".mlmodel") or fname.endswith(".mlpackage"):
            has_coreml = True
        if "_mlx" in fname or fname.endswith(".npz"):
            has_mlx = True

    if has_safetensors:
        frameworks.add("safetensors")
    if has_pytorch_bin:
        frameworks.add("pytorch")
    if has_gguf:
        frameworks.add("gguf")
    if has_onnx:
        frameworks.add("onnx")
    if has_tflite:
        frameworks.add("tflite")
    if has_coreml:
        frameworks.add("coreml")

    return sorted(frameworks)


def extract_paper_info(
    model: Dict, readme: Optional[str], card_data: Dict
) -> Tuple[str, str]:
    """
    提取关联学术论文信息。
    返回 (arxiv_ids_str, paper_links_str)
    """
    arxiv_ids: Set[str] = set()
    paper_links: Set[str] = set()

    # ---- 1. 从 cardData 中提取 ----
    # 常见的 ArXiv 字段名
    for key in ("arxiv", "arXiv", "arxiv_id", "paper", "paper_id", "arxiv_paper"):
        val = card_data.get(key)
        if isinstance(val, str) and val.strip():
            # 提取 ArXiv ID
            m = re.search(r"(\d{4}\.\d{4,5})", val)
            if m:
                arxiv_ids.add(m.group(1))
            elif val.startswith("http"):
                paper_links.add(val)

    # 检查 paper 字段 (可能为 URL)
    paper_url = card_data.get("paper") or card_data.get("paper_url")
    if isinstance(paper_url, str) and paper_url.startswith("http"):
        paper_links.add(paper_url)

    # ---- 2. 从模型 tags 中提取 ----
    tags = model.get("tags") or []
    for tag in tags:
        if "arxiv:" in tag.lower():
            m = re.search(r"(\d{4}\.\d{4,5})", tag)
            if m:
                arxiv_ids.add(m.group(1))

    # ---- 3. 从 README 文本中提取 ----
    if readme:
        found_ids = extract_arxiv_ids(readme)
        arxiv_ids.update(found_ids)

        # 从 README 中提取其他 Paper 链接
        # 匹配常见的论文托管链接
        paper_url_patterns = [
            r"https?://(?:openaccess\.thecvf\.com|proceedings\.neurips\.cc|proceedings\.mlr\.press|dl\.acm\.org|link\.springer\.com|www\.aclanthology\.org|openreview\.net)/[^\s)\]]+",
            r"https?://doi\.org/[^\s)\]]+",
        ]
        for pat in paper_url_patterns:
            for m in re.finditer(pat, readme):
                paper_links.add(m.group(0))

    # ---- 4. 格式化输出 ----
    arxiv_str = ", ".join(sorted(arxiv_ids)) if arxiv_ids else ""
    paper_str = ", ".join(sorted(paper_links)[:5]) if paper_links else ""

    return (arxiv_str, paper_str)


def extract_all_fields(
    client: HFMirrorClient,
    model: Dict,
    fetch_detail: bool = True,
) -> OrderedDict:
    """
    从单个模型数据中提取所有目标字段。
    返回有序字典。
    """
    repo_id = model.get("id") or model.get("modelId") or ""

    # ---- 基本信息 ----
    author = model.get("author") or (repo_id.split("/")[0] if "/" in repo_id else "")
    model_name = repo_id.split("/")[-1] if "/" in repo_id else repo_id
    downloads = model.get("downloads") or 0
    likes = model.get("likes") or 0
    last_modified = parse_date(model.get("lastModified") or model.get("last_modified"))
    pipeline_tag = model.get("pipeline_tag") or model.get("pipelineTag") or ""
    tags = model.get("tags") or []

    # ---- 补充数据（按需获取）----
    config: Optional[Dict] = None
    readme: Optional[str] = None

    if fetch_detail:
        # 尝试获取 config.json
        config = client.get_config_json(repo_id)

    # ---- 参数量 ----
    params_b = extract_param_size_billions(model, config)
    param_size_str = f"{params_b:.2f}B" if params_b is not None else "Unknown"
    size_category = classify_param_size(params_b)

    # ---- 框架 ----
    frameworks = extract_frameworks(model)
    frameworks_str = ", ".join(frameworks) if frameworks else "Not specified"

    # ---- 协议 ----
    license_id, license_full = extract_license_info(model)

    # ---- 论文 ----
    card_data = model.get("cardData") or {}
    if fetch_detail:
        readme = client.get_model_readme(repo_id)
    arxiv_ids_str, paper_links_str = extract_paper_info(model, readme, card_data)

    # ---- 构建 ArXiv URL ----
    arxiv_urls = []
    for aid in arxiv_ids_str.split(", "):
        if aid.strip():
            arxiv_urls.append(f"https://arxiv.org/abs/{aid.strip()}")
    arxiv_full_str = ", ".join(arxiv_urls)

    # ---- 其他元数据 ----
    gated = "Yes" if model.get("gated") else "No"
    private = "Yes" if model.get("private") else "No"
    sha = (model.get("sha") or model.get("_id") or "")[:12]

    return OrderedDict([
        # 核心标识
        ("排名分类", CATEGORIES.get(pipeline_tag, {}).get("name_cn", pipeline_tag)),
        ("Pipeline Tag", pipeline_tag),
        ("模型 ID", repo_id),
        ("模型名称", model_name),
        ("作者/组织", author),

        # 核心指标
        ("累计下载量", downloads),
        ("下载量(可读)", format_number(downloads)),
        ("社区点赞数", likes),
        ("点赞数(可读)", format_number(likes)),

        # 参数信息
        ("参数量(B)", param_size_str),
        ("参数规模分类", size_category),

        # 时间
        ("最后更新时间", last_modified),
        ("最后更新(时间戳)", model.get("lastModified") or ""),

        # 技术栈
        ("支持框架", frameworks_str),
        ("Library Name", model.get("library_name") or model.get("libraryName") or ""),

        # 协议
        ("开源协议", license_full),
        ("协议ID", license_id),

        # 论文
        ("ArXiv ID", arxiv_ids_str if arxiv_ids_str else "无"),
        ("ArXiv 链接", arxiv_full_str if arxiv_full_str else "无"),
        ("其他 Paper 链接", paper_links_str if paper_links_str else "无"),

        # 其他
        ("Tags", ", ".join(tags) if tags else ""),
        ("门控访问", gated),
        ("私有模型", private),
        ("SHA", sha),
        ("模型页面", f"{client.base_url}/{repo_id}"),
    ])


# ===================================================================
# 主爬取流程
# ===================================================================

def scrape_category(
    client: HFMirrorClient,
    pipeline_tag: str,
    category_info: Dict[str, str],
    limit: int = DEFAULT_LIMIT,
    workers: int = DEFAULT_WORKERS,
    fetch_detail: bool = True,
) -> List[OrderedDict]:
    """
    爬取单个技术方向的数据。

    步骤：
      1. 获取该分类下载量 top N 的模型列表
      2. 并发获取每个模型的 README / config 等补充数据
      3. 提取所有目标字段
    """
    name_cn = category_info["name_cn"]
    name_en = category_info["name_en"]
    logger.info(f"\n{'='*60}")
    logger.info(f"开始爬取: {name_cn} ({name_en})")
    logger.info(f"Pipeline Tag: {pipeline_tag}")
    logger.info(f"目标数量: Top {limit}")
    logger.info(f"{'='*60}")

    # ---- Step 1: 获取模型列表 ----
    logger.info(f"[{name_cn}] Step 1/2: 获取模型列表...")
    models = client.get_models_list(pipeline_tag=pipeline_tag, limit=limit)
    logger.info(f"[{name_cn}]   获取到 {len(models)} 个模型")

    if not models:
        logger.warning(f"[{name_cn}] 未获取到任何模型数据！")
        return []

    # ---- Step 2: 并发提取详细字段 ----
    logger.info(
        f"[{name_cn}] Step 2/2: 并发提取详细信息 "
        f"(workers={workers}, fetch_detail={fetch_detail})..."
    )

    results: List[Optional[OrderedDict]] = [None] * len(models)

    def process_one(idx: int, model: Dict) -> Tuple[int, Optional[OrderedDict]]:
        """处理单个模型"""
        try:
            data = extract_all_fields(client, model, fetch_detail=fetch_detail)
            return (idx, data)
        except Exception as e:
            logger.error(f"  Error processing {model.get('id', '?')}: {e}")
            return (idx, None)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_one, i, model): i
            for i, model in enumerate(models)
        }
        iterator = tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"  {name_cn}",
            unit="model",
            disable=not HAS_TQDM,
        )
        for future in iterator:
            idx, data = future.result()
            results[idx] = data

    # 过滤掉失败的
    valid_results = [r for r in results if r is not None]
    logger.info(
        f"[{name_cn}] 完成: {len(valid_results)}/{len(models)} 个模型数据提取成功"
    )
    return valid_results


def scrape_all(
    base_url: str = HF_MIRROR_BASE,
    categories: Optional[List[str]] = None,
    limit: int = DEFAULT_LIMIT,
    workers: int = DEFAULT_WORKERS,
    fetch_detail: bool = True,
) -> Dict[str, List[OrderedDict]]:
    """爬取所有指定分类的数据"""
    if categories is None:
        categories = list(CATEGORIES.keys())

    client = HFMirrorClient(base_url=base_url)

    all_data: Dict[str, List[OrderedDict]] = {}
    total_models = 0

    for cat_key in categories:
        cat_info = CATEGORIES.get(cat_key)
        if cat_info is None:
            logger.warning(f"未知分类: {cat_key}，跳过")
            continue

        try:
            data = scrape_category(
                client=client,
                pipeline_tag=cat_info["pipeline_tag"],
                category_info=cat_info,
                limit=limit,
                workers=workers,
                fetch_detail=fetch_detail,
            )
            all_data[cat_key] = data
            total_models += len(data)
        except KeyboardInterrupt:
            logger.warning(f"用户中断了 {cat_key} 的爬取")
            all_data[cat_key] = []
            break
        except Exception as e:
            logger.error(f"爬取 {cat_key} 时出错: {e}", exc_info=True)
            all_data[cat_key] = []

    logger.info(f"\n{'='*60}")
    logger.info(f"全部爬取完成！共获取 {total_models} 个模型的数据")
    logger.info(f"{'='*60}")
    return all_data


# ===================================================================
# 导出函数
# ===================================================================

def export_to_csv(
    data: Dict[str, List[OrderedDict]],
    output_dir: str = ".",
    filename_prefix: str = "hf_mirror_models",
) -> Dict[str, str]:
    """
    导出数据为 CSV 文件。
    每个分类一个 CSV，再加一个汇总 CSV。
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    files: Dict[str, str] = {}

    # 收集所有字段名
    all_fieldnames: List[str] = []
    for cat_data in data.values():
        for record in cat_data:
            for key in record.keys():
                if key not in all_fieldnames:
                    all_fieldnames.append(key)

    # 按分类导出
    for cat_key, cat_data in data.items():
        cat_info = CATEGORIES.get(cat_key, {"name_cn": cat_key})
        filename = f"{filename_prefix}_{cat_key}_{timestamp}.csv"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            if cat_data:
                writer = csv.DictWriter(f, fieldnames=list(cat_data[0].keys()))
                writer.writeheader()
                writer.writerows(cat_data)
            else:
                f.write("(无数据)\n")

        files[cat_key] = filepath
        logger.info(f"  CSV 已保存: {filepath} ({len(cat_data)} 条)")

    # 汇总 CSV
    all_records = []
    for cat_data in data.values():
        all_records.extend(cat_data)
    if all_records:
        summary_file = f"{filename_prefix}_all_{timestamp}.csv"
        summary_path = os.path.join(output_dir, summary_file)
        with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
            writer.writeheader()
            writer.writerows(all_records)
        files["all"] = summary_path
        logger.info(f"  CSV 汇总: {summary_path} ({len(all_records)} 条)")

    return files


def export_to_json(
    data: Dict[str, List[OrderedDict]],
    output_dir: str = ".",
    filename_prefix: str = "hf_mirror_models",
) -> str:
    """导出数据为 JSON 文件"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)

    # 将 OrderedDict 转为普通 dict
    serializable = {
        cat_key: [dict(record) for record in records]
        for cat_key, records in data.items()
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(
            serializable,
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    logger.info(f"  JSON 已保存: {filepath}")
    return filepath


def print_summary(data: Dict[str, List[OrderedDict]]):
    """打印数据摘要"""
    print("\n" + "=" * 80)
    print("  爬取结果摘要")
    print("=" * 80)

    total_models = 0
    total_downloads = 0
    total_likes = 0

    for cat_key, cat_data in data.items():
        cat_info = CATEGORIES.get(cat_key, {"name_cn": cat_key})
        name = cat_info["name_cn"]
        n = len(cat_data)
        if n == 0:
            print(f"\n  📂 {name} ({cat_key}): 无数据")
            continue

        # 统计信息
        downloads = [r.get("累计下载量", 0) or 0 for r in cat_data]
        likes = [r.get("社区点赞数", 0) or 0 for r in cat_data]
        sum_dl = sum(downloads)
        sum_lk = sum(likes)
        total_models += n
        total_downloads += sum_dl
        total_likes += sum_lk

        # Top 5
        top5 = sorted(cat_data, key=lambda r: r.get("累计下载量", 0) or 0, reverse=True)[:5]

        print(f"\n  📂 {name} ({cat_key}): {n} 个模型")
        print(f"     ├─ 总下载量: {format_number(sum_dl)}")
        print(f"     ├─ 总点赞数: {format_number(sum_lk)}")
        print(f"     ├─ 平均下载量: {format_number(sum_dl // n) if n else 0}")
        print(f"     └─ Top 5:")

        for i, m in enumerate(top5, 1):
            mid = m.get("模型 ID", "?")
            dl = format_number(m.get("累计下载量", 0))
            lk = format_number(m.get("社区点赞数", 0))
            ps = m.get("参数量(B)", "?")
            print(f"        {i}. {mid}")
            print(f"           下载: {dl}  |  点赞: {lk}  |  参数: {ps}")

    print(f"\n  {'='*60}")
    print(f"  总计: {total_models} 个模型")
    print(f"  总下载量: {format_number(total_downloads)}")
    print(f"  总点赞数: {format_number(total_likes)}")
    print(f"  {'='*60}")


# ===================================================================
# CLI 入口
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="HF-Mirror 模型数据爬取工具 — 爬取 Hugging Face 镜像站模型排行榜数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python hf_mirror_scraper.py
  python hf_mirror_scraper.py --categories text-generation
  python hf_mirror_scraper.py --categories text-generation,text-to-image
  python hf_mirror_scraper.py --limit 50 --workers 10
  python hf_mirror_scraper.py --base-url https://hf-mirror.com
  python hf_mirror_scraper.py --no-detail          # 不获取 README/config（更快）
  python hf_mirror_scraper.py --output ./results   # 自定义输出目录
        """,
    )
    parser.add_argument(
        "--categories", type=str, default="all",
        help="要爬取的分类，逗号分隔。可选: text-generation, image-classification, "
             "text-to-image, all (默认: all)",
    )
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT,
        help=f"每个分类爬取的模型数量 (默认: {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"并发线程数 (默认: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--base-url", type=str, default=HF_MIRROR_BASE,
        help=f"HF API 基础 URL (默认: {HF_MIRROR_BASE})",
    )
    parser.add_argument(
        "--output", type=str, default=".",
        help="输出目录 (默认: 当前目录)",
    )
    parser.add_argument(
        "--no-detail", action="store_true",
        help="跳过获取 README 和 config.json（加速爬取，但论文信息和参数量可能不完整）",
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT,
        help=f"HTTP 请求超时秒数 (默认: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--format", type=str, default="csv,json", choices=["csv", "json", "csv,json"],
        help="输出格式 (默认: csv,json)",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="减少日志输出",
    )

    args = parser.parse_args()

    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)

    # 解析分类
    if args.categories == "all":
        selected = list(CATEGORIES.keys())
    else:
        selected = [c.strip() for c in args.categories.split(",")]
        invalid = [c for c in selected if c not in CATEGORIES]
        if invalid:
            logger.error(f"无效分类: {invalid}")
            logger.error(f"可选: {list(CATEGORIES.keys())}")
            sys.exit(1)

    logger.info("=" * 60)
    logger.info("  HF-Mirror 模型数据爬取工具")
    logger.info("=" * 60)
    logger.info(f"  目标站点: {args.base_url}")
    logger.info(f"  分类: {', '.join(selected)}")
    logger.info(f"  每类数量: {args.limit}")
    logger.info(f"  并发数: {args.workers}")
    logger.info(f"  获取详情: {not args.no_detail}")
    logger.info(f"  输出目录: {args.output}")
    logger.info(f"  输出格式: {args.format}")
    logger.info("=" * 60)

    # 执行爬取
    start_time = time.time()
    data = scrape_all(
        base_url=args.base_url,
        categories=selected,
        limit=args.limit,
        workers=args.workers,
        fetch_detail=not args.no_detail,
    )
    elapsed = time.time() - start_time

    # 导出
    files_created = []
    if "csv" in args.format:
        csv_files = export_to_csv(data, output_dir=args.output)
        files_created.extend(csv_files.values())
    if "json" in args.format:
        json_file = export_to_json(data, output_dir=args.output)
        files_created.append(json_file)

    # 摘要
    print_summary(data)

    print(f"\n⏱ 总耗时: {elapsed:.1f} 秒")
    print(f"📁 输出文件 ({len(files_created)} 个):")
    for f in files_created:
        print(f"   → {f}")
    print("\n✅ 完成！")


if __name__ == "__main__":
    main()
