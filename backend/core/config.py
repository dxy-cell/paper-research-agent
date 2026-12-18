"""项目全局路径与阿里云百炼配置管理。"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 基于当前文件位置定位 backend 目录，避免因工作目录不同导致路径出错
BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BACKEND_DIR / ".env"
DATA_DIR = BACKEND_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = DATA_DIR / "chroma_db"
CATEGORIES_PATH = DATA_DIR / "paper_categories.json"

# 自动加载 backend/.env 中的环境变量
load_dotenv(ENV_PATH)

# 让国内阿里云百炼接口直连，绕过本地系统代理（如 127.0.0.1:7897）避免 SSL 握手异常；
# 同时保留系统代理配置，方便后续第 4 步访问 arxiv.org 等海外文献站
_NO_PROXY_HOSTS = ["dashscope.aliyuncs.com", ".aliyuncs.com", "127.0.0.1", "localhost"]
_existing_no_proxy = [
    h.strip() for h in os.environ.get("NO_PROXY", os.environ.get("no_proxy", "")).split(",") if h.strip()
]
_merged_no_proxy = ",".join(dict.fromkeys([*_existing_no_proxy, *_NO_PROXY_HOSTS]))
os.environ["NO_PROXY"] = _merged_no_proxy
os.environ["no_proxy"] = _merged_no_proxy

# 确保数据目录存在
PDF_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# 阿里云百炼配置
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
).strip()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.8-flash").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3").strip()
VL_MODEL = os.getenv("VL_MODEL", "qwen3-vl-plus").strip()
ZOTERO_LOCAL_URL = os.getenv("ZOTERO_LOCAL_URL", "http://127.0.0.1:23119").strip().rstrip("/")

_PLACEHOLDER_KEY = "sk-your-dashscope-api-key-here"


def check_api_key() -> str:
    """检查是否已配置有效的阿里云百炼 API Key，未配置时给出清晰的中文提示。"""
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key or key == _PLACEHOLDER_KEY:
        raise ValueError(
            f"尚未配置有效的阿里云百炼 API Key！\n"
            f"请打开 {ENV_PATH}，将 DASHSCOPE_API_KEY 替换为你在百炼控制台申请的 sk-xxx 密钥后保存重试。"
        )
    return key
