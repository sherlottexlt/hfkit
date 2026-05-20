import os
from dotenv import load_dotenv

load_dotenv()

# 兼容 Streamlit Cloud：把 secrets 合并到 os.environ
try:
    import streamlit as st
    if hasattr(st, "secrets") and len(st.secrets) > 0:
        for k, v in st.secrets.items():
            os.environ.setdefault(k, str(v))
except (ImportError, Exception):
    pass

if not os.getenv("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.siliconflow.cn/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V4-Flash")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")

SEED_DIR = "data/seed"
INDEX_DIR = "data/index"

# 在原文件末尾追加
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# 检索参数
BM25_TOP_K = 20
DENSE_TOP_K = 20
FUSION_TOP_K = 20
FINAL_TOP_K = 4

# Embedding provider: "ollama"（本地）或 "siliconflow"（云端）
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama")
SILICONFLOW_EMBED_MODEL = os.getenv("SILICONFLOW_EMBED_MODEL", "BAAI/bge-m3")