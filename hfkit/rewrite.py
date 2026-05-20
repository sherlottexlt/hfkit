"""Multi-Query Rewrite: 把单个 query 改写为多个语义等价/互补变体。"""
import json
from typing import List
from llama_index.core.llms import ChatMessage
from llama_index.llms.openai_like import OpenAILike
from hfkit.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from hfkit.prompts import REWRITE_PROMPT

_llm_cache = {}

def _get_rewrite_llm():
    if "llm" not in _llm_cache:
        _llm_cache["llm"] = OpenAILike(
            model=DEEPSEEK_MODEL,
            api_key=DEEPSEEK_API_KEY,
            api_base=DEEPSEEK_BASE_URL,
            is_chat_model=True,
            temperature=0.3,
            max_tokens=300,
        )
    return _llm_cache["llm"]

def rewrite_queries(question: str, n_variants: int = 2) -> List[str]:
    """
    返回 [原 query, 变体1, 变体2, ...]，共 n_variants + 1 个 query。
    失败时降级为只返回原 query。
    """
    if n_variants <= 0:
        return [question]
    try:
        llm = _get_rewrite_llm()
        prompt = REWRITE_PROMPT.format(question=question, n=n_variants)
        resp = llm.chat([ChatMessage(role="user", content=prompt)])
        raw = resp.message.content.strip()
        # 提取 JSON 数组
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end == 0:
            return [question]
        variants = json.loads(raw[start:end])
        variants = [v.strip() for v in variants if isinstance(v, str) and v.strip()]
        return [question] + variants[:n_variants]
    except Exception as e:
        print(f"[rewrite] fallback to original: {e}")
        return [question]