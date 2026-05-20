"""解析 LLM 回答中的 [doc_id:chunk_id] 引用，关联回源 chunk。"""
import re
from typing import Dict, List, Set

CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9_-]+):c(\d+)]")


def extract_cited_doc_ids(answer: str) -> Set[str]:
    """从 answer 中提取所有被引用的 doc_id 集合。"""
    return set(m.group(1) for m in CITATION_PATTERN.finditer(answer))


def extract_citation_pairs(answer: str) -> List[Dict[str, str]]:
    """返回 [{doc_id, chunk_idx}] 列表，保留顺序。"""
    return [
        {"doc_id": m.group(1), "chunk_idx": m.group(2)}
        for m in CITATION_PATTERN.finditer(answer)
    ]


def mark_cited_sources(sources: List[dict], cited_doc_ids: Set[str]) -> List[dict]:
    """给 sources 增加 is_cited 字段。"""
    for s in sources:
        s["is_cited"] = s.get("doc_id") in cited_doc_ids
    return sources