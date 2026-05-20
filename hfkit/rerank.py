import requests
from typing import List
from llama_index.core.schema import NodeWithScore
from hfkit.config import SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL, RERANK_MODEL


def rerank_with_siliconflow(query: str, nodes: List[NodeWithScore], top_k: int = 4) -> List[NodeWithScore]:
    if not nodes:
        return []
    docs = [n.node.text for n in nodes]
    resp = requests.post(
        f"{SILICONFLOW_BASE_URL}/rerank",
        headers={"Authorization": f"Bearer {SILICONFLOW_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": RERANK_MODEL,
            "query": query,
            "documents": docs,
            "top_n": top_k,
            "return_documents": False,
        },
        timeout=30,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    reranked = []
    for r in results:
        idx = r["index"]
        node = nodes[idx]
        node.score = float(r["relevance_score"])
        reranked.append(node)
    return reranked
