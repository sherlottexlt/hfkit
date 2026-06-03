"""HFKit FastAPI 检索服务。

生产配置：BM25 + Dense + Reranker ON、Multi-Query OFF。
启动：uvicorn server:app --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List, Optional

from hfkit.retrieve import retrieve
from hfkit.config import FINAL_TOP_K

app = FastAPI(title="HFKit RAG API", version="1.0.0")


class RetrieveRequest(BaseModel):
    query: str = Field(..., description="检索查询")
    top_k: int = Field(default=5, ge=1, le=20, description="返回结果数")
    filters: Optional[dict] = Field(default=None, description="元数据过滤")


class ChunkResult(BaseModel):
    chunk_id: str
    text: str
    source: str
    confidence_tier: str  # "high" | "medium" | "low"


class RetrieveResponse(BaseModel):
    results: List[ChunkResult]
    query: str


def _score_to_tier(score: float) -> str:
    if score >= 0.8:
        return "high"
    elif score >= 0.5:
        return "medium"
    return "low"


@app.post("/retrieve", response_model=RetrieveResponse)
def api_retrieve(req: RetrieveRequest):
    """检索端点：混合检索 + Reranker，Multi-Query 关闭。"""
    top_k = req.top_k if req.top_k else FINAL_TOP_K

    # 生产配置：Reranker ON, Multi-Query OFF
    nodes, _fused, _queries = retrieve(
        question=req.query,
        top_k=top_k,
        use_rerank=True,
        use_rewrite=False,
        filters=req.filters,
    )

    results: List[ChunkResult] = []
    for i, n in enumerate(nodes):
        meta = n.node.metadata
        doc_id = meta.get("doc_id", f"doc_{i:03d}")
        score = float(n.score) if n.score is not None else 0.0
        results.append(ChunkResult(
            chunk_id=f"{doc_id}:c{i}",
            text=n.node.text,
            source=meta.get("title", meta.get("source", f"doc_{i:03d}")),
            confidence_tier=_score_to_tier(score),
        ))

    return RetrieveResponse(results=results, query=req.query)


@app.get("/health")
def health():
    return {"status": "ok"}