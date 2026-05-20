import jieba
from collections import defaultdict
from llama_index.core import QueryBundle
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from hfkit.ingest import load_index, load_seed_docs
from hfkit.rerank import rerank_with_siliconflow
from hfkit.rewrite import rewrite_queries
from hfkit.filters import post_filter_by_metadata
from hfkit.config import BM25_TOP_K, DENSE_TOP_K, FUSION_TOP_K, FINAL_TOP_K

# 中文分词器：BM25 默认是英文 split，对中文几乎没用
def chinese_tokenizer(text: str):
    return [tok for tok in jieba.lcut(text) if tok.strip()]

_retriever_cache = {}

def build_hybrid_retriever():
    """构建 BM25 + Dense 融合检索器"""
    if "hybrid" in _retriever_cache:
        return _retriever_cache["hybrid"]

    index = load_index()
    docs = load_seed_docs()

    # Dense 检索（向量）
    dense_retriever = index.as_retriever(similarity_top_k=DENSE_TOP_K)

    # BM25 检索（关键词 + jieba 中文分词）
    # 注意：BM25 需要 nodes，不是 Document
    nodes = list(index.docstore.docs.values())
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=BM25_TOP_K,
        tokenizer=chinese_tokenizer,
    )

    # RRF 融合（Reciprocal Rank Fusion）
    hybrid = QueryFusionRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        similarity_top_k=FUSION_TOP_K,
        mode="reciprocal_rerank",        # 这就是 RRF
        num_queries=1,                   # 设 >1 会触发 query 改写，先关掉
        use_async=False,
        verbose=False,
    )
    _retriever_cache["hybrid"] = hybrid
    return hybrid

def _rrf_merge(node_lists, k: int = 60, top_n: int = 20):
    """对多个 retrieve 结果做 RRF 融合。"""
    scores = defaultdict(float)
    node_map = {}
    for nodes in node_lists:
        for rank, n in enumerate(nodes):
            nid = n.node.node_id
            scores[nid] += 1.0 / (k + rank + 1)
            node_map[nid] = n
    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    merged = []
    for nid in sorted_ids[:top_n]:
        node = node_map[nid]
        node.score = scores[nid]
        merged.append(node)
    return merged

def retrieve(
    question: str,
    top_k: int = FINAL_TOP_K,
    use_rerank: bool = True,
    use_rewrite: bool = False,
    n_variants: int = 2,
    filters: dict = None,  # {"authorities": [...], "source_types": [...], "year_min": int, "year_max": int}
):
    hybrid = build_hybrid_retriever()

    if use_rewrite:
        queries = rewrite_queries(question, n_variants=n_variants)
    else:
        queries = [question]

    if len(queries) == 1:
        fused_nodes = hybrid.retrieve(QueryBundle(queries[0]))
    else:
        all_results = []
        for q in queries:
            all_results.append(hybrid.retrieve(QueryBundle(q)))
        fused_nodes = _rrf_merge(all_results, k=60, top_n=FUSION_TOP_K)

    # 元数据过滤（在 Rerank 之前，让 Rerank 只在合规候选中精排）
    if filters:
        fused_nodes = post_filter_by_metadata(
            fused_nodes,
            authorities=filters.get("authorities"),
            source_types=filters.get("source_types"),
            year_min=filters.get("year_min"),
            year_max=filters.get("year_max"),
        )

    if use_rerank and fused_nodes:
        reranked = rerank_with_siliconflow(question, fused_nodes, top_k=top_k)
        return reranked, fused_nodes, queries

    return fused_nodes[:top_k], [], queries

def format_context(nodes) -> str:
    blocks = []
    for i, n in enumerate(nodes):
        meta = n.node.metadata
        doc_id = meta.get("doc_id", f"doc_{i:03d}")
        chunk_id = f"c{i}"
        title = meta.get("title", "")
        authority = meta.get("authority", "")
        score = f"{n.score:.3f}" if n.score is not None else "-"
        blocks.append(
            f"[{doc_id}:{chunk_id}] (authority={authority}, score={score}) {title}\n{n.node.text}"
        )
    return "\n\n---\n\n".join(blocks)