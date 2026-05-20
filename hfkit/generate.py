from llama_index.core.llms import ChatMessage
from llama_index.llms.openai_like import OpenAILike
from hfkit.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, FINAL_TOP_K
from hfkit.prompts import SYSTEM_PROMPT, USER_TEMPLATE
from hfkit.retrieve import retrieve, format_context

def get_llm():
    return OpenAILike(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        api_base=DEEPSEEK_BASE_URL,
        is_chat_model=True,
        temperature=0.2,
        max_tokens=1024,
    )

def answer(
    question: str,
    use_rerank: bool = True,
    use_rewrite: bool = False,
    mode: str = "qa",
    evidence_required: bool = True,
    filters: dict = None,
):
    nodes, fused_raw, queries = retrieve(
        question,
        top_k=FINAL_TOP_K,
        use_rerank=use_rerank,
        use_rewrite=use_rewrite,
        filters=filters,
    )
    context = format_context(nodes)
    llm = get_llm()
    user_prompt = USER_TEMPLATE.format(question=question, context=context)
    resp = llm.chat([
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=user_prompt),
    ])
    def _serialize(nodes):
        return [
            {
                "doc_id": n.node.metadata.get("doc_id"),
                "title": n.node.metadata.get("title"),
                "text": n.node.text,
                "score": float(n.score) if n.score is not None else 0.0,
            }
            for n in nodes
        ]
    return {
        "answer": resp.message.content,
        "sources": _serialize(nodes),
        "debug": {
            "rrf_topn": _serialize(fused_raw),
            "has_rerank": use_rerank,
            "has_rewrite": use_rewrite,
            "queries_used": queries,
            "filters_applied": filters or {},
        },
    }