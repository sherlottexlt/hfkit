import json
from pathlib import Path
from llama_index.core import Document, VectorStoreIndex, StorageContext, load_index_from_storage, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.openai_like import OpenAILike
from hfkit.config import SEED_DIR, INDEX_DIR, EMBED_MODEL, OLLAMA_BASE_URL, DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

def _setup():
    from hfkit.config import EMBED_PROVIDER

    if EMBED_PROVIDER == "siliconflow":
        from hfkit.siliconflow_embed import SiliconFlowEmbedding
        Settings.embed_model = SiliconFlowEmbedding()
    else:
        Settings.embed_model = OllamaEmbedding(
            model_name=EMBED_MODEL,
            base_url=OLLAMA_BASE_URL,
            ollama_additional_kwargs={"mirostat": 0},
        )

    Settings.llm = OpenAILike(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        api_base=DEEPSEEK_BASE_URL,
        is_chat_model=True,
    )

# 下面的 load_seed_docs / build_index / load_index 完全不动
def load_seed_docs():
    docs = []
    for jsonl_file in Path(SEED_DIR).glob("*.jsonl"):
        with open(jsonl_file, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                docs.append(Document(
                    text=obj["content"],
                    metadata={
                        "doc_id": obj["doc_id"],
                        "title": obj["title"],
                        "source_type": obj.get("source_type"),
                        "authority": obj.get("authority"),
                        "year": obj.get("year"),
                    },
                ))
    return docs

def build_index():
    _setup()
    docs = load_seed_docs()
    if not docs:
        raise RuntimeError(f"{SEED_DIR} 下没有 jsonl 数据，先跑 scripts/generate_mock_data.py")
    index = VectorStoreIndex.from_documents(docs)
    index.storage_context.persist(persist_dir=INDEX_DIR)
    print(f"✅ 已索引 {len(docs)} 篇文档 -> {INDEX_DIR}")
    return index

def load_index():
    _setup()
    if not Path(INDEX_DIR).exists():
        return build_index()
    storage = StorageContext.from_defaults(persist_dir=INDEX_DIR)
    return load_index_from_storage(storage)

if __name__ == "__main__":
    build_index()