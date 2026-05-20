"""SiliconFlow Embedding API 适配 LlamaIndex BaseEmbedding。"""
from typing import List
import requests
from llama_index.core.embeddings import BaseEmbedding
from hfkit.config import SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL, SILICONFLOW_EMBED_MODEL


class SiliconFlowEmbedding(BaseEmbedding):
    model_name_: str = SILICONFLOW_EMBED_MODEL
    api_key_: str = SILICONFLOW_API_KEY
    base_url_: str = SILICONFLOW_BASE_URL

    def _embed(self, texts: List[str]) -> List[List[float]]:
        resp = requests.post(
            f"{self.base_url_}/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key_}",
                "Content-Type": "application/json",
            },
            json={"model": self.model_name_, "input": texts, "encoding_format": "float"},
            timeout=60,
        )
        resp.raise_for_status()
        return [item["embedding"] for item in resp.json()["data"]]

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed([query])[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)