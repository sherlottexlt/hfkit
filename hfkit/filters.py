"""检索后元数据过滤。"""
from typing import List, Optional

from llama_index.core.schema import NodeWithScore


def post_filter_by_metadata(
    nodes: List[NodeWithScore],
    authorities: Optional[List[str]] = None,
    source_types: Optional[List[str]] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
) -> List[NodeWithScore]:
    """对 retrieved nodes 做后置元数据过滤。空列表/None 表示不过滤该维度。"""
    filtered = []
    for n in nodes:
        meta = n.node.metadata
        if authorities and meta.get("authority") not in authorities:
            continue
        if source_types and meta.get("source_type") not in source_types:
            continue
        year = meta.get("year")
        if year is not None:
            try:
                year_int = int(year)
                if year_min and year_int < year_min:
                    continue
                if year_max and year_int > year_max:
                    continue
            except (ValueError, TypeError):
                pass
        filtered.append(n)
    return filtered


def collect_facets(docs) -> dict:
    """从 seed docs 收集所有可选的过滤值，给 UI 用。"""
    authorities = set()
    source_types = set()
    years = []
    for d in docs:
        meta = d.metadata if hasattr(d, "metadata") else d
        if meta.get("authority"):
            authorities.add(meta["authority"])
        if meta.get("source_type"):
            source_types.add(meta["source_type"])
        if meta.get("year"):
            try:
                years.append(int(meta["year"]))
            except (ValueError, TypeError):
                pass
    return {
        "authorities": sorted(authorities),
        "source_types": sorted(source_types),
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
    }