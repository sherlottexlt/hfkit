"""用户反馈日志：写入 data/feedback.jsonl，用于后续评测集扩充与模型优化分析。"""
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

FEEDBACK_PATH = Path("data/feedback.jsonl")
FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)


def log_feedback(
    question: str,
    answer: str,
    thumb: str,  # "up" 或 "down"
    mode: str,
    config: dict,
    comment: Optional[str] = None,
    sources: Optional[list] = None,
):
    record = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "thumb": thumb,
        "mode": mode,
        "config": config,
        "comment": comment or "",
        "source_doc_ids": [s.get("doc_id") for s in (sources or [])],
    }
    with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_feedback_stats() -> dict:
    """返回 {up: N, down: N, total: N} 用于侧栏展示。"""
    if not FEEDBACK_PATH.exists():
        return {"up": 0, "down": 0, "total": 0}
    up = down = 0
    with open(FEEDBACK_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("thumb") == "up":
                    up += 1
                elif rec.get("thumb") == "down":
                    down += 1
            except json.JSONDecodeError:
                continue
    return {"up": up, "down": down, "total": up + down}