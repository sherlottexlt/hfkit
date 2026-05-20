"""运行: python -m eval.run_eval --rerank on  --rewrite on  或  --rerank off --rewrite off"""
import argparse
import json
import re
from pathlib import Path
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

from hfkit.generate import answer
from hfkit.eval.wrappers import get_ragas_llm, get_ragas_embeddings

_HERE = Path(__file__).resolve().parent
EVAL_PATH = _HERE / "dataset.jsonl"
OUT_DIR = _HERE / "results"; OUT_DIR.mkdir(exist_ok=True, parents=True)

REFUSAL_PATTERNS = [
    r"知识库.*未找到", r"未在知识库", r"无法找到", r"没有相关证据",
    r"建议补充资料", r"超出.*范围", r"不在.*资料",
]

def load_eval_set():
    items = []
    with open(EVAL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items

def is_refusal(text):
    if not text: return False
    return any(re.search(p, text) for p in REFUSAL_PATTERNS)

def keyword_hit(text, keywords):
    if not text or not keywords: return None
    return any(kw.lower() in text.lower() for kw in keywords)

def cited_doc_ids(text):
    if not text: return set()
    return set(re.findall(r"\[(doc_\d+):", text))

def run(use_rerank: bool, use_rewrite: bool = False):
    import sys
    print(f"📋 加载评测集...", flush=True)
    eval_set = load_eval_set()
    print(f"📋 加载评测集 {len(eval_set)} 题，rerank={use_rerank}, rewrite={use_rewrite}", flush=True)

    fact_synth, trap = [], []
    for i, item in enumerate(eval_set, 1):
        print(f"  [{i}/{len(eval_set)}] {item['id']}  type={item['type']}", flush=True)
        try:
            result = answer(item["question"], use_rerank=use_rerank, use_rewrite=use_rewrite)
        except Exception as e:
            print(f"    ❌ {e}", flush=True); continue

        row = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "answer": result["answer"] or "",
            "contexts": [s["text"] for s in result["sources"]],
            "retrieved_doc_ids": [s["doc_id"] for s in result["sources"]],
            "cited_doc_ids": list(cited_doc_ids(result["answer"] or "")),
            "reference": item.get("reference", ""),
            "keyword_hit": keyword_hit(result["answer"], item.get("must_include_any")),
            "is_refusal": is_refusal(result["answer"]),
        }
        if item["type"] == "trap":
            row["expected_refusal"] = item.get("expected_refusal", True)
            row["refusal_correct"] = row["is_refusal"] == row["expected_refusal"]
            trap.append(row)
        else:
            fact_synth.append(row)

    # ---------- RAGAS 跑 fact + synthesis ----------
    print("\n🔬 RAGAS 评测中...", flush=True)
    ds = Dataset.from_list([{
        "user_input": r["question"],
        "response": r["answer"],
        "retrieved_contexts": r["contexts"],
        "reference": r["reference"],
    } for r in fact_synth])

    results = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=get_ragas_llm(),
        embeddings=get_ragas_embeddings(),
        show_progress=True,
    )
    ragas_df = results.to_pandas()
    fs_df = pd.DataFrame(fact_synth).reset_index(drop=True)
    merged = pd.concat([fs_df, ragas_df[["faithfulness","answer_relevancy","context_precision","context_recall"]]], axis=1)

    # ---------- Trap ----------
    trap_df = pd.DataFrame(trap)
    refusal_acc = trap_df["refusal_correct"].mean() if len(trap_df) else None

    # ---------- Citation accuracy ----------
    def citation_acc(row):
        cited = set(row["cited_doc_ids"])
        retrieved = set(row["retrieved_doc_ids"])
        if not cited: return 0.0
        return len(cited & retrieved) / len(cited)
    merged["citation_accuracy"] = merged.apply(citation_acc, axis=1)
    merged["keyword_hit"] = merged["keyword_hit"].astype("boolean")

    # ---------- 汇总 ----------
    summary = {
        "rerank": "on" if use_rerank else "off",
        "rewrite": "on" if use_rewrite else "off",
        "n_fact_synth": len(merged),
        "n_trap": len(trap_df),
        "faithfulness": round(merged["faithfulness"].mean(), 3),
        "answer_relevancy": round(merged["answer_relevancy"].mean(), 3),
        "context_precision": round(merged["context_precision"].mean(), 3),
        "context_recall": round(merged["context_recall"].mean(), 3),
        "citation_accuracy": round(merged["citation_accuracy"].mean(), 3),
        "keyword_hit_rate": round(merged["keyword_hit"].dropna().mean(), 3),
        "refusal_accuracy": round(refusal_acc, 3) if refusal_acc is not None else None,
    }

    tag_parts = [f"rerank_{'on' if use_rerank else 'off'}"]
    if use_rewrite:
        tag_parts.append("rewrite_on")
    tag = "_".join(tag_parts)
    merged.to_csv(OUT_DIR / f"fact_synth_{tag}.csv", index=False)
    trap_df.to_csv(OUT_DIR / f"trap_{tag}.csv", index=False)
    (OUT_DIR / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n📊 汇总:", flush=True); print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", choices=["on","off","both"], default="both")
    ap.add_argument("--rewrite", choices=["on","off","both"], default="off")
    args = ap.parse_args()
    for use_rr in ([True] if args.rerank == "on" else [False] if args.rerank == "off" else [True, False]):
        for use_rw in ([True] if args.rewrite == "on" else [False] if args.rewrite == "off" else [True, False]):
            run(use_rr, use_rw)