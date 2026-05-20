"""运行: python -m eval.visualize"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["PingFang SC","Microsoft YaHei","Heiti SC","Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

_HERE = Path(__file__).resolve().parent
OUT = _HERE / "results"

def load(tag):
    p = OUT / f"summary_{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

def main():
    # 加载 4 组结果
    rr_on_rw_on  = load("rerank_on_rewrite_on")
    rr_on_rw_off = load("rerank_on")
    rr_off_rw_on = load("rerank_off_rewrite_on")
    rr_off_rw_off = load("rerank_off")

    all_groups = [rr_on_rw_on, rr_on_rw_off, rr_off_rw_on, rr_off_rw_off]
    if not all(all_groups):
        missing = [n for n, g in zip(["rerank_on_rewrite_on","rerank_on","rerank_off_rewrite_on","rerank_off"], all_groups) if not g]
        print(f"⚠️ 缺少结果: {missing}，请先跑全量评测"); return

    metrics = ["faithfulness","answer_relevancy","context_precision","context_recall","citation_accuracy","keyword_hit_rate","refusal_accuracy"]
    labels  = ["忠实度","回答相关性","上下文精度","上下文召回","引用准确率","关键词命中","拒答准确率"]

    groups_data = [
        ("Rerank+Rewrite", [rr_on_rw_on.get(m) or 0 for m in metrics]),
        ("Rerank 仅",      [rr_on_rw_off.get(m) or 0 for m in metrics]),
        ("Rewrite 仅",     [rr_off_rw_on.get(m) or 0 for m in metrics]),
        ("无优化",          [rr_off_rw_off.get(m) or 0 for m in metrics]),
    ]

    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]
    n_groups = len(groups_data)
    n_metrics = len(metrics)
    x = range(n_metrics)
    w = 0.8 / n_groups

    fig, ax = plt.subplots(figsize=(14, 6))
    for idx, (name, values) in enumerate(groups_data):
        pos = [i + (idx - (n_groups-1)/2) * w for i in x]
        bars = ax.bar(pos, values, w, label=name, color=colors[idx])
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                    f"{val:.2f}", ha="center", fontsize=7)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylim(0, 1.1)
    ax.set_title("HFKit 评测对比 — Rerank × Rewrite (n=50, LLM=DeepSeek-V4-Flash)")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT/"compare.png", dpi=160)
    print(f"✅ 已保存 {OUT/'compare.png'}")

if __name__ == "__main__": main()