import streamlit as st
from hfkit.generate import answer
from hfkit.ingest import load_seed_docs
from hfkit.filters import collect_facets
from hfkit.citation_utils import extract_cited_doc_ids, mark_cited_sources
from hfkit.feedback import log_feedback, load_feedback_stats

st.set_page_config(page_title="HFKit · 人因 RAG", page_icon="🧠", layout="wide")
st.title("🧠 HFKit · 人因 & 认知心理学 RAG")
st.caption("Production config: Reranker ON, Multi-Query OFF (based on ablation study)")

# 预加载 facets（缓存）
@st.cache_data
def _get_facets():
    docs = load_seed_docs()
    return collect_facets(docs)

facets = _get_facets()

with st.sidebar:
    # ===== 模式 =====
    st.header("🎯 模式")
    mode_label = st.radio("回答模式", ["📝 问答模式", "📄 PRD 段落生成"], index=0)
    mode = "prd" if "PRD" in mode_label else "qa"
    evidence_required = st.toggle("📌 Evidence 强制（推荐开启）", value=True)
    if not evidence_required:
        st.warning("⚠️ 已关闭 Evidence 强制", icon="⚠️")

    st.markdown("---")

    # ===== 检索 =====
    st.header("⚙️ 检索配置")
    use_rerank = st.toggle("启用 Reranker (SiliconFlow)", value=True)
    use_rewrite = st.toggle(
        "Multi-Query Rewrite (实验性)",
        value=False,
        help="消融实验显示与 Reranker 组合时反而拖累精度，已默认关闭。详见 README。",
    )
    show_debug = st.toggle("显示检索调试信息", value=True)

    st.markdown("---")

    # ===== 元数据过滤 =====
    st.header("🔍 证据筛选")
    sel_authorities = st.multiselect(
        "权威性",
        options=facets["authorities"],
        default=[],
        help="留空 = 不筛选",
    )
    sel_source_types = st.multiselect(
        "来源类型",
        options=facets["source_types"],
        default=[],
    )

    if facets["year_min"] and facets["year_max"]:
        year_range = st.slider(
            "年份范围",
            min_value=facets["year_min"],
            max_value=facets["year_max"],
            value=(facets["year_min"], facets["year_max"]),
        )
    else:
        year_range = (None, None)

    filters = {
        "authorities": sel_authorities or None,
        "source_types": sel_source_types or None,
        "year_min": year_range[0],
        "year_max": year_range[1],
    }

    st.markdown("---")

    # ===== 反馈统计 =====
    stats = load_feedback_stats()
    st.header("💬 用户反馈")
    if stats["total"] > 0:
        approval = stats["up"] / stats["total"] * 100
        st.metric("满意率", f"{approval:.0f}%", f"{stats['up']} / {stats['down']}")
    else:
        st.caption("暂无反馈数据")


# ===== 主区 =====
q = st.text_input(
    "提问：" if mode == "qa" else "PRD 场景：",
    value=st.session_state.get("q", ""),
)
if st.button("🔎 查询" if mode == "qa" else "📋 生成 PRD", type="primary") and q:
    with st.spinner("检索 + 重排 + 生成..."):
        result = answer(
            q,
            use_rerank=use_rerank,
            use_rewrite=use_rewrite,
            mode=mode,
            evidence_required=evidence_required,
            filters=filters,
        )

    # 解析引用关系
    cited_doc_ids = extract_cited_doc_ids(result["answer"])
    result["sources"] = mark_cited_sources(result["sources"], cited_doc_ids)

    # 顶部 badges
    badges = [
        "📌 Evidence ON" if evidence_required else "📌 Evidence OFF",
        "✅ Rerank ON" if use_rerank else "❌ Rerank OFF",
        "🔀 Multi-Query ON" if use_rewrite else "Multi-Query OFF",
        f"🏷️ {mode.upper()}",
    ]
    if any([sel_authorities, sel_source_types]):
        badges.append(f"🔒 已筛选 {len(cited_doc_ids)} 引用源")
    st.info(" · ".join(badges))

    # 回答展示
    if mode == "prd":
        st.markdown("### 📄 PRD 段落")
        with st.container(border=True):
            st.markdown(result["answer"])
    else:
        st.markdown("### 回答")
        st.markdown(result["answer"])

    # ===== 反馈按钮 =====
    st.markdown("#### 这个回答有用吗？")
    fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 6])
    feedback_key = f"fb_{hash(q + result['answer'])}"
    config_snapshot = {
        "use_rerank": use_rerank,
        "use_rewrite": use_rewrite,
        "evidence_required": evidence_required,
        "filters": filters,
    }

    with fb_col1:
        if st.button("👍 有用", key=f"{feedback_key}_up"):
            log_feedback(q, result["answer"], "up", mode, config_snapshot, sources=result["sources"])
            st.success("感谢反馈！")

    with fb_col2:
        if st.button("👎 没用", key=f"{feedback_key}_down"):
            log_feedback(q, result["answer"], "down", mode, config_snapshot, sources=result["sources"])
            st.warning("已记录，我们会改进")

    with fb_col3:
        comment = st.text_input("可选评论（按回车提交）", key=f"{feedback_key}_cmt", placeholder="哪里不准确？哪里希望补充？")
        if comment:
            log_feedback(q, result["answer"], "comment", mode, config_snapshot, comment=comment, sources=result["sources"])
            st.success("评论已记录")

    # ===== 调试 + 引用关系可视化 =====
    if show_debug:
        st.markdown("---")
        if result["debug"].get("has_rewrite"):
            with st.expander("🔀 Multi-Query 变体", expanded=False):
                for i, qt in enumerate(result["debug"]["queries_used"]):
                    st.markdown(f"- {'🔹 原始' if i == 0 else f'🔸 变体 {i}'}：{qt}")

        st.subheader("🔍 检索流程对比 + 📎 引用关系")

        if result["debug"]["has_rerank"] and result["debug"]["rrf_topn"]:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**1️⃣ RRF 融合 Top 4** → 取前 4")
                for i, s in enumerate(result["debug"]["rrf_topn"][:4]):
                    with st.expander(f"[{i+1}] {s['doc_id']} · {s['title']}  (score={s['score']:.3f})"):
                        st.write(s["text"])
            with col2:
                st.markdown("**2️⃣ SiliconFlow Reranker 重排 + 引用标记**")
                for i, s in enumerate(result["sources"]):
                    cited_badge = "✨ 被引用" if s.get("is_cited") else ""
                    title = f"[{i+1}] {s['doc_id']} · {s['title']}  ({s['score']:.3f})  {cited_badge}"
                    with st.expander(title, expanded=s.get("is_cited", False)):
                        if s.get("is_cited"):
                            st.success("✅ LLM 实际引用了此源")
                        st.write(s["text"])
        else:
            for s in result["sources"]:
                cited_badge = "✨ 被引用" if s.get("is_cited") else ""
                with st.expander(f"📄 {s['doc_id']} · {s['title']}  ({s['score']:.3f})  {cited_badge}"):
                    st.write(s["text"])
