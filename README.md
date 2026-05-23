<div align="center">

# 🧠 HFKit · 人因工程 RAG 助手

**为智能硬件 PM 与 UX 设计师打造的「随身人因专家」**

每条回答强制带文献引用 · 反幻觉机制 · 三档置信度

[🚀 Live Demo](https://sherlotte2.streamlit.app/) · [📓 项目作品集](https://www.notion.so/) · [📮 联系作者](mailto:sherlottexlt@outlook.com)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-FF4B4B?logo=streamlit&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-DeepSeek-6E40C9)
![Embedding](https://img.shields.io/badge/Embedding-bge--m3-00A98F)
![Eval](https://img.shields.io/badge/Eval-RAGAS%20%2B%20Custom-orange)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## ✨ 这个项目解决什么问题

智能硬件 PM 与 UX 设计师在写 PRD 时**高频需要查证人因数据**，例如：

> 「老人单手握持的最大直径推荐是多少？」
> 「可穿戴设备长期接触皮肤的温度上限？」
> 「6mm 按键根据 Fitts's Law 的预期点击时间？」

现有方案都不好用：

| 方案 | 核心问题 |
| --- | --- |
| ChatGPT / 通用大模型 | **高频幻觉**：编造 GB 标准号、捏造引文出处 |
| 国标网 / 文献库 | **检索体验差**：不支持自然语言、跨文档综合 |
| 团队历史文档 | **散落 + 过时**：找不到 → 凭经验决策 |

**HFKit** 的差异化：
- 🎯 **强制 Evidence 绑定**：每条结论必带 `[doc_id:chunk_id]` 引用，找不到证据则拒答
- 🛡️ **三档置信度**：🟢 权威标准 / 🟡 综述论文 / 🟠 经验法则 / 🔴 证据不足
- 📐 **双模式输出**：问答模式 + PRD 段落生成模式（直接产出 PM 工作物）
- 🎚️ **可控开关**：Evidence 强制 / Reranker / Multi-Query 全部用户可控，关闭时降级置信度

---

## 📸 功能演示

### 1. 问答模式 + 强制引用
![QA Mode](docs/screenshot_qa.png)

### 2. PRD 段落生成模式
六区块结构化输出：🎯 设计要点 / 📐 人因依据 / ✅ 设计建议 / ⚠️ 风险提示 / 📚 引用来源 / 🎚️ 置信度
![PRD Mode](docs/screenshot_prd.png)

### 3. Evidence 强制开关
关闭时强制顶部警告 + 置信度降级——把工程决策做成产品功能。
![Evidence Toggle](docs/screenshot_evidence_off.png)

### 4. 检索流程可视化 + 引用关系高亮
RRF 融合 vs Reranker 重排前后对比 · LLM 实际引用的源 chunk 自动展开打 ✨ 标签
![Debug Panel](docs/screenshot_debug.png)

---

## 🏗️ 技术架构
flowchart LR
Q[用户问题] --> RW{Multi-Query
Rewrite?}
RW -- ON --> V[生成 3 个语义变体]
RW -- OFF --> S[单查询]
V --> H[Hybrid Retrieval]
S --> H
H --> BM[BM25 + jieba]
H --> DE[Dense bge-m3]
BM --> RRF[RRF 融合 Top 20]
DE --> RRF
RRF --> F[元数据过滤
authority/year/source]
F --> RK[Reranker
bge-reranker-v2-m3]
RK --> CX[Top 4 Context]
CX --> M{输出模式}
M -- QA --> A1[问答 + 引用 + 置信度]
M -- PRD --> A2[PRD 段落 6 区块]

### 技术选型

| 层 | 选型 | 选型理由 |
| --- | --- | --- |
| LLM | DeepSeek-Chat | 中文能力强 + 价格友好 + 国内可用 |
| Embedding | bge-m3 | 中英双语 SOTA；本地 Ollama 开发 + SiliconFlow API 部署 |
| Sparse 检索 | BM25 + jieba 分词 | **中文 BM25 必须自定义分词**，默认 split 几乎无效 |
| Dense 检索 | LlamaIndex VectorStoreIndex | 与嵌入模型集成最佳 |
| 融合策略 | Reciprocal Rank Fusion | 鲁棒、无需调权重 |
| Reranker | bge-reranker-v2-m3 | SiliconFlow API，性价比高 |
| 评测 | RAGAS + 自定义指标 | 业界标准 + 业务定制（引用准确率 / 拒答准确率） |
| 前端 | Streamlit | 快速迭代 + 调试面板对 PM 友好 |

---

## 📊 评测结果（2×2 消融实验，n=50）

基于 50 题评测集（40 事实/综合 + 10 陷阱题），对比 Reranker × Multi-Query Rewrite 四种配置：

| 指标 | 无优化 | Rewrite 仅 | **Rerank 仅 ⭐** | Rerank+Rewrite |
| --- | :-: | :-: | :-: | :-: |
| Faithfulness 忠实度 | 0.663 | 0.673 | **0.743** | 0.638 |
| Answer Relevancy 相关性 | 0.668 | 0.654 | **0.723** | 0.709 |
| Context Precision 精度 | 0.202 | 0.200 | **0.329** | 0.311 |
| Context Recall 召回 | 0.212 | **0.244** | 0.192 | 0.200 |
| Citation Accuracy 引用准确率 | 0.875 | 0.897 | **0.925** | 0.925 |
| Refusal Accuracy 拒答准确率 | 0.800 | **1.000** | 0.900 | 0.700 |

### 🎯 关键发现（反直觉）

> **不是所有「看起来更先进的优化」都能带来正向收益——评测体系是验证假设的护城河。**

1. **Reranker 仅 = 最优生产配置**：5/7 指标领先；相对基线忠实度 +12%、上下文精度 **+63%**、引用准确率 +5.7%
2. **Multi-Query Rewrite 单独有效，与 Reranker 组合反向拖累**：拒答准确率从 0.9 **暴跌到 0.7**
   - 原因：rewrite 把陷阱题语义变体化 → 召回「看起来相关」的杂内容 → 污染 Reranker 候选池 → 模型对陷阱题自信回答
3. **生产决策**：默认 Reranker ON + Multi-Query OFF；后者保留为「实验性」选项

---

## 🚀 快速开始

### 1. 克隆与安装
git clone https://github.com/sherlottexlt/hfkit.git
cd hfkit
pip install -r requirements.txt
### 2. 配置密钥

复制 `.streamlit/secrets.toml.example` 为 `.streamlit/secrets.toml` 并填入：

​
DEEPSEEK_API_KEY = "sk-..."
SILICONFLOW_API_KEY = "sk-..."
EMBED_PROVIDER = "siliconflow"   # 云端用 siliconflow；本地用 ollama

> 💡 本地开发可用 Ollama（`ollama pull bge-m3`），将 `EMBED_PROVIDER` 改为 `"ollama"`。

### 3. 构建索引

​
本地（Ollama）
python -m hfkit.ingest
云端部署（SiliconFlow）
python scripts/build_index_for_cloud.py

### 4. 启动应用

​
streamlit run hfkit/app.py

打开 http://localhost:8501

### 5. 运行评测

​
python eval/run_eval.py                     # 基线
python eval/run_eval.py --rerank            # Reranker
python eval/run_eval.py --rewrite           # Multi-Query
python eval/run_eval.py --rerank --rewrite  # 两者叠加

---

## 📁 项目结构

​
hfkit/
├── config.py              # 配置 + EMBED_PROVIDER 开关 + Streamlit secrets 兼容
├── prompts.py             # QA / PRD / Evidence-OFF / Rewrite Prompt 模板
├── ingest.py              # 数据摄入 + 索引构建（双 provider 分支）
├── retrieve.py            # Hybrid 检索 + RRF 融合 + 元数据过滤
├── rerank.py              # SiliconFlow Rerank 调用
├── rewrite.py             # Multi-Query Rewrite
├── generate.py            # LLM 生成 + 引用绑定 + 置信度判定
├── filters.py             # authority / year / source 过滤
├── citation_utils.py      # 引用解析与高亮
├── feedback.py            #  反馈日志写入
├── siliconflow_embed.py   # SiliconFlow Embedding 封装
└── app.py                 # Streamlit 主应用
scripts/
└── build_index_for_cloud.py   # 云端索引构建脚本
eval/
├── eval_set.json          # 50 题评测集
└── run_eval.py            # RAGAS + 自定义指标
docs/
└── screenshot_*.png       # 文档截图
.streamlit/
└── secrets.toml.example   # 密钥模板

---

## 🛣️ Roadmap

- [ ] **Layer 2A**：MinerU 解析真实标准 / 教材 PDF
- [ ] **Layer 3A 进阶**：HyDE + 意图分类（先判断 query 类型再决定是否 rewrite）
- [ ] **Layer 3B+**：反例检索 · PRD 段落自动 Review
- [ ] **Layer 4**：评测集自动扩充（基于用户反馈的负样本挖掘）
- [ ] **Layer 5**：部署到 HuggingFace Space + 多用户分账户隔离

---

## 🧠 工程复盘（学到的关键经验）

- ⚠️ **BM25 默认 split 对中文几乎无效**，必须配 jieba 分词
- ⚠️ **mock 数据评测分数虚高**，真实数据才能暴露问题
- ✅ **Reranker 比换 LLM 性价比高 10 倍**，先优化检索再考虑生成
- ✅ **置信度展示比纯准确率更受用户信任**
- ⚠️ **「叠加优化未必更好」**：消融实验是验证假设的硬手段

**方法论沉淀**：
- **Pipeline-first**：先打通最小可运行架构，再灌数据、调参
- **评测前置**：评测集和指标先定，再开始优化
- **诚实展示**：把负向发现写进作品集——这是 PM 思维的硬证据，不是污点

---

## 📮 关于作者

**谢乐腾** · AI 产品经理候选人 · 深圳

- 📧 sherlottexlt@outlook.com
- 🐙 [GitHub @sherlottexlt](https://github.com/sherlottexlt)
- 📓 [完整项目作品集](https://www.notion.so/)

> 本项目从需求洞察 → 技术选型 → 工程落地 → 评测验证 → 产品包装，独立完成全流程。如果你正在招 AI 产品经理，欢迎联系交流。

---

## 📄 License

MIT © 2026 谢乐腾