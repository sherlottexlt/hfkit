# hfkit

最小可运行的 RAG 系统，基于 LlamaIndex + DeepSeek（OpenAI 兼容接口）+ HuggingFace `bge-small-zh-v1.5` 嵌入 + Streamlit UI。

## 特性

- 强制引用：回答必须带 `[doc_id:chunk_id]` 引用
- 无证据拒答：找不到相关证据时拒绝回答
- 置信度评分：回答末尾给出置信度（0-100%）

## 快速开始

```bash
# 1. 创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env，填入你的 DEEPSEEK_API_KEY

# 4. 生成模拟数据（可选，已有种子数据可跳过）
python scripts/generate_mock_data.py

# 5. 构建索引
python -c "from hfkit.ingest import build_index; build_index()"

# 6. 启动应用
streamlit run app.py
```

## 项目结构

hfkit/
├── README.md
├── requirements.txt
├── .env.example
├── app.py
├── data/
│   └── seed/                  # 种子数据放这里
├── scripts/
│   └── generate_mock_data.py  # 一键生成 mock 文档
└── hfkit/
    ├── __init__.py
    ├── config.py
    ├── ingest.py              # 入库
    ├── retrieve.py            # 检索
    ├── generate.py            # 回答（带 citation）
    └── prompts.py             # 所有 prompt 集中管理

## 数据格式

`data/seed/*.jsonl` 每行一个 JSON 对象：

```json
{"doc_id": "DOC001", "title": "示例文档", "source_type": "法规", "authority": "国务院", "year": 2024, "content": "文档正文内容..."}
```
