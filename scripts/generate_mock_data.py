"""运行: python scripts/generate_mock_data.py"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI
from hfkit.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, SEED_DIR
from hfkit.prompts import MOCK_GEN_PROMPT

def main():
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": MOCK_GEN_PROMPT}],
        temperature=0.7,
    )
    text = resp.choices[0].message.content.strip()

    os.makedirs(SEED_DIR, exist_ok=True)
    out_path = Path(SEED_DIR) / "mock_docs.jsonl"

    # 容错: 去掉可能的 ```json 包裹
    lines = [l for l in text.splitlines() if l.strip().startswith("{")]
    with open(out_path, "w", encoding="utf-8") as f:
        for line in lines:
            try:
                obj = json.loads(line)
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"跳过无效行: {e}")
    print(f"✅ 已生成 {len(lines)} 条 mock 文档 -> {out_path}")

if __name__ == "__main__":
    main()