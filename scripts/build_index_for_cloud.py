"""为云端部署预构建索引（用 SiliconFlow embedding），结果会被 commit 到仓库。"""
import os
os.environ["EMBED_PROVIDER"] = "siliconflow"
from hfkit.ingest import build_index

if __name__ == "__main__":
    print("🚀 用 SiliconFlow embedding 构建索引...")
    build_index()
    print("✅ 完成，可以 git add data/index/ && commit")