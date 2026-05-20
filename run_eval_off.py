import sys, os, time

os.environ["RAGAS_CACHE_DIR"] = "D:/app/app6/data/ragas_cache"
sys.path.insert(0, "D:/app/app6")

print("Importing eval module...", flush=True)
from hfkit.eval.run_eval import run

print("Starting rerank_off evaluation...", flush=True)
start = time.time()
run(False)
elapsed = time.time() - start
print(f"\nDone! Total time: {elapsed:.1f}s ({elapsed/60:.1f}min)", flush=True)