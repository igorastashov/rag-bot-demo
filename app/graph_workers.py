"""Inference capacity shared by graph jobs, including LightRAG and quote alignment."""
from concurrent.futures import ThreadPoolExecutor
import os


GRAPH_LLM_WORKERS = max(1, min(4, int(os.getenv("GRAPH_LLM_WORKERS", "2"))))
inference = ThreadPoolExecutor(max_workers=GRAPH_LLM_WORKERS, thread_name_prefix="graph-inference")
