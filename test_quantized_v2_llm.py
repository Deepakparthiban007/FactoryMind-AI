
import os

os.environ["TORCHAO_FORCE_SKIP_LOADING_SO_FILES"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import time
import torch
from pathlib import Path

from executorch.extension.llm.runner._llm_runner import (
    TextLLMRunner,
    GenerationConfig,
)

torch.set_num_threads(2)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "llm_quantized_v2" / "model.pte"
TOKENIZER_PATH = BASE_DIR / "models" / "llm_quantized_v2" / "tokenizer.json"

print("=" * 60)
print("FACTORYMIND AI - NATIVE EXECUTORCH LLM TEST")
print("=" * 60)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(TOKENIZER_PATH)

print("\nModel:", MODEL_PATH)
print("Tokenizer:", TOKENIZER_PATH)
print(
    "Model size:",
    round(MODEL_PATH.stat().st_size / 1024**3, 2),
    "GiB"
)

print("\nInitializing native ExecuTorch runner...", flush=True)

start = time.perf_counter()

runner = TextLLMRunner(
    model_path=str(MODEL_PATH),
    tokenizer_path=str(TOKENIZER_PATH),
)

print("Runner initialized successfully", flush=True)
print(f"Initialization time: {time.perf_counter() - start:.2f} seconds")

prompt = (
    "<|im_start|>system\n"
    "You are a factory inspection assistant."
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "What is quality inspection? Answer in one sentence."
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

config = GenerationConfig(
    echo=False,
    max_new_tokens=32,
    seq_len=128,
    temperature=0.0,
    num_bos=0,
    num_eos=0,
)

generated_text = []


def on_token(token):
    generated_text.append(token)
    print(token, end="", flush=True)


def on_stats(stats):
    print("\n\nGeneration statistics:")
    print(stats.to_json_string())


print("\nGenerating response...", flush=True)
print("-" * 60)

start = time.perf_counter()

runner.generate(
    prompt=prompt,
    config=config,
    token_callback=on_token,
    stats_callback=on_stats,
)

elapsed = time.perf_counter() - start

print("\n" + "-" * 60)
print(f"Total generation time: {elapsed:.2f} seconds")
print("\nGenerated response:")
print("".join(generated_text))

print("\nSUCCESS: Native ExecuTorch LLM inference completed")
