
import os
import time
import logging
import importlib
from pathlib import Path

# Offline execution
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch

from optimum.exporters.executorch import recipe_registry
from optimum.exporters.executorch import convert
from optimum.exporters.executorch.__main__ import main_export

# --------------------------------------------------
# Register only XNNPACK
# --------------------------------------------------

def discover_xnnpack_only():
    print("Registering XNNPACK backend only...")

    importlib.import_module(
        "optimum.exporters.executorch.recipes.xnnpack"
    )


recipe_registry.discover_recipes = discover_xnnpack_only
convert.discover_recipes = discover_xnnpack_only

# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "llm_hf"
OUTPUT_DIR = BASE_DIR / "models" / "llm_quantized_v2"

MAX_SEQ_LEN = 1024

torch.set_num_threads(4)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# --------------------------------------------------
# Validate model
# --------------------------------------------------

print("=" * 60)
print("FACTORYMIND AI - QUANTIZED LLM V2")
print("=" * 60)

if not (MODEL_DIR / "model.safetensors").exists():
    raise FileNotFoundError("Original model weights not found")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("PyTorch:", torch.__version__)
print("Source:", MODEL_DIR)
print("Destination:", OUTPUT_DIR)
print("Backend: XNNPACK")
print("Linear quantization: 8da4w")
print("Linear group size: 32")
print("Embedding quantization: Disabled")
print("Context length:", MAX_SEQ_LEN)
print("Device: CPU")
print("Offline mode: Enabled")

# --------------------------------------------------
# Export
# --------------------------------------------------

start_time = time.perf_counter()

print("\nStarting quantized V2 export...\n")

main_export(
    model_name_or_path=str(MODEL_DIR),
    task="text-generation",
    recipe="xnnpack",
    output_dir=str(OUTPUT_DIR),

    trust_remote_code=False,
    local_files_only=True,
    force_download=False,

    dtype="float32",
    device="cpu",
    max_seq_len=MAX_SEQ_LEN,

    # INT4 linear quantization
    qlinear="8da4w",
    qlinear_group_size=32,

    # Disable embedding quantization
    qembedding=None,

    use_custom_sdpa=False,
    use_custom_kv_cache=False,
    disable_dynamic_shapes=False,
)

# --------------------------------------------------
# Verify exported model
# --------------------------------------------------

elapsed = time.perf_counter() - start_time

quantized_pte = OUTPUT_DIR / "model.pte"
original_pte = BASE_DIR / "models" / "llm" / "model.pte"

if not quantized_pte.exists():
    raise RuntimeError("Export failed: model.pte not found")

print("\n" + "=" * 60)
print("EXPORT COMPLETED")
print("=" * 60)

print(f"Export time: {elapsed:.2f} seconds")

for file in OUTPUT_DIR.iterdir():
    if file.is_file():
        size = file.stat().st_size / (1024 ** 2)
        print(f"{file.name:30s} {size:10.2f} MiB")

if original_pte.exists():

    original_size = original_pte.stat().st_size
    quantized_size = quantized_pte.stat().st_size

    reduction = (
        1 - quantized_size / original_size
    ) * 100

    print("\nMODEL SIZE COMPARISON")
    print("-" * 60)

    print(
        f"Original:  "
        f"{original_size / 1024**2:.2f} MiB"
    )

    print(
        f"Quantized V2: "
        f"{quantized_size / 1024**2:.2f} MiB"
    )

    print(f"Size reduction: {reduction:.2f}%")

print("\nSUCCESS: Quantized V2 model exported")
