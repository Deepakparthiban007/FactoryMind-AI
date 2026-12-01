
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCHAO_FORCE_SKIP_LOADING_SO_FILES"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import time
import json
import torch
import numpy as np
import faiss

from pathlib import Path
from transformers import AutoTokenizer
from executorch.runtime import Runtime


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "embeddings_executorch"

MODEL_PATH = MODEL_DIR / "model.pte"

VALIDATION_PATH = MODEL_DIR / "validation_results.json"

VECTOR_DIR = BASE_DIR / "data" / "vector_store"

INDEX_PATH = VECTOR_DIR / "factorymind.index"

METADATA_PATH = VECTOR_DIR / "metadata.json"

MAX_SEQ_LEN = 256
EMBEDDING_DIM = 384
TOP_K = 3

torch.set_num_threads(2)
faiss.omp_set_num_threads(2)


# ==================================================
# INITIALIZATION
# ==================================================

print("=" * 65)
print("FACTORYMIND AI - EXECUTORCH EMBEDDING TEST")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("FAISS:", faiss.__version__)

for path in [
    MODEL_PATH,
    VALIDATION_PATH,
    INDEX_PATH,
    METADATA_PATH
]:

    if not path.exists():
        raise FileNotFoundError(path)


# ==================================================
# LOAD TOKENIZER
# ==================================================

print("\n1. Loading local tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True
)

print("Tokenizer loaded successfully.")


# ==================================================
# LOAD EXECUTORCH MODEL
# ==================================================

print("\n2. Loading ExecuTorch embedding model...")

start = time.perf_counter()

runtime = Runtime.get()

program = runtime.load_program(str(MODEL_PATH))

method = program.load_method("forward")

load_time = time.perf_counter() - start

print("Model loaded successfully.")
print("Model loading time:", round(load_time, 3), "seconds")


# ==================================================
# LOAD FAISS DATABASE
# ==================================================

print("\n3. Loading FAISS knowledge database...")

index = faiss.read_index(str(INDEX_PATH))

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

if isinstance(metadata, dict):
    metadata = metadata.get(
        "chunks",
        metadata.get("metadata", [])
    )

assert index.ntotal == len(metadata)
assert index.d == EMBEDDING_DIM

print("Total knowledge chunks:", index.ntotal)
print("Embedding dimension:", index.d)
print("Index type:", type(index).__name__)


# ==================================================
# EMBEDDING INFERENCE
# ==================================================

def generate_embedding(text):

    tokens = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=MAX_SEQ_LEN,
        return_tensors="pt"
    )

    input_ids = tokens["input_ids"].long()

    attention_mask = tokens["attention_mask"].long()

    token_type_ids = tokens.get(
        "token_type_ids",
        torch.zeros_like(input_ids)
    ).long()

    inputs = [
        input_ids,
        attention_mask,
        token_type_ids
    ]

    start = time.perf_counter()

    with torch.no_grad():

        outputs = method.execute(inputs)

    inference_ms = (
        time.perf_counter() - start
    ) * 1000

    embedding = (
        outputs[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
        .copy()
    )

    if embedding.shape != (1, EMBEDDING_DIM):

        raise RuntimeError(
            f"Unexpected embedding shape: {embedding.shape}"
        )

    return embedding, inference_ms


# ==================================================
# NUMERICAL VALIDATION
# ==================================================

print("\n4. Running numerical equivalence tests...")

with open(VALIDATION_PATH, "r", encoding="utf-8") as f:

    validation_data = json.load(f)

passed_count = 0
ranking_matches = 0

latencies = []
similarities = []

for test in validation_data:

    question = test["question"]

    reference = np.asarray(
        test["reference_embedding"],
        dtype=np.float32
    ).reshape(1, EMBEDDING_DIM)

    embedding, inference_ms = generate_embedding(
        question
    )

    embedding_norm = float(
        np.linalg.norm(embedding)
    )

    cosine_similarity = float(
        np.sum(reference * embedding)
        / (
            np.linalg.norm(reference)
            * np.linalg.norm(embedding)
        )
    )

    max_error = float(
        np.max(np.abs(reference - embedding))
    )

    passed = (
        cosine_similarity >= 0.999
        and abs(embedding_norm - 1.0) < 1e-4
    )

    if passed:
        passed_count += 1

    latencies.append(inference_ms)
    similarities.append(cosine_similarity)

    # Compare FAISS retrieval rankings

    ref_scores, ref_indices = index.search(
        reference,
        TOP_K
    )

    scores, indices = index.search(
        embedding,
        TOP_K
    )

    ranking_match = np.array_equal(
        ref_indices,
        indices
    )

    if ranking_match:
        ranking_matches += 1

    print("\n" + "-" * 65)

    print("Question:", question)

    print("Embedding shape:", embedding.shape)

    print("Cosine similarity:", cosine_similarity)

    print("Maximum absolute error:", max_error)

    print("Embedding norm:", embedding_norm)

    print(
        "Inference latency:",
        round(inference_ms, 2),
        "ms"
    )

    print(
        "Numerical validation:",
        "PASS" if passed else "FAIL"
    )

    print("Reference ranking:", ref_indices[0])

    print("ExecuTorch ranking:", indices[0])

    print(
        "Ranking match:",
        "PASS" if ranking_match else "DIFFERENT"
    )


# ==================================================
# BENCHMARK SUMMARY
# ==================================================

print("\n" + "=" * 65)
print("EMBEDDING BENCHMARK SUMMARY")
print("=" * 65)

print("Total tests:", len(validation_data))

print("Passed:", passed_count)

print("Failed:", len(validation_data) - passed_count)

print(
    "Average cosine similarity:",
    round(float(np.mean(similarities)), 8)
)

print(
    "Average inference latency:",
    round(float(np.mean(latencies)), 2),
    "ms"
)

print(
    "Minimum inference latency:",
    round(min(latencies), 2),
    "ms"
)

print(
    "Maximum inference latency:",
    round(max(latencies), 2),
    "ms"
)

print(
    "Exact ranking matches:",
    f"{ranking_matches}/{len(validation_data)}"
)

if passed_count != len(validation_data):

    raise RuntimeError(
        "Embedding numerical validation failed."
    )


# ==================================================
# DOCUMENT RETRIEVAL TEST
# ==================================================

print("\n" + "=" * 65)
print("FACTORYMIND AI - DOCUMENT RETRIEVAL TEST")
print("=" * 65)

question = (
    "How can overheating in industrial "
    "electric motors be prevented?"
)

print("\nQuestion:", question)

embedding, inference_ms = generate_embedding(question)

start = time.perf_counter()

scores, indices = index.search(
    embedding,
    TOP_K
)

retrieval_ms = (
    time.perf_counter() - start
) * 1000

print(
    "Embedding latency:",
    round(inference_ms, 2),
    "ms"
)

print(
    "FAISS retrieval latency:",
    round(retrieval_ms, 3),
    "ms"
)

for rank, (score, idx) in enumerate(
    zip(scores[0], indices[0]),
    start=1
):

    if idx < 0:
        continue

    item = metadata[int(idx)]

    print("\n" + "-" * 65)

    print("Rank:", rank)

    print("Source:", item.get("source"))

    print("Page:", item.get("page"))

    print("Similarity:", round(float(score), 4))

    print("Content:")

    print(item.get("text", "")[:500])


print("\n" + "=" * 65)
print("SUCCESS: EXECUTORCH EMBEDDING INFERENCE COMPLETED")
print("SUCCESS: FAISS DOCUMENT RETRIEVAL COMPLETED")
print("=" * 65)
