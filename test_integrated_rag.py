
import os

os.environ["TORCHAO_FORCE_SKIP_LOADING_SO_FILES"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import time
import torch

from embedding_engine import get_embedding_engine
from llm_engine import get_llm_engine


torch.set_num_threads(2)


def print_memory():

    with open("/proc/self/status", "r") as handle:

        for line in handle:

            if line.startswith(("VmRSS:", "VmHWM:")):

                print(line.strip())


print("=" * 65)
print("FACTORYMIND AI - INTEGRATED RAG TEST")
print("=" * 65)

start = time.perf_counter()

# Load both AI engines

print("\n1. Loading embedding engine...")

embedding_engine = get_embedding_engine()

print("\n2. Loading LLM engine...")

llm_engine = get_llm_engine()

print("\nProcess memory after initialization:")

print_memory()


# Test question

question = (
    "How can overheating in industrial "
    "electric motors be prevented?"
)

print("\n3. Retrieving relevant documents...")

retrieval_start = time.perf_counter()

documents = embedding_engine.retrieve(
    question,
    top_k=2
)

if not documents:

    raise RuntimeError("No documents retrieved")

retrieval_time = (
    time.perf_counter() - retrieval_start
)

context_parts = []

for number, doc in enumerate(documents, 1):

    # Limit each document to 150 Qwen tokens.

    text = llm_engine.truncate_text(
        doc["text"],
        max_tokens=150
    )

    context_parts.append(
        f"Document {number}\n"
        f"Source: {doc['source']}\n"
        f"Page: {doc['page']}\n"
        f"Content: {text}"
    )

    print(
        f"Document {number}: "
        f"{doc['source']} | "
        f"Page {doc['page']} | "
        f"Score {doc['score']:.4f}"
    )

context = "\n\n".join(context_parts)


# Build grounded RAG prompt

system_prompt = (
    "You are FactoryMind AI, an industrial "
    "documentation assistant. "
    "Answer using only the supplied documents. "
    "Do not invent technical specifications, "
    "maintenance procedures or safety thresholds. "
    "If the documents are insufficient, say so. "
    "Cite document numbers and page numbers. "
    "Keep the answer concise."
)

user_prompt = (
    f"DOCUMENTS:\n{context}\n\n"
    f"QUESTION:\n{question}\n\n"
    "Provide a short evidence-based answer."
)


# Generate answer

print("\n4. Generating RAG answer...")

answer = llm_engine.generate(
    user_prompt=user_prompt,
    system_prompt=system_prompt,
    max_new_tokens=96
)


# Display result

print("\n" + "=" * 65)
print("FACTORYMIND AI - RAG ANSWER")
print("=" * 65)

print("\nQuestion:", question)

print("\nAnswer:")

print(answer)

print("\nRetrieved sources:")

for number, doc in enumerate(documents, 1):

    print(
        f"[{number}] {doc['source']} "
        f"| Page {doc['page']}"
    )

print("\n" + "=" * 65)
print("PERFORMANCE SUMMARY")
print("=" * 65)

print(
    "Embedding + retrieval:",
    round(retrieval_time, 3),
    "seconds"
)

print(
    "LLM generation:",
    round(llm_engine.last_generation_time, 2),
    "seconds"
)

print(
    "Total execution:",
    round(time.perf_counter() - start, 2),
    "seconds"
)

print("\nProcess memory after inference:")

print_memory()

print("\nSUCCESS: INTEGRATED RAG TEST COMPLETED")
