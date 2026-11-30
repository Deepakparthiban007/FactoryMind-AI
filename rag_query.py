
import json
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from optimum.executorch import ExecuTorchModelForCausalLM


# ==================================================
# FACTORYMIND AI - CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

VECTOR_DIR = BASE_DIR / "data" / "vector_store"
INDEX_PATH = VECTOR_DIR / "factorymind.index"
METADATA_PATH = VECTOR_DIR / "metadata.json"

EMBEDDING_DIR = BASE_DIR / "models" / "embeddings"
LLM_DIR = BASE_DIR / "models" / "llm"

TOP_K = 5
MAX_SEQ_LEN = 2048


# ==================================================
# CHECK REQUIRED FILES
# ==================================================

print("\nChecking FactoryMind files...")

for path in [INDEX_PATH, METADATA_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

if not LLM_DIR.exists():
    raise FileNotFoundError(f"LLM folder not found: {LLM_DIR}")


# ==================================================
# LOAD FAISS DATABASE
# ==================================================

print("\nLoading FactoryMind knowledge database...")

index = faiss.read_index(str(INDEX_PATH))

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

if isinstance(metadata, dict):
    metadata = metadata.get(
        "chunks",
        metadata.get("metadata", [])
    )

if not metadata:
    raise ValueError("No metadata chunks found.")

if index.ntotal != len(metadata):
    raise ValueError(
        f"FAISS contains {index.ntotal} vectors, "
        f"but metadata contains {len(metadata)} chunks."
    )

print("Knowledge database loaded.")
print("Total indexed chunks:", index.ntotal)


# ==================================================
# LOAD EMBEDDING MODEL FROM HUGGING FACE CACHE
# ==================================================

print("\nLoading embedding model...")

MODEL_CACHE_DIR = (
    EMBEDDING_DIR /
    "models--sentence-transformers--all-MiniLM-L6-v2"
)

SNAPSHOT_DIR = MODEL_CACHE_DIR / "snapshots"

if not SNAPSHOT_DIR.exists():
    raise FileNotFoundError(
        f"Embedding snapshots not found: {SNAPSHOT_DIR}"
    )

snapshot_dirs = sorted([
    folder for folder in SNAPSHOT_DIR.iterdir()
    if folder.is_dir() and (folder / "modules.json").exists()
])

if not snapshot_dirs:
    raise FileNotFoundError(
        "No valid embedding model snapshot found. "
        "Check whether the model download is complete."
    )

# Select the most recently modified snapshot
actual_model_path = max(
    snapshot_dirs,
    key=lambda folder: folder.stat().st_mtime
)

print("Embedding model path:", actual_model_path)

embedding_model = SentenceTransformer(
    str(actual_model_path),
    local_files_only=True
)

print("Embedding model loaded successfully.")


# ==================================================
# LOAD QWEN EXECUTORCH MODEL
# ==================================================

print("\nLoading local Qwen ExecuTorch model...")

tokenizer = AutoTokenizer.from_pretrained(
    str(LLM_DIR),
    local_files_only=True
)

model = ExecuTorchModelForCausalLM.from_pretrained(
    str(LLM_DIR),
    export=False
)

print("Qwen model loaded successfully.")


# ==================================================
# DOCUMENT RETRIEVAL
# ==================================================

def retrieve_documents(question):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        TOP_K
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0 or idx >= len(metadata):
            continue

        item = metadata[idx]

        text = (
            item.get("text")
            or item.get("chunk_text")
            or item.get("content")
            or ""
        )

        source = (
            item.get("source")
            or item.get("source_file")
            or item.get("filename")
            or "Unknown document"
        )

        page = item.get(
            "page",
            item.get("page_number", "Unknown")
        )

        if not text.strip():
            continue

        results.append({
            "text": text,
            "source": source,
            "page": page,
            "score": float(score)
        })

    return results


# ==================================================
# QWEN ANSWER GENERATION
# ==================================================

def generate_answer(question, documents):

    if not documents:
        print("\nNo relevant document chunks found.")
        return

    context_parts = []

    for i, doc in enumerate(documents, start=1):

        context_parts.append(
            f"""
DOCUMENT {i}
Source: {doc['source']}
Page: {doc['page']}

Content:
{doc['text']}
"""
        )

    context = "\n".join(context_parts)

    prompt = f"""
You are FactoryMind AI, an industrial maintenance
and manufacturing documentation assistant.

Answer using only the supplied document context.

RULES:
1. Never invent machine specifications or measurements.
2. Never invent maintenance intervals or safety values.
3. If the answer is absent, say it was not found
   in the supplied documents.
4. Separate documented facts from interpretation.
5. Do not present general suggestions as manufacturer-
   approved procedures.
6. Mention source document and page number.
7. Keep the answer concise and practical.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    print("\nGenerating answer with Qwen...")

    response = model.text_generation(
        tokenizer=tokenizer,
        prompt=prompt,
        max_seq_len=MAX_SEQ_LEN
    )

    if isinstance(response, dict):
        response = response.get(
            "generated_text",
            str(response)
        )

    print("\n" + "=" * 65)
    print("FACTORYMIND AI - ANSWER")
    print("=" * 65)
    print(response)

    print("\n" + "=" * 65)
    print("RETRIEVED SOURCES")
    print("=" * 65)

    for i, doc in enumerate(documents, start=1):
        print(
            f"{i}. {doc['source']} | "
            f"Page: {doc['page']} | "
            f"Similarity: {doc['score']:.4f}"
        )


# ==================================================
# MAIN INTERACTIVE LOOP
# ==================================================

def main():

    print("\n" + "=" * 65)
    print("FACTORYMIND AI - LOCAL RAG ASSISTANT")
    print("=" * 65)

    print("Knowledge chunks:", index.ntotal)
    print("Retrieval count:", TOP_K)
    print("LLM: Qwen2.5-0.5B ExecuTorch")
    print("\nAsk questions about your factory documents.")
    print("Type 'exit' to close.")

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Closing FactoryMind AI.")
            break

        if not question:
            continue

        try:

            documents = retrieve_documents(question)

            print("\nRetrieved document chunks:")

            for i, doc in enumerate(documents, start=1):
                print(
                    f"{i}. {doc['source']} | "
                    f"Page: {doc['page']} | "
                    f"Score: {doc['score']:.4f}"
                )

            generate_answer(question, documents)

        except Exception as error:
            print("\nQuery error:", error)


if __name__ == "__main__":
    main()
