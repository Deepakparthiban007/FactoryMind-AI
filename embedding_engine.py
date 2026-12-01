
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCHAO_FORCE_SKIP_LOADING_SO_FILES"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import time
import threading
import torch
import numpy as np
import faiss

from pathlib import Path
from transformers import AutoTokenizer
from executorch.runtime import Runtime


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "embeddings_executorch"

VECTOR_DIR = BASE_DIR / "data" / "vector_store"


class EmbeddingEngine:

    def __init__(self):

        self.lock = threading.RLock()

        self.model_loaded = False

        self.model_dir = MODEL_DIR

        self.max_seq_length = 256

        self.embedding_dim = 384

        self.tokenizer = None
        self.program = None
        self.method = None
        self.index = None
        self.metadata = None

        self.load_resources()

    # ==============================================
    # LOAD RESOURCES
    # ==============================================

    def load_resources(self):

        print("[Embedding] Loading local resources...")

        start = time.perf_counter()

        model_path = self.model_dir / "model.pte"

        config_path = (
            self.model_dir / "embedding_config.json"
        )

        index_path = VECTOR_DIR / "factorymind.index"

        metadata_path = VECTOR_DIR / "metadata.json"

        for path in [
            model_path,
            config_path,
            index_path,
            metadata_path
        ]:

            if not path.exists():
                raise FileNotFoundError(path)

        with config_path.open(
            "r", encoding="utf-8"
        ) as handle:

            config = json.load(handle)

        self.max_seq_length = int(
            config["max_seq_length"]
        )

        self.embedding_dim = int(
            config["embedding_dimension"]
        )

        # Load local tokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True
        )

        # Load ExecuTorch model

        self.runtime = Runtime.get()

        self.program = self.runtime.load_program(
            str(model_path)
        )

        self.method = self.program.load_method(
            "forward"
        )

        # Load FAISS database

        self.index = faiss.read_index(
            str(index_path)
        )

        faiss.omp_set_num_threads(2)

        with metadata_path.open(
            "r", encoding="utf-8"
        ) as handle:

            self.metadata = json.load(handle)

        if isinstance(self.metadata, dict):

            self.metadata = self.metadata.get(
                "chunks",
                self.metadata.get("metadata", [])
            )

        if self.index.ntotal != len(self.metadata):

            raise RuntimeError(
                "FAISS index and metadata size mismatch"
            )

        if self.index.d != self.embedding_dim:

            raise RuntimeError(
                "Embedding dimension mismatch"
            )

        self.model_loaded = True

        print("[Embedding] Model loaded successfully")

        print(
            "[Embedding] Knowledge chunks:",
            self.index.ntotal
        )

        print(
            "[Embedding] Initialization:",
            round(time.perf_counter() - start, 3),
            "seconds"
        )

    # ==============================================
    # GENERATE EMBEDDING
    # ==============================================

    def encode(self, text):

        if not isinstance(text, str) or not text.strip():

            raise ValueError("Input text is empty")

        with self.lock:

            tokens = self.tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt"
            )

            input_ids = tokens["input_ids"].long()

            attention_mask = tokens[
                "attention_mask"
            ].long()

            token_type_ids = tokens.get(
                "token_type_ids",
                torch.zeros_like(input_ids)
            ).long()

            with torch.no_grad():

                outputs = self.method.execute([
                    input_ids,
                    attention_mask,
                    token_type_ids
                ])

            embedding = (
                outputs[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
                .copy()
            )

            if embedding.shape != (
                1, self.embedding_dim
            ):

                raise RuntimeError(
                    f"Invalid embedding shape: "
                    f"{embedding.shape}"
                )

            if not np.isfinite(embedding).all():

                raise RuntimeError(
                    "Embedding contains invalid values"
                )

            return np.ascontiguousarray(embedding)

    # ==============================================
    # RETRIEVE DOCUMENTS
    # ==============================================

    def retrieve(self, query, top_k=3):

        top_k = max(
            1, min(int(top_k), self.index.ntotal)
        )

        with self.lock:

            embedding = self.encode(query)

            scores, indices = self.index.search(
                embedding,
                top_k
            )

            documents = []

            for score, idx in zip(
                scores[0],
                indices[0]
            ):

                idx = int(idx)

                if idx < 0 or idx >= len(self.metadata):
                    continue

                item = self.metadata[idx]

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

                documents.append({
                    "index": idx,
                    "text": text,
                    "source": source,
                    "page": page,
                    "score": float(score)
                })

            return documents


# ==================================================
# SHARED ENGINE
# ==================================================

_engine = None

_engine_lock = threading.Lock()


def get_embedding_engine():

    global _engine

    with _engine_lock:

        if _engine is None:

            _engine = EmbeddingEngine()

        return _engine


# ==================================================
# STANDALONE TEST
# ==================================================

if __name__ == "__main__":

    torch.set_num_threads(2)

    engine = get_embedding_engine()

    question = (
        "What causes defects in metal casting?"
    )

    print("\nQuestion:", question)

    start = time.perf_counter()

    documents = engine.retrieve(
        question,
        top_k=3
    )

    elapsed = time.perf_counter() - start

    for number, doc in enumerate(documents, 1):

        print("\n" + "-" * 60)

        print("Rank:", number)
        print("Source:", doc["source"])
        print("Page:", doc["page"])
        print("Score:", round(doc["score"], 4))
        print("Content:", doc["text"][:400])

    print("\nRetrieval time:", round(elapsed, 3), "s")

    print("SUCCESS: Embedding engine working")
