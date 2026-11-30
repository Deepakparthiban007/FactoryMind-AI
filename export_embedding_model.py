
import os
import time
import json
import shutil
from pathlib import Path

# Offline execution
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer
from sentence_transformers import SentenceTransformer

from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
    XnnpackPartitioner
)
from executorch.runtime import Runtime


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = (
    BASE_DIR
    / "models"
    / "embeddings"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
    / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)

OUTPUT_DIR = (
    BASE_DIR / "models" / "embeddings_executorch"
)

PTE_PATH = OUTPUT_DIR / "model.pte"

MAX_SEQ_LEN = 256
EMBEDDING_DIM = 384

torch.set_num_threads(4)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# EMBEDDING MODEL WRAPPER
# ==================================================

class MiniLMEmbeddingModel(nn.Module):

    def __init__(self, transformer):

        super().__init__()
        self.transformer = transformer

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids
    ):

        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=False
        )

        token_embeddings = outputs[0]

        # Attention-mask mean pooling
        mask = attention_mask.unsqueeze(-1).to(
            token_embeddings.dtype
        )

        summed_embeddings = torch.sum(
            token_embeddings * mask,
            dim=1
        )

        token_count = torch.sum(
            mask,
            dim=1
        ).clamp(min=1e-9)

        sentence_embeddings = (
            summed_embeddings / token_count
        )

        # L2 normalization
        sentence_embeddings = F.normalize(
            sentence_embeddings,
            p=2,
            dim=1
        )

        return sentence_embeddings


# ==================================================
# TOKENIZATION
# ==================================================

def prepare_inputs(tokenizer, text):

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

    return (
        input_ids,
        attention_mask,
        token_type_ids
    )


# ==================================================
# MAIN EXPORT
# ==================================================

def main():

    print("=" * 65)
    print("FACTORYMIND AI - EMBEDDING MODEL EXPORT")
    print("=" * 65)

    print("PyTorch:", torch.__version__)
    print("Source:", MODEL_DIR)
    print("Destination:", OUTPUT_DIR)
    print("Backend: XNNPACK")
    print("Precision: FP32")
    print("Sequence length:", MAX_SEQ_LEN)
    print("Embedding dimension:", EMBEDDING_DIM)

    if not (MODEL_DIR / "model.safetensors").exists():

        raise FileNotFoundError(
            "MiniLM model weights not found"
        )

    # --------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------

    print("\n1. Loading local tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    # --------------------------------------------------
    # Load original transformer
    # --------------------------------------------------

    print("\n2. Loading MiniLM transformer...")

    transformer = AutoModel.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        attn_implementation="eager"
    )

    transformer = transformer.float().eval()

    model = MiniLMEmbeddingModel(
        transformer
    ).eval()

    # --------------------------------------------------
    # Reference model
    # --------------------------------------------------

    print("\n3. Loading reference SentenceTransformer...")

    reference_model = SentenceTransformer(
        str(MODEL_DIR),
        local_files_only=True,
        device="cpu"
    )

    reference_model.max_seq_length = MAX_SEQ_LEN

    # --------------------------------------------------
    # Example input
    # --------------------------------------------------

    example_text = (
        "How can motor overheating be prevented "
        "in industrial machines?"
    )

    example_inputs = prepare_inputs(
        tokenizer,
        example_text
    )

    print("\n4. Testing PyTorch wrapper...")

    with torch.no_grad():

        output = model(*example_inputs)

    print("Output shape:", tuple(output.shape))
    print("Embedding norm:", output.norm(dim=1).item())

    assert output.shape == (1, EMBEDDING_DIM)

    # --------------------------------------------------
    # Export to ExecuTorch
    # --------------------------------------------------

    print("\n5. Exporting model...")

    export_start = time.perf_counter()

    with torch.no_grad():

        exported_program = torch.export.export(
            model,
            example_inputs,
            strict=False
        )

        edge_program = to_edge_transform_and_lower(
            exported_program,
            partitioner=[
                XnnpackPartitioner()
            ]
        )

        executorch_program = edge_program.to_executorch()

    with open(PTE_PATH, "wb") as f:

        f.write(executorch_program.buffer)

    export_time = time.perf_counter() - export_start

    print("Export completed.")
    print("Export time:", round(export_time, 2), "seconds")

    print(
        "Model size:",
        round(PTE_PATH.stat().st_size / 1024**2, 2),
        "MiB"
    )

    # --------------------------------------------------
    # Copy tokenizer files
    # --------------------------------------------------

    print("\n6. Saving tokenizer files...")

    tokenizer.save_pretrained(str(OUTPUT_DIR))

    for filename in [
        "config.json",
        "sentence_bert_config.json",
        "modules.json"
    ]:

        source = MODEL_DIR / filename

        if source.exists():

            shutil.copy2(
                source,
                OUTPUT_DIR / filename
            )

    # --------------------------------------------------
    # Save runtime configuration
    # --------------------------------------------------

    runtime_config = {
        "model_name": "all-MiniLM-L6-v2",
        "backend": "XNNPACK",
        "precision": "float32",
        "max_seq_length": MAX_SEQ_LEN,
        "embedding_dimension": EMBEDDING_DIM,
        "pooling": "mean",
        "normalize_embeddings": True,
        "input_order": [
            "input_ids",
            "attention_mask",
            "token_type_ids"
        ]
    }

    with open(
        OUTPUT_DIR / "embedding_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(runtime_config, f, indent=4)

    # --------------------------------------------------
    # Load exported model
    # --------------------------------------------------

    print("\n7. Loading exported ExecuTorch model...")

    runtime = Runtime.get()

    program = runtime.load_program(
        str(PTE_PATH)
    )

    method = program.load_method("forward")

    # --------------------------------------------------
    # Numerical equivalence tests
    # --------------------------------------------------

    test_questions = [

        "How can motor overheating be prevented?",

        "What causes defects in metal casting?",

        "Explain preventive maintenance of CNC machines.",

        "How do industrial bearings fail?",

        "What is quality inspection?"

    ]

    print("\n8. Comparing embedding accuracy...")
    print("-" * 65)

    all_passed = True

    validation_results = []

    for question in test_questions:

        inputs = prepare_inputs(
            tokenizer,
            question
        )

        reference = reference_model.encode(
            [question],
            convert_to_tensor=True,
            normalize_embeddings=True
        ).cpu().float()

        start = time.perf_counter()

        result = method.execute(
            list(inputs)
        )[0]

        inference_ms = (
            time.perf_counter() - start
        ) * 1000

        result = result.detach().cpu().float()

        if result.shape != (1, EMBEDDING_DIM):

            raise RuntimeError(
                f"Unexpected shape: {result.shape}"
            )

        cosine_similarity = F.cosine_similarity(
            reference,
            result,
            dim=1
        ).item()

        max_error = torch.max(
            torch.abs(reference - result)
        ).item()

        embedding_norm = result.norm(dim=1).item()

        passed = (
            cosine_similarity >= 0.999
            and abs(embedding_norm - 1.0) < 1e-4
        )

        all_passed = all_passed and passed

        print("\nQuestion:", question)
        print("Cosine similarity:", cosine_similarity)
        print("Maximum absolute error:", max_error)
        print("Embedding norm:", embedding_norm)
        print("Inference time:", round(inference_ms, 2), "ms")
        print("Status:", "PASS" if passed else "FAIL")

        validation_results.append({
            "question": question,
            "cosine_similarity": cosine_similarity,
            "max_absolute_error": max_error,
            "embedding_norm": embedding_norm,
            "inference_time_ms": inference_ms,
            "passed": passed,
            "reference_embedding": reference.tolist()[0]
        })

    # --------------------------------------------------
    # Save validation results
    # --------------------------------------------------

    with open(
        OUTPUT_DIR / "validation_results.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            validation_results,
            f,
            indent=4
        )

    print("\n" + "=" * 65)

    if all_passed:

        print("SUCCESS: EXECUTORCH EMBEDDING EXPORT")
        print("All embedding equivalence tests passed.")

    else:

        print("WARNING: Embedding validation failed.")
        print("Do not deploy this model yet.")

    print("=" * 65)

    print("\nGenerated files:")

    for file in OUTPUT_DIR.iterdir():

        if file.is_file():

            print(
                file.name,
                "-",
                round(file.stat().st_size / 1024**2, 3),
                "MiB"
            )


if __name__ == "__main__":

    main()
