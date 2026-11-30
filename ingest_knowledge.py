
import json
import re
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_DIR = BASE_DIR / "data" / "knowledge_base"
VECTOR_DIR = BASE_DIR / "data" / "vector_store"
EMBEDDING_DIR = BASE_DIR / "models" / "embeddings"

VECTOR_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------
# PDF EXTRACTION
# --------------------------------------------------

def extract_pdf_pages(pdf_path):

    print(f"\nReading: {pdf_path.name}")

    reader = PdfReader(str(pdf_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""
        text = clean_text(text)

        if text:
            pages.append({
                "source": pdf_path.name,
                "page": page_number,
                "text": text
            })

    return pages


# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------

def create_chunks(pages):

    chunks = []

    for page_data in pages:

        text = page_data["text"]

        start = 0

        while start < len(text):

            end = start + CHUNK_SIZE

            chunk_text = text[start:end].strip()

            if len(chunk_text) > 50:

                chunks.append({
                    "text": chunk_text,
                    "source": page_data["source"],
                    "page": page_data["page"]
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# --------------------------------------------------
# MAIN INGESTION
# --------------------------------------------------

def main():

    pdf_files = list(KNOWLEDGE_DIR.rglob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        print(f"Place your PDFs inside: {KNOWLEDGE_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF files.")

    all_pages = []

    for pdf_path in pdf_files:

        try:
            pages = extract_pdf_pages(pdf_path)
            all_pages.extend(pages)

            print(f"Extracted {len(pages)} pages.")

        except Exception as error:
            print(f"Failed to read {pdf_path.name}: {error}")

    chunks = create_chunks(all_pages)

    if not chunks:
        print("No readable text extracted from PDFs.")
        print("Scanned PDFs may require OCR.")
        return

    print(f"\nTotal chunks created: {len(chunks)}")

    # Load local embedding model after first download
    print("\nLoading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        cache_folder=str(EMBEDDING_DIR)
    )

    texts = [item["text"] for item in chunks]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Cosine similarity through normalized vectors
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(
        index,
        str(VECTOR_DIR / "factorymind.index")
    )

    # Save matching metadata
    metadata_path = VECTOR_DIR / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)

    print("\n================================")
    print("FACTORYMIND INGESTION COMPLETE")
    print("================================")
    print(f"PDF files: {len(pdf_files)}")
    print(f"Pages extracted: {len(all_pages)}")
    print(f"Chunks indexed: {len(chunks)}")
    print(f"Vector dimension: {dimension}")
    print(f"Index: {VECTOR_DIR / 'factorymind.index'}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
