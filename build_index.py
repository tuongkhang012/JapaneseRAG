import json
from pathlib import Path

import faiss
import numpy as np

from src.embedder import Embedder

CHUNKS_PATH = Path("artifact/chunks.json")
EMBEDDINGS_PATH = Path("artifact/embeddings.npy")
INDEX_PATH = Path("artifact/faiss.index")
METADATA_PATH = Path("artifact/chunk_metadata.json")


def main():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not chunks:
        raise ValueError("No chunks found.")

    texts = [chunk["text"] for chunk in chunks]

    # Embed the chunk
    embedder = Embedder()
    embeddings = embedder.encode_texts(texts)

    # Convert to float32 for FAISS
    embeddings = np.array(embeddings, dtype=np.float32)

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim) # Inner product on normalized vector, similar to cosine similarity
    index.add(embeddings)

    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    faiss.write_index(index, str(INDEX_PATH))

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Indexed {len(chunks)} chunks")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"FAISS dimension: {dim}")
    print(f"Saved embeddings to: {EMBEDDINGS_PATH}")
    print(f"Saved index to: {INDEX_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    main()