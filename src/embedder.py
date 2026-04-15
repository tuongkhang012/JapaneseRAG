from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List


class Embedder:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-base"):
        self.model = SentenceTransformer(model_name)

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        passages = [f"passage: {text}" for text in texts]
        return self.model.encode(
            passages,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    def encode_query(self, query: str) -> np.ndarray:
        queries = [f"query: {query}"]
        return self.model.encode(
            queries,
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]