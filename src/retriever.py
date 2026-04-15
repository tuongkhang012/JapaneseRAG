import json
import math
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Dict, List, Optional

import faiss
import numpy as np

from src.embedder import Embedder


_JP_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff々ー]+")
_EN_RE = re.compile(r"[a-z0-9]+")


class Retriever:
    """
    Hybrid retriever with:
    1) dense retrieval (FAISS + embedding)
    2) sparse retrieval (BM25-like lexical scoring)
    3) fusion (RRF)
    4) optional reranking
    5) context filtering for generation
    """

    def __init__(
        self,
        index_path: str = "./artifact/faiss.index",
        metadata_path: str = "./artifact/chunk_metadata.json",
        reranker_model_name: Optional[str] = "BAAI/bge-reranker-v2-m3",
        use_reranker: bool = True,
    ):
        self.index = faiss.read_index(index_path)

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.embedder = Embedder()
        self.use_reranker = use_reranker
        self.reranker = self._load_reranker(reranker_model_name) if use_reranker else None

        self._build_sparse_index()

    # BASIC FUNCTIONS
    def search(
        self,
        query: str,
        top_k: int = 4,
        dense_k: int = 20,
        sparse_k: int = 20,
        candidate_k: int = 12,
        max_chars: int = 1800,
    ) -> List[Dict]:

        pipeline = self.retrieve(
            query=query,
            top_k=top_k,
            dense_k=dense_k,
            sparse_k=sparse_k,
            candidate_k=candidate_k,
            max_chars=max_chars,
        )
        return pipeline["selected"]

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        dense_k: int = 20,
        sparse_k: int = 20,
        candidate_k: int = 12,
        max_chars: int = 1800,
    ) -> Dict[str, List[Dict]]:

        dense_results = self._dense_search(query, top_k=dense_k)
        sparse_results = self._sparse_search(query, top_k=sparse_k)
        fused_results = self._rrf_fuse(dense_results, sparse_results, top_k=candidate_k)
        reranked_results = self._rerank(query, fused_results)
        selected = self._context_filter(
            query=query,
            reranked_results=reranked_results,
            top_k=top_k,
            max_chars=max_chars,
        )

        return {
            "dense": dense_results,
            "sparse": sparse_results,
            "fused": fused_results,
            "reranked": reranked_results,
            "selected": selected,
        }

    # DENSE RETRIEVAL - FAISS
    def _dense_search(self, query: str, top_k: int = 20) -> List[Dict]:
        query_vec = self.embedder.encode_query(query)
        query_vec = np.array([query_vec], dtype=np.float32) # Cast to float for FAISS

        scores, indices = self.index.search(query_vec, top_k) # D: distance (query x k), I: indices, missing = -1

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx == -1:
                continue
            chunk = self.metadata[idx]
            results.append({
                "rank": rank,
                "dense_score": float(score),
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"],
                "source": chunk["source"],
                "text": chunk["text"],
                "char_count": chunk["char_count"],
                "index_id": idx,
            })
        return results

    # SPARSE RETRIEVAL - Light-weight BM-25 - similar to TF-IDF
    def _build_sparse_index(self) -> None:
        self.doc_lengths: List[int] = []
        self.doc_token_sets: List[set] = []
        self.inverted_index: Dict[str, List[tuple[int, int]]] = defaultdict(list)
        self.num_docs = len(self.metadata) # How much chunks

        for idx, chunk in enumerate(self.metadata):
            tokens = self._tokenize(chunk["text"])
            counts = Counter(tokens)
            doc_len = sum(counts.values())

            self.doc_lengths.append(doc_len) # List of chunk length
            self.doc_token_sets.append(set(counts.keys()))

            for term, tf in counts.items():
                # For each term, append the chunk index and freq of the term in the chunk
                self.inverted_index[term].append((idx, tf))

        self.avg_doc_len = sum(self.doc_lengths) / max(1, self.num_docs)

    def _sparse_search(self, query: str, top_k: int = 20, k1: float = 1.5, b: float = 0.75) -> List[Dict]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = defaultdict(float)
        query_terms = Counter(query_tokens)

        for term, qtf in query_terms.items():
            postings = self.inverted_index.get(term, []) # Find the term matches with the query
            if not postings:
                continue

            df = len(postings)
            idf = math.log(1 + (self.num_docs - df + 0.5) / (df + 0.5)) # IDF = log(1 + (N - df + 0.5) / (df + 0.5))

            for doc_id, tf in postings:
                dl = self.doc_lengths[doc_id]
                denom = tf + k1 * (1 - b + b * dl / max(self.avg_doc_len, 1e-8))
                scores[doc_id] += idf * ((tf * (k1 + 1)) / max(denom, 1e-8)) * qtf

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for rank, (idx, score) in enumerate(ranked, start=1):
            chunk = self.metadata[idx]
            results.append({
                "rank": rank,
                "sparse_score": float(score),
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"],
                "source": chunk["source"],
                "text": chunk["text"],
                "char_count": chunk["char_count"],
                "index_id": idx,
            })
        return results

    # RRF (Reciprocal Rank Fusion) FUSION
    def _rrf_fuse(
        self,
        dense_results: List[Dict],
        sparse_results: List[Dict],
        top_k: int = 12,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> List[Dict]:
        fused = {}

        for result in dense_results:
            idx = result["index_id"]
            fused.setdefault(idx, self._base_record(result))
            fused[idx]["dense_score"] = result.get("dense_score", 0.0)
            fused[idx]["rrf_score"] += dense_weight / (rrf_k + result["rank"])

        for result in sparse_results:
            idx = result["index_id"]
            fused.setdefault(idx, self._base_record(result))
            fused[idx]["sparse_score"] = result.get("sparse_score", 0.0)
            fused[idx]["rrf_score"] += sparse_weight / (rrf_k + result["rank"])

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]
        for rank, item in enumerate(ranked, start=1):
            item["rank"] = rank
        return ranked

    # RERANKER
    def _load_reranker(self, model_name: Optional[str]):
        if not model_name:
            return None

        try:
            from sentence_transformers import CrossEncoder
            return CrossEncoder(model_name)
        except Exception:
            return None

    def _rerank(self, query: str, fused_results: List[Dict]) -> List[Dict]:
        if not fused_results:
            return []

        if self.reranker is not None:
            print("Using cross-encoder reranker...")
            try:
                pairs = [[query, item["text"]] for item in fused_results]
                scores = self.reranker.predict(pairs)
                for item, score in zip(fused_results, scores):
                    item["rerank_score"] = float(score)
                # Sort the chunks again in the new rerank score
                return sorted(fused_results, key=lambda x: x["rerank_score"], reverse=True)
            except Exception:
                pass

        print("Reranker failed or not available, using fallback heuristic...")
        # Fallback heuristic reranker
        query_tokens = set(self._tokenize(query))
        query_norm = self._normalize_text(query)

        for item in fused_results: # For each chunk:
            idx = item["index_id"]
            doc_tokens = self.doc_token_sets[idx]
            # Token overlap query and chunk, normalized by query length to avoid bias towards longer chunks
            overlap = len(query_tokens & doc_tokens) / max(len(query_tokens), 1)
            # If the query is literally a substring of the chunk
            exact_phrase = 1.0 if query_norm and query_norm in self._normalize_text(item["text"]) else 0.0
            # Boost for first few pages since it's more packed with summaries
            page_boost = 0.05 if item["page_number"] <= 15 else 0.0

            item["rerank_score"] = (
                0.60 * item.get("rrf_score", 0.0)
                + 0.30 * overlap
                + 0.10 * exact_phrase
                + page_boost
            )

        return sorted(fused_results, key=lambda x: x["rerank_score"], reverse=True)

    # CONTEXT FILTERING
    def _context_filter(
        self,
        query: str,
        reranked_results: List[Dict],
        top_k: int = 4,
        max_chars: int = 1800,
        max_per_page: int = 2,
        top_score_ratio: float = 0.65,
    ) -> List[Dict]:
        if not reranked_results:
            return []

        query_tokens = set(self._tokenize(query))
        top_score = reranked_results[0]["rerank_score"] # Highest scored chunk

        selected = [] # Filtered chunks
        used_pages = defaultdict(int) # Number of chunks selected from each page
        total_chars = 0 # Total characters in the selected chunks

        for item in reranked_results:
            score = item["rerank_score"]
            # If score getting too low
            if selected and score < top_score * top_score_ratio:
                break

            idx = item["index_id"]
            overlap = len(query_tokens & self.doc_token_sets[idx]) / max(len(query_tokens), 1)
            # If there's no overlap, and we already have some selected chunks, skip this one
            if overlap == 0 and selected:
                continue

            # Limit the number of chunks from the same page to avoid redundancy
            if used_pages[item["page_number"]] >= max_per_page:
                continue

            # Avoid near-duplicate chunks
            if self._is_near_duplicate(item, selected):
                continue

            # Not exceeding max character limit for the final context
            if total_chars + item["char_count"] > max_chars and selected:
                continue

            selected.append(item)
            used_pages[item["page_number"]] += 1
            total_chars += item["char_count"]

            if len(selected) >= top_k:
                break

        if not selected:
            selected = reranked_results[:top_k]

        return selected

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into a mix of English words and Japanese character n-grams.
        For English, we use simple word tokens.
        For Japanese, we create character bigrams and trigrams to capture more context.
        """
        text = self._normalize_text(text)

        tokens = _EN_RE.findall(text)

        for seq in _JP_RE.findall(text):
            if len(seq) == 1:
                tokens.append(seq)
                continue

            tokens.extend(seq[i:i + 2] for i in range(len(seq) - 1))
            if len(seq) >= 3:
                tokens.extend(seq[i:i + 3] for i in range(len(seq) - 2))

        return tokens

    @staticmethod
    def _normalize_text(text: str) -> str:
        """
        Lowercase and remove all whitespace.
        """
        text = text.lower()
        text = re.sub(r"\s+", "", text)
        return text

    @staticmethod
    def _base_record(result: Dict) -> Dict:
        """
        Initialize a base record for a chunk with default scores.
        """
        return {
            "chunk_id": result["chunk_id"],
            "page_number": result["page_number"],
            "source": result["source"],
            "text": result["text"],
            "char_count": result["char_count"],
            "index_id": result["index_id"],
            "dense_score": 0.0,
            "sparse_score": 0.0,
            "rrf_score": 0.0,
            "rerank_score": 0.0,
        }

    def _is_near_duplicate(self, candidate: Dict, selected: List[Dict], threshold: float = 0.90) -> bool:
        """
        Check if the candidate chunk is a near-duplicate of any already selected chunk using SequenceMatcher.
        """
        candidate_text = self._normalize_text(candidate["text"][:250])
        for item in selected:
            compare_text = self._normalize_text(item["text"][:250])
            ratio = SequenceMatcher(None, candidate_text, compare_text).ratio()
            if ratio >= threshold:
                return True
        return False
