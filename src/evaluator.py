import math
import re
from typing import Dict, List


def normalize_text(text: str) -> str:
    """
    Remove whitespace and lowercase the text for consistent keyword matching.
    """
    text = text.lower()
    text = text.replace("％", "%").replace("．", ".").replace("，", ",")
    text = re.sub(r"\s+", "", text)
    return text


def strip_sources(text: str) -> str:
    """
    Remove source citations from the generated answer to avoid false positives in keyword matching.
    """
    if "\n\n出典:" in text:
        return text.split("\n\n出典:", 1)[0].strip()
    return text.strip()


def _dedup_pages(retrieved_chunks: List[Dict], k: int) -> List[int]:
    """
    Helper function to extract unique page numbers from the top-k retrieved chunks
    (since top-k chunks may come from the same page), preserving order.
    """
    pages: List[int] = []
    seen = set()
    for chunk in retrieved_chunks[:k]:
        page = chunk["page_number"]
        if page not in seen:
            seen.add(page)
            pages.append(page)
    return pages


def _is_numeric_keyword(keyword: str) -> bool:
    """
    To check if the keyword is a number (like "27.2兆円")
    """
    return any(ch.isdigit() for ch in keyword)


def _keyword_in_text(answer: str, keyword: str) -> bool:
    norm_answer = normalize_text(strip_sources(answer))
    norm_keyword = normalize_text(keyword)

    if not norm_keyword:
        return False

    if not _is_numeric_keyword(norm_keyword):
        return norm_keyword in norm_answer

    # Prevent false positives such as 27.2兆円 matching 227.2兆円.
    pattern = rf"(?<![0-9０-９]){re.escape(norm_keyword)}(?![0-9０-９])"
    return re.search(pattern, norm_answer) is not None


def hit_at_k(retrieved_chunks: List[Dict], expected_pages: List[int], k: int) -> float:
    """
    Returns 1.0 if any of the top-k retrieved chunks come from the expected pages, else 0.0.
    """
    pages = {chunk["page_number"] for chunk in retrieved_chunks[:k]}
    return 1.0 if any(page in pages for page in expected_pages) else 0.0


def precision_at_k(retrieved_chunks: List[Dict], expected_pages: List[int], k: int) -> float:
    """
    Returns the proportion of the top-k retrieved chunks that come from the expected pages.
    """
    expected = set(expected_pages)
    ranked_pages = _dedup_pages(retrieved_chunks, k)
    if not ranked_pages:
        return 0.0
    relevant = sum(1 for page in ranked_pages if page in expected)
    return relevant / len(ranked_pages)


def recall_at_k(retrieved_chunks: List[Dict], expected_pages: List[int], k: int) -> float:
    """
    Returns the proportion of expected pages that are represented in the top-k retrieved chunks.
    """
    if not expected_pages:
        return 0.0
    pages = {chunk["page_number"] for chunk in retrieved_chunks[:k]}
    relevant_found = sum(1 for page in expected_pages if page in pages)
    return relevant_found / len(set(expected_pages))


def mrr_at_k(retrieved_chunks: List[Dict], expected_pages: List[int], k: int) -> float:
    """
    Mean Reciprocal Rank at k - mean of the rank of the first relevant chunk in the top-k retrieved chunks.
    """
    for rank, chunk in enumerate(retrieved_chunks[:k], start=1):
        if chunk["page_number"] in expected_pages:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_chunks: List[Dict], expected_pages: List[int], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain at k - accounts for the position of relevant chunks in the top-k retrieved chunks.
    """
    expected = set(expected_pages) # 2 [3, 4]
    ranked_pages = _dedup_pages(retrieved_chunks, k) # [3, 10, 4, 20]

    dcg = 0.0
    for rank, page in enumerate(ranked_pages, start=1):
        rel = 1.0 if page in expected else 0.0
        dcg += rel / math.log2(rank + 1)

    ideal_count = min(k, len(expected)) # 2
    if ideal_count == 0:
        return 0.0

    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg > 0 else 0.0


def keyword_coverage(answer: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    matched = sum(1 for keyword in keywords if _keyword_in_text(answer, keyword))
    return matched / len(keywords)


def all_keywords_hit(answer: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    return 1.0 if all(_keyword_in_text(answer, keyword) for keyword in keywords) else 0.0


def any_keyword_hit(answer: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    return 1.0 if any(_keyword_in_text(answer, keyword) for keyword in keywords) else 0.0


def citation_hit(answer: str, expected_pages: List[int]) -> float:
    cited_pages = set(int(x) for x in re.findall(r"page\s+(\d+)", answer.lower()))
    if not cited_pages:
        return 0.0
    return 1.0 if any(page in cited_pages for page in expected_pages) else 0.0