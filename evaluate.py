import json
from pathlib import Path
from tqdm import tqdm

from src.evaluator import (
    all_keywords_hit,
    any_keyword_hit,
    citation_hit,
    hit_at_k,
    keyword_coverage,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.generator import Generator, append_sources
from src.prompts import build_prompt
from src.retriever import Retriever

TEST_CASES_PATH = Path("artifact/test_cases.json")
OUTPUT_PATH = Path("artifact/evaluation_results.json")
SUMMARY_PATH = Path("artifact/evaluation_summary.json")


def main():
    with open(TEST_CASES_PATH, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    retriever = Retriever()
    generator = Generator(model_name="llama3.1")

    results = []

    summary = {
        "num_cases": len(test_cases),
        "retrieval": {key: 0.0 for key in ["Hit@1", "Hit@3", "Hit@5", "Precision@3", "Recall@3", "Recall@5", "MRR@5", "nDCG@5"]},
        "generation": {key: 0.0 for key in ["AnyKeywordHitRate", "AllKeywordsHitRate", "KeywordCoverage", "CitationHitRate"]},
        "error_analysis": [],
    }

    for case in tqdm(test_cases):
        pipeline = retriever.retrieve(
            case["question"],
            top_k=4,
            dense_k=20,
            sparse_k=20,
            candidate_k=12,
            max_chars=1800,
        )
        reranked = pipeline["reranked"]
        selected = pipeline["selected"]

        prompt = build_prompt(case["question"], selected, chat_history=None)
        answer = generator.generate(prompt)
        answer = append_sources(answer, selected[:2])

        retrieval_metrics = {
            "Hit@1": hit_at_k(reranked, case["expected_pages"], 1),
            "Hit@3": hit_at_k(reranked, case["expected_pages"], 3),
            "Hit@5": hit_at_k(reranked, case["expected_pages"], 5),
            "Precision@3": precision_at_k(reranked, case["expected_pages"], 3),
            "Recall@3": recall_at_k(reranked, case["expected_pages"], 3),
            "Recall@5": recall_at_k(reranked, case["expected_pages"], 5),
            "MRR@5": mrr_at_k(reranked, case["expected_pages"], 5),
            "nDCG@5": ndcg_at_k(reranked, case["expected_pages"], 5),
        }

        generation_metrics = {
            "AnyKeywordHitRate": any_keyword_hit(answer, case["expected_answer_keywords"]),
            "AllKeywordsHitRate": all_keywords_hit(answer, case["expected_answer_keywords"]),
            "KeywordCoverage": keyword_coverage(answer, case["expected_answer_keywords"]),
            "CitationHitRate": citation_hit(answer, case["expected_pages"]),
        }

        error_type = None
        if retrieval_metrics["Hit@5"] == 0:
            error_type = "retrieval_miss"
        elif generation_metrics["AllKeywordsHitRate"] == 0:
            error_type = "generation_incomplete"
        elif generation_metrics["CitationHitRate"] == 0:
            error_type = "citation_miss"

        result = {
            "id": case["id"],
            "question": case["question"],
            "expected_answer_keywords": case["expected_answer_keywords"],
            "expected_pages": case["expected_pages"],
            "retrieved_chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "page_number": c["page_number"],
                    "rrf_score": c.get("rrf_score"),
                    "rerank_score": c.get("rerank_score"),
                }
                for c in reranked[:5]
            ],
            "selected_context": [
                {
                    "chunk_id": c["chunk_id"],
                    "page_number": c["page_number"],
                    "rerank_score": c.get("rerank_score"),
                }
                for c in selected
            ],
            "answer": answer,
            "retrieval_metrics": retrieval_metrics,
            "generation_metrics": generation_metrics,
            "error_type": error_type,
        }
        results.append(result)

        for key, value in retrieval_metrics.items():
            summary["retrieval"][key] += value
        for key, value in generation_metrics.items():
            summary["generation"][key] += value
        if error_type is not None:
            summary["error_analysis"].append({
                "id": case["id"],
                "question": case["question"],
                "error_type": error_type,
            })

        print(f"DONE: {case['id']}")

    n = max(len(test_cases), 1)
    summary["retrieval"] = {k: round(v / n, 4) for k, v in summary["retrieval"].items()}
    summary["generation"] = {k: round(v / n, 4) for k, v in summary["generation"].items()}

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved case-level evaluation results to {OUTPUT_PATH}")
    print(f"Saved summary evaluation results to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
