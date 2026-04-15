from src.retriever import Retriever


def main():
    retriever = Retriever()

    test_queries = [
        "本資料は何に関する白書ですか。",
        "この白書を作成している機関はどこですか。",
        "白書の対象年度は何年ですか。",
        "白書は主にどの分野の分析を行っていますか。",
        "白書の目的の一つは何ですか。",
    ]

    for query in test_queries:
        print("=" * 100)
        print(f"Query: {query}")
        print("-" * 100)

        results = retriever.search(query, top_k=10)

        for rank, result in enumerate(results, start=1):
            print(f"[{rank}] score={result['score']:.4f} | {result['chunk_id']} | page {result['page_number']}")
            print(result["text"][:500])
            print()


if __name__ == "__main__":
    main()