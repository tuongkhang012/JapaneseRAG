from src.generator import Generator, append_sources
from src.memory import ChatMemory
from src.prompts import build_prompt
from src.retriever import Retriever


def main():
    retriever = Retriever()
    generator = Generator(model_name="llama3.1")
    memory = ChatMemory(max_turns=3)

    print("RAG Chatbot started. Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not query:
            continue

        retrieval_query = memory.build_retrieval_query(query)
        retrieved_chunks = retriever.search(retrieval_query, top_k=4)

        prompt = build_prompt(
            query=query,
            retrieved_chunks=retrieved_chunks,
            chat_history=memory.get_history(),
        )

        print("\nRetrieved chunks:")
        for chunk in retrieved_chunks:
            print("=" * 80)
            print(
                f"{chunk['chunk_id']} | page {chunk['page_number']} "
                f"| rerank={chunk.get('rerank_score', 0.0):.4f} "
                f"| dense={chunk.get('dense_score', 0.0):.4f} "
                f"| sparse={chunk.get('sparse_score', 0.0):.4f}"
            )
            print(chunk["text"][:800])

        answer = generator.generate(prompt)
        answer = append_sources(answer, retrieved_chunks[:2])

        print("\nAssistant:")
        print(answer)
        print()

        memory.add_turn(query, answer)


if __name__ == "__main__":
    main()
