from pathlib import Path
import json
from src.chunker import chunk_page

INPUT_PATH = Path("artifact/extracted_pages.json")
OUTPUT_PATH = Path("artifact/chunks.json")


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        pages = json.load(f)

    all_chunks = []

    for page in pages:
        page_chunks = chunk_page(
            page,
            target_size=700,
            max_size=900,
        )
        all_chunks.extend(page_chunks)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(all_chunks)} chunks to {OUTPUT_PATH}")

    # if all_chunks:
    #     lengths = [chunk["char_count"] for chunk in all_chunks]
    #     print(f"Min chunk length: {min(lengths)}")
    #     print(f"Max chunk length: {max(lengths)}")
    #     print(f"Average chunk length: {sum(lengths) / len(lengths):.1f}")
    #
    #     print("\nSample chunks:")
    #     for chunk in all_chunks:
    #         print("=" * 80)
    #         print(f"{chunk['chunk_id']} | page {chunk['page_number']} | {chunk['char_count']} chars")
    #         print(chunk["text"])


if __name__ == "__main__":
    main()