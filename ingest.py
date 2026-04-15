from pathlib import Path
import json
from typing import List, Dict
import re
import fitz # PyMuPDF

PDF_PATH = Path("data/whitepaper.pdf")
OUTPUT_PATH = Path("artifact/extracted_pages.json")


def clean_newline(match):
    group = match.group(0)
    if group == "\n\n":
        return "\n\n"
    elif group == "\n ":
        return "\n"
    else:
        return ""


def normalize_text(text: str) -> str:
    # Replacing full-width spaces with normal spaces
    text = text.replace("\u3000", " ")

    text = re.sub(r'\n{3,}', '\n\n', text)  # Removing excessive blank lines

    text = re.sub(r' {2,}', ' ', text)

    # Breaking the correct line while removing unnecessary linebreaks made by the PDF
    pattern = r'(\n |\n\n|\n)'
    text = re.sub(pattern, clean_newline, text)

    markers = [
        r'(?=第[0-9０-９一二三四五六七八九十]+章)',
        r'(?=第[0-9０-９一二三四五六七八九十]+節)',
        r'(?=第[0-9０-９一二三四五六七八九十]+部)',
        r'(?=●)',
        r'(?=◆)',
        r'(?=■)',
        r'(?=〈)',
    ]
    for m in markers:
        text = re.sub(m, '\n', text)

    text = re.sub(r' ', '', text)

    return text.strip()


def extract_pages(pdf_path: Path) -> List[Dict]:
    doc = fitz.open(pdf_path)
    pages = []

    for i, page in enumerate(doc):
        text = page.get_text("text", sort=True)
        #table = page.find_tables()
        pages.append({
            "page_number": i+1,
            "raw_text": text.strip(),
            "normalized_text": normalize_text(text),
            "char_count": len(text.strip()),
            "source": str(pdf_path.name),
            #"has_table": True if len(table.tables) > 0 else False,
        })

    return pages


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    pages = extract_pages(PDF_PATH)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(pages)} pages to {OUTPUT_PATH}!")

    # page = pages[2]
    # print("=" * 80)
    # print(f"Page {page['page_number']}")
    # print("--- RAW ---")
    # print(page["raw_text"])
    # print("\n--- NORMALIZED ---")
    # print(page["normalized_text"])


if __name__ == "__main__":
    main()