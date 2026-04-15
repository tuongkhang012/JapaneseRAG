import requests
from typing import Dict, List


class Generator:
    def __init__(
        self,
        model_name: str = "llama3.1",
        base_url: str = "http://localhost:11434/api/generate",
    ):
        self.model_name = model_name
        self.base_url = base_url

    def generate(self, prompt: str) -> str:
        response = requests.post(
            self.base_url,
            json={
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                # "options": {
                #     "temperature": 0
                # }
            },
            timeout=120
        )

        if not response.ok:
            print("Status code:", response.status_code)
            print("Response text:", response.text)
            response.raise_for_status()

        data = response.json()
        return data["response"].strip()


def append_sources(answer: str, retrieved_chunks: List[Dict]) -> str:
    seen = set()
    lines = []

    for chunk in retrieved_chunks:
        key = (chunk["chunk_id"], chunk["page_number"])
        if key not in seen:
            seen.add(key)
            lines.append(f"- {chunk['chunk_id']}, page {chunk['page_number']}")

    return answer.strip() + "\n\n出典:\n" + "\n".join(lines)


# gen = Generator(model_name="llama3.1")
# print(gen.generate("日本語で短く挨拶してください。"))