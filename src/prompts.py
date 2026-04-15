from typing import List, Dict


def build_prompt(query: str, retrieved_chunks: List[Dict], chat_history: List[Dict] | None = None) -> str:
    history_text = ""
    if chat_history:
        history_lines = []
        for turn in chat_history:
            history_lines.append(f"User: {turn['user']}")
            history_lines.append(f"Assistant: {turn['assistant']}")
        history_text = "\n".join(history_lines)

    context_parts = []
    max_chunk_chars = 700

    for chunk in retrieved_chunks:
        chunk_text = chunk["text"][:max_chunk_chars]
        context_parts.append(
            f"[{chunk['chunk_id']} | page {chunk['page_number']}]\n{chunk_text}"
        )
    context_text = "\n\n".join(context_parts)

    prompt = f"""
あなたはPDF文書に基づいて回答するRAGチャットボットです。
以下のルールを厳守してください。

ルール:
1. 必ず提供されたコンテキストの内容だけを使って回答すること。
2. コンテキストに答えがない場合は、「提供された文書からは確認できませんでした」と明確に答えること。
3. 推測や補完をしないこと。
4. 回答は簡潔で分かりやすい日本語で書くこと。
5. 質問が事実確認の場合は、コンテキスト中の明示的な記述のみから答えること。
6. 質問が概要理解の場合は、概要・要旨・冒頭説明・見出しを優先して答えること。
7. 同じ内容のチャンクが複数ある場合は、最も直接的に答えている記述を優先すること。
8. コンテキスト同士が十分につながらない場合は、無理に統合しないこと。
9.「出典:」は出力しないこと。

会話履歴:
{history_text if history_text else "(なし)"}

コンテキスト:
{context_text}

質問:
{query}
"""
    return prompt.strip()