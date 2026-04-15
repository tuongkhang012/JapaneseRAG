from typing import Dict, List


class ChatMemory:
    def __init__(self, max_turns: int = 3):
        self.max_turns = max_turns
        self.history: List[Dict] = []

    def add_turn(self, user: str, assistant: str):
        # Stores user input and assistant response
        self.history.append({
            "user": user.strip(),
            "assistant": self._strip_sources(assistant),
        })
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:] # Keep only the last N turns

    def get_history(self) -> List[Dict]:
        return self.history

    def clear_history(self):
        self.history = []

    def build_retrieval_query(self, current_query: str) -> str:
        """
        Expand short follow-up questions using the previous user turn.
        This improves retrieval without stuffing the full conversation everywhere.
        """
        current_query = current_query.strip()
        # If there's no history, don't modify the query
        if not self.history:
            return current_query

        # If the current query doesn't look like a follow-up, return it as is
        if not self._check_follow_up_cue(current_query):
            return current_query

        prev_user = self.history[-1]["user"]
        return f"前の質問: {prev_user}\n今回の質問: {current_query}"

    @staticmethod
    def _strip_sources(text: str) -> str:
        if "\n\n出典:" in text:
            return text.split("\n\n出典:", 1)[0].strip()
        return text.strip()

    @staticmethod
    def _check_follow_up_cue(query: str) -> bool:
        short = len(query) <= 20
        cues = (
            "それ", "その", "これ", "この", "前者", "後者", "同じ", "では", "じゃあ",
            "について", "どこ", "いつ", "誰", "何年", "目的は", "理由は"
        )
        return short or any(cue in query for cue in cues)
