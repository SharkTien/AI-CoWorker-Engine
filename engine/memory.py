from dataclasses import dataclass, field
from engine.config import MAX_HISTORY_TURNS


FACT_TRIGGERS = [
    "i think", "i believe", "my plan is", "i suggest",
    "i recommend", "i propose", "i decided", "let's go with",
    "the approach is", "we should", "i want to", "i agree",
    "my strategy", "i will", "the goal is", "i prefer",
]


@dataclass
class Message:
    role: str
    content: str


class AgentMemory:
    """
    Hybrid Memory System:
      - Short-term: sliding window of recent conversation turns (in-memory list)
      - Long-term:  key decisions & facts stored in Milvus for semantic retrieval
    """

    def __init__(self, persona_id: str = "", milvus_client=None, embed_fn=None):
        # ── Short-term memory (buffer) ──────────────────────
        self.history: list[Message] = []
        self.relationship_score: int = 50

        # ── Long-term memory (vector store) ─────────────────
        self._persona_id = persona_id
        self._milvus = milvus_client
        self._embed_fn = embed_fn
        self._collection = f"memory_{persona_id}" if persona_id else None
        self._facts_cache: list[str] = []  # local cache for display

        if self._milvus and self._collection:
            self._init_long_term_store()

    def _init_long_term_store(self):
        """Create a Milvus collection for storing long-term facts."""
        if not self._milvus.has_collection(self._collection):
            self._milvus.create_collection(
                collection_name=self._collection,
                dimension=1024,  # BGE-M3 dim
                auto_id=True,
            )
            print(f"[MEMORY] Created long-term store: {self._collection}")
        else:
            # Load existing facts into cache
            count = self._milvus.get_collection_stats(self._collection)["row_count"]
            print(f"[MEMORY] Loaded long-term store: {self._collection} ({count} facts)")

    # ── Short-term operations ──────────────────────────────

    def add_turn(self, user_msg: str, agent_msg: str):
        """Add a conversation turn to short-term buffer and extract facts to long-term."""
        self.history.append(Message("user", user_msg))
        self.history.append(Message("assistant", agent_msg))
        self._extract_and_store_facts(user_msg)
        self._trim_history()

    def _trim_history(self):
        max_messages = MAX_HISTORY_TURNS * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def format_history(self) -> str:
        """Format recent conversation history (short-term)."""
        if not self.history:
            return "[No conversation history yet]"
        lines = []
        for msg in self.history[-10:]:
            role = "User" if msg.role == "user" else "Agent"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    # ── Long-term operations ───────────────────────────────

    def _extract_and_store_facts(self, user_msg: str):
        """Extract key decisions from user message and store in Milvus."""
        msg_lower = user_msg.lower()
        is_fact = any(trigger in msg_lower for trigger in FACT_TRIGGERS)

        if not is_fact:
            return

        fact = user_msg[:300]
        self._facts_cache.append(fact)

        # Store in Milvus long-term memory
        if self._milvus and self._embed_fn and self._collection:
            try:
                embedding = self._embed_fn.encode_documents([fact])["dense"]
                self._milvus.insert(
                    collection_name=self._collection,
                    data=[{"vector": embedding[0].tolist(), "text": fact}],
                )
            except Exception as e:
                print(f"[MEMORY] Failed to store fact in Milvus: {e}")

    def recall_relevant_facts(self, query: str, top_k: int = 5) -> str:
        """Retrieve facts from long-term memory relevant to current query."""
        if not self._milvus or not self._embed_fn or not self._collection:
            return self._format_cached_facts()

        try:
            count = self._milvus.get_collection_stats(self._collection)["row_count"]
            if count == 0:
                return "[No long-term memories yet]"

            query_vec = self._embed_fn.encode_queries([query])["dense"]
            results = self._milvus.search(
                collection_name=self._collection,
                data=[query_vec[0].tolist()],
                limit=min(top_k, count),
                output_fields=["text"],
            )

            if not results or not results[0]:
                return "[No relevant memories found]"

            facts = [hit["entity"]["text"] for hit in results[0]]
            return "\n".join(f"• {f}" for f in facts)

        except Exception as e:
            print(f"[MEMORY] Long-term recall failed: {e}")
            return self._format_cached_facts()

    def _format_cached_facts(self) -> str:
        """Fallback: format from local cache."""
        if not self._facts_cache:
            return "[No key decisions recorded yet]"
        return "\n".join(f"• {f}" for f in self._facts_cache[-5:])

    def format_facts(self) -> str:
        """Format facts from local cache (for prompt building)."""
        return self._format_cached_facts()

    # ── Common operations ──────────────────────────────────

    def adjust_relationship(self, delta: int):
        self.relationship_score = max(0, min(100, self.relationship_score + delta))

    @property
    def facts(self) -> list[str]:
        return self._facts_cache

    def clear(self):
        """Clear short-term memory. Long-term persists in Milvus."""
        self.history.clear()
        self._facts_cache.clear()
        self.relationship_score = 50
