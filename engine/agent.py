from engine.config import LLM_PROVIDER, GOOGLE_API_KEY
from engine.memory import AgentMemory
from engine.knowledge_base import KnowledgeBase
from engine.personas import PERSONAS


def _build_prompt(persona_id: str, user_message: str, memory: AgentMemory,
                  knowledge: KnowledgeBase, supervisor_note: str) -> str:
    persona = PERSONAS[persona_id]
    context = knowledge.search(user_message, persona["knowledge_file"])

    # Retrieve relevant long-term memories (semantic search in Milvus)
    long_term_facts = memory.recall_relevant_facts(user_message)

    parts = [
        persona["system_prompt"],
        f"\n[Retrieved Context]\n{context}",
        f"\n[Long-Term Memory — Key Decisions]\n{long_term_facts}",
        f"\n[Relationship Score: {memory.relationship_score}/100]",
    ]

    if supervisor_note:
        parts.append(f"\n[Director's Note — HIDDEN from user]\n{supervisor_note}")

    parts.append(f"\n[Recent Conversation]\n{memory.format_history()}")
    parts.append(f"\nUser: {user_message}\n{persona['name']}:")

    return "\n".join(parts)


class NPCAgent:
    def __init__(self, persona_id: str, knowledge: KnowledgeBase):
        self.persona_id = persona_id
        self.persona = PERSONAS[persona_id]
        self.knowledge = knowledge

        # Initialize hybrid memory with Milvus long-term store
        self.memory = AgentMemory(
            persona_id=persona_id,
            milvus_client=getattr(knowledge, '_client', None),
            embed_fn=getattr(knowledge, '_embed_fn', None),
        )

        self._llm = self._init_llm()

    def _init_llm(self):
        if LLM_PROVIDER == "google" and GOOGLE_API_KEY:
            import google.generativeai as genai
            genai.configure(api_key=GOOGLE_API_KEY)
            return genai.GenerativeModel("gemini-2.5-flash-lite")
        return None

    def greet(self) -> str:
        return self.persona["greeting"]

    def chat(self, user_message: str, supervisor_note: str = "") -> str:
        if not self._llm:
            return (
                "System Notice: The AI Co-Worker Engine requires a valid API key to operate. "
                "Please configure your GOOGLE_API_KEY in the .env file and restart the server."
            )

        response = self._generate_live(user_message, supervisor_note)
        self._update_relationship(user_message)
        self.memory.add_turn(user_message, response)
        return response

    def _generate_live(self, user_message: str, supervisor_note: str) -> str:
        import time
        prompt = _build_prompt(
            self.persona_id, user_message, self.memory,
            self.knowledge, supervisor_note
        )
        for attempt in range(3):
            try:
                result = self._llm.generate_content(prompt)
                return result.text
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    wait = (attempt + 1) * 15
                    print(f"[RATE LIMIT] Retrying in {wait}s... (attempt {attempt + 1}/3)")
                    time.sleep(wait)
                else:
                    print(f"[LLM ERROR] {type(e).__name__}: {e}")
                    return (
                        "The AI Co-Worker Engine is temporarily unavailable due to high demand. "
                        "Please wait a moment and try again. Your conversation history has been preserved."
                    )

    def _update_relationship(self, user_message: str):
        negative_triggers = ["force", "cheap", "just do it", "don't care", "whatever",
                             "useless", "stupid", "waste of time", "pointless"]
        positive_triggers = ["thank", "great idea", "agree", "appreciate", "that helps",
                             "good point", "excellent", "well said", "makes sense"]
        msg_lower = user_message.lower()

        for trigger in negative_triggers:
            if trigger in msg_lower:
                self.memory.adjust_relationship(-5)
                return
        for trigger in positive_triggers:
            if trigger in msg_lower:
                self.memory.adjust_relationship(5)
                return

    def get_state_summary(self) -> dict:
        return {
            "persona": self.persona["name"],
            "title": self.persona["title"],
            "turns": len(self.memory.history) // 2,
            "relationship_score": self.memory.relationship_score,
            "facts": self.memory.facts,
        }
