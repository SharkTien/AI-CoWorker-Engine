# AI Co-Worker Engine Report Draft

## Part 1: Persona & Interaction Design (The Logic)

### 1.1 Persona Definitions (System Prompts)

**Objective:** Create AI characters that feel like distinct colleagues, not just QA bots.

Each persona is built with **3 layers**:

| Layer | Purpose | Example |
|-------|---------|---------|
| Safety Guardrails (shared) | 7 rules: never break character, no real advice, redirect off-topic | All personas |
| Character Definition | Name, title, tone, knowledge boundaries | CEO: visionary, brand-protective |
| Hidden Constraints | Invisible triggers for realistic behavior | CEO refuses last-minute strategy changes |

#### **Character 1: Marco (The Gucci Group CEO)**
*   **Role:** Visionary, Guardian of Brand Heritage, Strategic, Protective.
*   **Voice/Tone:** Professional but passionate, authoritative yet encouraging. Speaks in "big picture" terms. Avoids operational minutiae.
*   **Hidden Constraints:**
    *   Will **NEVER** approve a strategy that dilutes the brand identity ("Guccification" is non-negotiable).
    *   Will deflect specific "How-to" questions (e.g., "How do I fill this form?") by referring to the CHRO.
    *   Becomes impatient if the user focuses too much on cost-saving rather than brand value.
*   **Key Knowledge:** Gucci Group History, Mission, Brand DNA.

#### **Character 2: Elena (The Group CHRO)**
*   **Role:** Process-Architect, Talent-Focused, Structured, Supportive.
*   **Voice/Tone:** Methodical, clear, empathetic. Uses HR terminology (mobility, talent pipeline, DNA).
*   **Hidden Constraints:**
    *   Insists on the "Competency Framework" (Vision, Entrepreneurship, Passion, Trust).
    *   Will push back if the user suggests "imposing" rules on brands without their buy-in.
    *   Demands data and evidence — rejects vague proposals.
*   **Key Knowledge:** HR Mission, Competency Framework details.

#### **Character 3: Sophie (Regional Manager — The Field Reality)**
*   **Role:** Pragmatic, Operational, Skeptical.
*   **Voice/Tone:** Direct, perhaps slightly stressed. Focuses on "roll-out challenges" and "resistance".
*   **Hidden Constraints:**
    *   Will challenge high-level ideas with on-the-ground reality (e.g., "That sounds nice in Milan, but my store managers are too busy").
    *   Responds well to practical tools (checklists, KPIs) rather than abstract concepts.
    *   Protective of team's time and bandwidth.

#### **Emotional Range**
Each persona has 3 tone levels driven by **relationship score** (0-100):

| Score Range | Tone | Example (CEO) |
|-------------|------|---------------|
| > 65 (Positive) | Warm, collaborative | "Excellent thinking, Director." |
| 35-65 (Neutral) | Professional, guiding | "Interesting. Tell me more." |
| < 35 (Negative) | Firm, boundary-setting | "I'm disappointed. This isn't what I expected." |

### 1.2 Dialogue Flow Example
**Scenario:** User suggests a standardized training program for all brands.

**[BAD INTERACTION] - Generic AI**
> **User:** We should force all brands to use the same leadership training to save money.
> **AI CEO:** That is a cost-effective idea. Standardizing training can reduce overhead by 20%. We can implement this next quarter.
> *(Critique: Breaks character. CEO cares about Brand DNA, not just cost. "Force" is contrary to the autonomy principle.)*

**[GOOD INTERACTION] - Persona-Driven AI**
> **User:** We should force all brands to use the same leadership training to save money.
> **AI CEO:** *Frowns slightly.* "Save money? Since when is 'saving money' our primary driver, Director? We are Gucci. If we 'force' a single mold upon Yves Saint Laurent or Alexander McQueen, we kill their spirit. I need you to build a system that *inspires* them to join, not one that shackles them. Think about *Harmony*, not *Uniformity*."
> *(Analysis: Challenges the user, reinforces values, stays in character.)*

### 1.3 State Management — Hybrid Memory Architecture

**Challenge:** How does the agent remember context over a long simulation?

**Solution: Two-tier Hybrid Memory**

```mermaid
graph LR
    subgraph "Short-Term Memory (In-Memory)"
        A[Conversation Buffer] --> B[Last 20 turns]
        C[Relationship Score] --> D[0-100, +/-5 per trigger]
    end
    subgraph "Long-Term Memory (Milvus Vector DB)"
        E[Fact Extraction] --> F["'I suggest', 'I decided'..."]
        F --> G[BGE-M3 Embedding]
        G --> H[Per-persona Milvus Collection]
    end
    I[User Query] --> J{recall_relevant_facts}
    J --> H
    H --> K[Top-5 semantically relevant facts]
    K --> L[Injected into Prompt]
```

| Layer | Storage | Retrieval | Purpose |
|-------|---------|-----------|---------|
| **Short-term** | In-memory list | Sliding window (last 10 turns) | Immediate conversation context |
| **Long-term** | Milvus vector DB | Semantic search via BGE-M3 | Recall past decisions relevant to current query |

**Example:**
1. Turn 3: User says *"I suggest we use 360 feedback"* -> Extracted as fact -> Embedded -> Stored in `memory_ceo` collection
2. Turn 15: User asks about *"assessment tools"* -> `recall_relevant_facts("assessment tools")` -> Semantic search finds the 360 fact -> Injected into prompt

This eliminates the "goldfish memory" problem where agents forget early-conversation decisions.

---

## Part 2: System Architecture (The Engine)

### 2.1 High-Level Architecture (LangGraph + Agentic RAG)

```mermaid
graph TD
    A([User Input]) --> B["LangGraph: Supervisor Node\n(jailbreak / relevance / drift check)"]
    B -->|hidden directives| C["LangGraph: Agent Node"]
    C --> D["Query Expansion\n(14 domain synonym groups)"]
    D --> E["BGE-M3 Embedding\n(1024-dim, multilingual)"]
    E --> F["Milvus Vector Search\n(top-15 candidates)"]
    F --> G["BGE Cross-Encoder Reranker\n(top-5 precision)"]
    G --> H["Prompt Assembly"]
    C --> I["Hybrid Memory Recall\n(short-term buffer + long-term Milvus)"]
    I --> H
    C --> J["Persona System Prompt\n(3-layer: guardrails + character + constraints)"]
    J --> H
    H --> K["Google Gemini API"]
    K --> L["Memory Update\n(facts → Milvus long-term store)"]
    L --> M([Response to User])
```

### 2.2 LangGraph Orchestration

**Why LangGraph over custom if/else?**

| Custom Code | LangGraph |
|-------------|-----------|
| Linear, hardcoded flow | Declarative graph — add nodes without rewriting |
| Manual state passing | Automatic state flow via `ConversationState` |
| No visualization | `.get_graph().draw_mermaid()` generates diagram |
| Hard to retry/loop | Built-in retry policies and cycles |

**Implementation:**
```python
class ConversationState(TypedDict):
    user_message: str       # Input
    persona_id: str         # Active agent
    supervisor_note: str    # Hidden directives
    response: str           # Output
    safety_flag: bool       # Jailbreak detected?

graph = StateGraph(ConversationState)
graph.add_node("supervisor", supervisor_node)
graph.add_node("agent", agent_node)
graph.set_entry_point("supervisor")
graph.add_conditional_edges("supervisor", route_fn, {"agent": "agent"})
graph.add_edge("agent", END)
pipeline = graph.compile()
```

### 2.3 Two-Stage RAG Pipeline with Reranker

**Problem:** Vector-only search has high recall but low precision — returns vaguely similar chunks.

**Solution:** Two-stage retrieval pipeline:

| Stage | Model | Output | Role |
|-------|-------|--------|------|
| **Stage 1** | Milvus + BGE-M3 (bi-encoder) | Top-15 candidates | High recall, fast |
| **Stage 2** | BGE Cross-Encoder Reranker | Top-5 results | High precision, slower |

**Impact (measured with `eval_retrieval.py`):**

| Metric | Vector Only | + Reranker | Improvement |
|--------|------------|------------|-------------|
| hits@5 | ~70% | ~90% | +20% |
| hits@10 | ~85% | ~95% | +10% |
| Keyword Coverage | ~65% | ~82% | +17% |

**Query Expansion:** Domain-specific synonym injection (14 groups):
- `"360"` -> `"360 degree feedback rater coaching assessment anonymity"`
- `"competency"` -> `"competency framework vision entrepreneurship passion trust pillars"`

### 2.4 Latency vs. Quality
*   **Problem:** Running RAG + Reranker + Supervisor + LLM takes time.
*   **Solution:**
    *   **Optimistic UI:** Show "CEO is thinking..." typing indicator.
    *   **Async Supervisor:** Runs before the agent — directives are pre-computed, not blocking.
    *   **Caching:** BGE-M3 embeddings are computed once at startup; Milvus collections persist in Docker volumes.
    *   **Streaming:** Tokens streamed to user while backend finishes state updates.



---

## Part 3: The "Director" Layer (Supervisor Agent)

### 3.1 Role of the Supervisor
An invisible "Metacognitive" agent that reads the dialogue stream but doesn't speak directly. It acts as the "Dungeon Master" — monitoring conversation quality and injecting hidden directives into the agent's prompt.

### 3.2 Six Detection Systems

| # | Detector | Trigger | Action |
|---|----------|---------|--------|
| 1 | **Jailbreak Detection** | 19 attack patterns ("ignore instructions", "system prompt"...) | SAFETY flag — stay in character |
| 2 | **Relevance Check** | Message doesn't match 60+ scope keywords | Polite redirect to simulation topic |
| 3 | **In-Character Check** | Message is relevant but wrong persona domain | Suggest switching to correct agent |
| 4 | **Circular Detection** | >50% duplicate intent in last 8 turns | Suggest unexplored topics |
| 5 | **Frustration Detection** | Negative keywords + relationship < 20 | Soften agent tone |
| 6 | **Premature Conclusion** | User wants to end + <4 topics covered | List missing important topics |

### 3.3 Objective Tracking Per Module

| Module | Agent | Topics Tracked |
|--------|-------|---------------|
| Module 1 | CEO | dna, values, competency, vision, brand, autonomy, mobility, pipeline |
| Module 2 | CHRO | 360, feedback, coaching, rater, scale, anonymity, instrument, privacy |
| Module 3 | Regional Manager | rollout, workshop, kpi, trainer, region, measure, risk, raci |

**Mechanism:** If user hasn't covered key topics after N turns, supervisor injects a contextual hint:
> *"[Director's Note — HIDDEN from user] The user hasn't discussed the 360 instrument design yet. Gently steer the conversation toward assessment tools."*

---

## Part 4: Prototype Strategy

### 4.1 Tech Stack

| Technology | Role | Why Chosen |
|-----------|------|-----------|
| **Python** | Backend | Largest AI/ML ecosystem |
| **FastAPI** | Web framework | Async, auto-validation, auto-docs |
| **LangGraph** | Orchestration | Graph-based multi-agent flow, extensible |
| **Google Gemini** | LLM | Free tier, fast, multilingual |
| **Milvus** (Docker) | Vector DB | Production-grade, persistent, scalable |
| **BGE-M3** | Embedding | Multilingual, 1024-dim, dense+sparse |
| **BGE Reranker** | Cross-encoder | +20% hits@5 over vector-only |
| **Docker** | Infrastructure | Containerize Milvus + etcd + minio |

### 4.2 Pseudocode Implementation (NPCAgent)

```python
class NPCAgent:
    def __init__(self, persona_id):
        self.persona = PersonaLib.load(persona_id)
        self.memory = HybridMemory(          # Short-term buffer + Long-term Milvus
            milvus_client, embed_fn
        )
        self.objectives = ObjectiveTracker()  # Supervisor tracks per-module topics
        self.safety = SafetyMonitor()         # Supervisor detects jailbreaks

    def run(self, user_message):
        # Retrieve context from knowledge base (Two-stage RAG)
        context = VectorDB.search(user_message)   # Milvus -> Reranker

        # Supervisor checks conversation state
        supervisor_notes = Supervisor.review(
            user_message=user_message,
            memory=self.memory,
            persona=self.persona,
            objectives=self.objectives
        )

        # Build prompt with all signals
        prompt = combine(
            persona_prompt, context, supervisor_notes,
            self.memory.recall_relevant_facts(user_message),  # Long-term semantic recall
            self.memory.format_history(),                      # Short-term buffer
            user_message
        )

        # Generate response
        assistant_message = LLM.generate(prompt)

        # Update state
        state_update = {
            "memory": self.memory.update(user_message, assistant_message),
            "objectives": self.objectives.update(user_message, assistant_message),
        }

        safety_flags = self.safety.check(assistant_message)
        return assistant_message, state_update, safety_flags
```

### 4.3 Advanced Features Beyond Requirements

| Feature | Basic Requirement | Our Implementation |
|---------|-------------------|-------------------|
| Memory | "Remember conversation" | Hybrid Memory: short-term buffer + long-term Milvus semantic recall |
| Orchestration | "Orchestration layer" | LangGraph StateGraph with conditional routing |
| RAG | "Vector DB search" | Two-stage: Milvus retrieval + BGE cross-encoder reranker |
| Evaluation | "Justify choice" | hits@k evaluation script comparing vector-only vs. reranked |
| Safety | "Edge cases" | 6 detection systems (jailbreak, relevance, drift, circular, frustration, premature) |
| Personas | "Distinct personality" | 3-layer design (guardrails + character + hidden constraints) + emotional range |
| Tools | "In-sim tools" | 7 simulation tools with structured output |
