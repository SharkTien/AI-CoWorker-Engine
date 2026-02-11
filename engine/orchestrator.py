from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END

from engine.agent import NPCAgent
from engine.knowledge_base import KnowledgeBase
from engine.supervisor import SupervisorAgent
from engine.personas import PERSONAS



# ── LangGraph State Schema ────────────────────────────────────────

class ConversationState(TypedDict):
    user_message: str
    persona_id: str
    supervisor_note: str
    response: str
    safety_flag: bool


# ── Graph Nodes ────────────────────────────────────────────────────

def supervisor_node(state: ConversationState, supervisor: SupervisorAgent, agents: dict) -> dict:
    """Supervisor evaluates the user message and produces hidden directives."""
    agent = agents.get(state["persona_id"])
    if not agent:
        return {"supervisor_note": "", "safety_flag": False}

    note = supervisor.evaluate(agent.memory, state["user_message"], state["persona_id"])
    is_safety = "SAFETY" in note
    return {"supervisor_note": note, "safety_flag": is_safety}


def agent_node(state: ConversationState, agents: dict) -> dict:
    """Agent generates a response using persona + memory + RAG + supervisor note."""
    agent = agents.get(state["persona_id"])
    if not agent:
        return {"response": "No agent selected. Please select a co-worker first."}

    response = agent.chat(state["user_message"], state["supervisor_note"])
    return {"response": response}


# ── Conditional Edge ───────────────────────────────────────────────

def route_after_supervisor(state: ConversationState) -> str:
    """If safety flag is raised, still respond but with guardrails injected via supervisor_note."""
    # Both safe and unsafe messages proceed to agent — supervisor note guides behavior
    return "agent"


# ── Orchestrator (LangGraph-powered) ──────────────────────────────

class Orchestrator:
    """
    LangGraph-based orchestration engine.

    Graph flow:
        START → supervisor_node → [conditional] → agent_node → END

    The supervisor injects hidden directives into the agent's prompt.
    Safety flags, circular detection, and relevance checks all happen
    in the supervisor node before the agent generates a response.
    """

    def __init__(self):
        self.knowledge = KnowledgeBase()
        self.supervisor = SupervisorAgent()
        self.agents: dict[str, NPCAgent] = {}
        self.active_agent_id: str | None = None

        for persona_id in PERSONAS:
            self.agents[persona_id] = NPCAgent(persona_id, self.knowledge)

        # Build the LangGraph
        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Construct the LangGraph conversation pipeline."""
        graph = StateGraph(ConversationState)

        # Add nodes (bind dependencies via closures)
        graph.add_node("supervisor", lambda state: supervisor_node(state, self.supervisor, self.agents))
        graph.add_node("agent", lambda state: agent_node(state, self.agents))

        # Set entry point
        graph.set_entry_point("supervisor")

        # Conditional edge: supervisor → agent (always, but note is injected)
        graph.add_conditional_edges("supervisor", route_after_supervisor, {"agent": "agent"})

        # Agent → END
        graph.add_edge("agent", END)

        return graph.compile()

    def list_agents(self) -> list[dict]:
        return [
            {"id": pid, "name": a.persona["name"], "title": a.persona["title"]}
            for pid, a in self.agents.items()
        ]

    def select_agent(self, persona_id: str) -> str:
        if persona_id not in self.agents:
            return f"Unknown agent: {persona_id}"
        self.active_agent_id = persona_id
        return self.agents[persona_id].greet()

    def chat(self, user_message: str) -> str:
        if not self.active_agent_id:
            return "No agent selected. Please select a co-worker first."

        # Run the LangGraph pipeline
        initial_state: ConversationState = {
            "user_message": user_message,
            "persona_id": self.active_agent_id,
            "supervisor_note": "",
            "response": "",
            "safety_flag": False,
        }

        result = self._graph.invoke(initial_state)
        return result["response"]

    def get_status(self) -> dict:
        if not self.active_agent_id:
            return {"active_agent": None}
        status = self.agents[self.active_agent_id].get_state_summary()
        status["progress"] = self.supervisor.get_progress_report()
        return status

    def switch_agent(self, persona_id: str) -> str:
        return self.select_agent(persona_id)

    # def run_tool(self, tool_name: str, params: dict) -> dict:
    #     return {"error": "Simulation tools are disabled."}
