from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from engine.orchestrator import Orchestrator
from engine.config import LLM_PROVIDER

app = FastAPI(title="AI Co-Worker Engine")
orchestrator = Orchestrator()

app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
    message: str


class SelectRequest(BaseModel):
    agent_id: str


class ToolRequest(BaseModel):
    tool_name: str
    params: dict = {}


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/api/agents")
async def list_agents():
    return {
        "agents": orchestrator.list_agents(),
        "mode": "live (Gemini)" if LLM_PROVIDER == "google" else "mock",
    }


@app.post("/api/select")
async def select_agent(req: SelectRequest):
    greeting = orchestrator.select_agent(req.agent_id)
    status = orchestrator.get_status()
    return {"greeting": greeting, "status": status}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    response = orchestrator.chat(req.message)
    status = orchestrator.get_status()
    return {"response": response, "status": status}


@app.get("/api/status")
async def get_status():
    return orchestrator.get_status()


# @app.post("/api/tools")
# async def run_tool(req: ToolRequest):
#     result = orchestrator.run_tool(req.tool_name, req.params)
#     return {"tool": req.tool_name, "result": result}
