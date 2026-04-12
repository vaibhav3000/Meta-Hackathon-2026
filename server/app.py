import uuid
from typing import Optional, Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from models import EmailTriageAction, EmailTriageObservation, EmailTriageState
from server.email_triage_environment import EmailTriageEnvironment, TASKS, TASK_ORDER


app = FastAPI(
    title="Email Triage Environment",
    description="OpenEnv-compliant email triage RL environment with three real-world tasks.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_SESSIONS = 1000
sessions: Dict[str, EmailTriageEnvironment] = {}


class ResetRequest(BaseModel):
    session_id: Optional[str] = None
    task_name: Optional[str] = None


class StepRequest(BaseModel):
    session_id: str
    action: Dict[str, Any]


# ── Core compliance endpoints ─────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/metadata")
def metadata():
    return {
        "name": "Email Triage Environment",
        "description": (
            "An OpenEnv-compliant RL environment where an agent reads real-world emails "
            "and must classify priority (easy), categorize and draft replies (medium), "
            "and triage a five-email inbox with ranking and routing (hard)."
        ),
        "version": "1.0.0",
        "tasks": TASK_ORDER,
        "action_space": {
            "type": "text",
            "fields": {"response": "string"},
        },
        "observation_space": {
            "fields": [
                "task_id", "task_name", "difficulty",
                "instruction", "email_content", "feedback", "reward", "done",
            ]
        },
    }


@app.get("/schema")
def schema():
    return {
        "action": {
            "type": "object",
            "properties": {
                "response": {"type": "string"}
            },
            "required": ["response"],
        },
        "observation": {
            "type": "object",
            "properties": {
                "task_id":       {"type": "string"},
                "task_name":     {"type": "string"},
                "difficulty":    {"type": "string"},
                "instruction":   {"type": "string"},
                "email_content": {"type": "string"},
                "feedback":      {"type": "string"},
                "reward":        {"type": "number"},
                "done":          {"type": "boolean"},
            },
        },
        "state": {
            "type": "object",
            "properties": {
                "episode_id":    {"type": "string"},
                "task_name":     {"type": "string"},
                "step_count":    {"type": "integer"},
                "total_reward":  {"type": "number"},
                "done":          {"type": "boolean"},
            },
        },
    }


@app.post("/mcp")
def mcp():
    return {
        "jsonrpc": "2.0",
        "result": {},
        "id": None,
    }


# ── Environment endpoints ─────────────────────────────────────────────────────

@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {
                "name": name,
                "difficulty": TASKS[name]["difficulty"],
                "description": TASKS[name]["instruction"][:80] + "...",
            }
            for name in TASK_ORDER
        ]
    }


@app.post("/reset")
def reset(req: ResetRequest = None):
    if req is None:
        req = ResetRequest()
    sid = req.session_id or str(uuid.uuid4())
    env = EmailTriageEnvironment()
    obs = env.reset(task_name=req.task_name)
    obs.reward = 0.01

    if len(sessions) >= MAX_SESSIONS:
        # Evict oldest session (dicts maintain insertion order in Py3.7+)
        oldest_sid = next(iter(sessions))
        sessions.pop(oldest_sid, None)

    sessions[sid] = env
    return {"session_id": sid, "observation": obs.model_dump()}


@app.post("/step")
def step(req: StepRequest):
    if req.session_id not in sessions:
        raise HTTPException(status_code=400, detail="Session not found. Call /reset first.")
    env = sessions[req.session_id]
    try:
        action = EmailTriageAction(**req.action)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid action: {e}")
    obs = env.step(action)
    if obs.done:
        sessions.pop(req.session_id, None)
    reward = max(0.01, min(0.99, float(obs.reward)))
    obs.reward = reward
    return {
        "observation": obs.model_dump(),
        "reward": reward,
        "done": obs.done,
        "info": {"feedback": obs.feedback},
    }


@app.get("/state")
def state(session_id: Optional[str] = None):
    if session_id and session_id in sessions:
        return sessions[session_id].state.model_dump()
    return EmailTriageState().model_dump()


@app.get("/")
def root():
    return {
        "name": "email_triage_env",
        "description": "Email triage RL environment. Use /reset, /step, /state endpoints.",
        "tasks": TASK_ORDER,
        "docs": "/docs",
    }


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
