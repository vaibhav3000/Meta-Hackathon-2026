from pydantic import BaseModel, Field
from typing import Optional
import uuid


class EmailTriageAction(BaseModel):
    response: str = Field(..., description="The agent's text response to the task")


class EmailTriageObservation(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_name: str = ""
    difficulty: str = ""
    instruction: str = ""
    email_content: str = ""
    feedback: str = ""
    reward: float = 0.01
    done: bool = False


class EmailTriageState(BaseModel):
    episode_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_name: str = ""
    step_count: int = 0
    total_reward: float = 0.0
    done: bool = False
