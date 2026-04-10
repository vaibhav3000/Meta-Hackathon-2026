"""
Synchronous HTTP client for the Email Triage environment.
Usage:
    from client import EmailTriageClient
    client = EmailTriageClient(base_url="http://localhost:7860")
    result = client.reset(task_name="classify_priority")
    result = client.step(response="urgent")
    client.close()
"""
import requests
from typing import Optional


class EmailTriageClient:
    def __init__(self, base_url: str = "http://localhost:7860"):
        self.base_url = base_url.rstrip("/")
        self.session_id: Optional[str] = None

    def reset(self, task_name: Optional[str] = None) -> dict:
        payload = {}
        if task_name:
            payload["task_name"] = task_name
        if self.session_id:
            payload["session_id"] = self.session_id
        r = requests.post(f"{self.base_url}/reset", json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        self.session_id = data["session_id"]
        return data

    def step(self, response: str) -> dict:
        if not self.session_id:
            raise RuntimeError("Call reset() before step().")
        payload = {
            "session_id": self.session_id,
            "action": {"response": response},
        }
        r = requests.post(f"{self.base_url}/step", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()

    def state(self) -> dict:
        params = {}
        if self.session_id:
            params["session_id"] = self.session_id
        r = requests.get(f"{self.base_url}/state", params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def close(self):
        self.session_id = None
