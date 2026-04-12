"""
Inference script for the Email Triage Environment.
Runs an LLM agent through all three tasks and logs results in the required format.

Required environment variables:
  HF_TOKEN       - Hugging Face API token (mandatory)
  API_BASE_URL   - LLM API endpoint (default: https://api-inference.huggingface.co/v1)
  MODEL_NAME     - Model identifier (default: meta-llama/Llama-3.1-8B-Instruct)
  ENV_BASE_URL   - Email triage environment server URL (default: see below)
"""

import os
import sys
import json
import requests
from openai import OpenAI

# ---- Environment variables ----
API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "https://api-inference.huggingface.co/v1",
)
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "meta-llama/Llama-3.1-8B-Instruct",
)
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# IMPORTANT: After deploying to HF Spaces, replace the default below
# with your actual space URL, e.g. https://vaibhav3000-email-triage-env.hf.space
ENV_BASE_URL = os.getenv(
    "ENV_BASE_URL",
    "https://NINJA2412-email-triage-env.hf.space",
)

# ---- LLM client ----
llm_client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

TASKS = ["classify_priority", "categorize_and_summarize", "inbox_triage"]
BENCHMARK = "email_triage_env"


def env_reset(task_name: str) -> dict:
    r = requests.post(
        f"{ENV_BASE_URL}/reset",
        json={"task_name": task_name},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def env_step(session_id: str, response: str) -> dict:
    r = requests.post(
        f"{ENV_BASE_URL}/step",
        json={"session_id": session_id, "action": {"response": response}},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def call_llm(instruction: str, email_content: str) -> str:
    prompt = (
        f"You are an expert email triage assistant. Follow the instructions precisely.\n\n"
        f"INSTRUCTIONS:\n{instruction}\n\n"
        f"EMAIL:\n{email_content}"
    )
    try:
        completion = llm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.1,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"


def run_task(task_name: str) -> None:
    last_error = "null"
    rewards = []

    # Reset
    try:
        reset_data = env_reset(task_name)
        session_id = reset_data["session_id"]
        obs = reset_data["observation"]
    except Exception as e:
        print(
            f"[START] task={task_name} env={BENCHMARK} model={MODEL_NAME}"
        )
        print(
            f"[END] success=false steps=0 score=0.01 rewards=0.01"
        )
        return

    print(f"[START] task={task_name} env={BENCHMARK} model={MODEL_NAME}")

    # Step 1: get LLM response
    step_num = 1
    agent_response = call_llm(obs["instruction"], obs["email_content"])

    try:
        step_data = env_step(session_id, agent_response)
        reward = step_data["reward"]
        done = step_data["done"]
        rewards.append(reward)
        last_error = "null"
    except Exception as e:
        reward = 0.01
        done = True
        rewards.append(reward)
        last_error = str(e).replace("\n", " ")[:100]

    # Sanitize action string for log line (no newlines)
    action_str = agent_response.replace("\n", " ").replace("\r", "")[:120]
    done_str = "true" if done else "false"

    print(
        f"[STEP] step={step_num} action={action_str!r} "
        f"reward={reward:.2f} done={done_str} error={last_error}"
    )

    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    score = rewards[-1] if rewards else 0.01
    success_str = "true" if score > 0.01 else "false"
    print(
        f"[END] success={success_str} steps={step_num} score={score:.2f} rewards={rewards_str}"
    )


def main():
    for task in TASKS:
        run_task(task)


if __name__ == "__main__":
    main()
