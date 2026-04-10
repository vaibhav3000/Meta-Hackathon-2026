---
title: Email Triage Env
emoji: 📧
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
tags:
  - openenv
---

# Email Triage Environment

An OpenEnv-compliant RL environment where an agent triages real-world emails.

## Motivation

Email triage is a universal real-world task requiring natural language understanding,
prioritization, and structured output. It maps cleanly to RL: each episode is one
email task with a clear correctness criterion.

## Action Space

| Field    | Type   | Description                                      |
|----------|--------|--------------------------------------------------|
| response | string | The agent's text response to the current task    |

## Observation Space

| Field         | Type    | Description                                  |
|---------------|---------|----------------------------------------------|
| task_id       | string  | Unique episode identifier                    |
| task_name     | string  | Name of the current task                     |
| difficulty    | string  | easy / medium / hard                         |
| instruction   | string  | What the agent must do                       |
| email_content | string  | The email or emails to process               |
| feedback      | string  | Grader feedback after step                   |
| reward        | float   | Reward received (0.0 on reset step)          |
| done          | boolean | Whether the episode has ended                |

## Tasks

### classify_priority (easy)
The agent reads a single email and outputs exactly one word: low, medium, high, or urgent.
Grading: exact match "urgent" = 1.0, "high" = 0.35, "medium" = 0.1, else 0.0.

### categorize_and_summarize (medium)
The agent classifies the email category and drafts a one-sentence customer reply.
Format required: CATEGORY: <category> / REPLY: <reply>
Grading: correct category (0.5) + reply present (0.2) + empathy/action keywords (0.3).

### inbox_triage (hard)
The agent ranks five emails by urgency and assigns each to a department.
Format required: RANKINGS: 1=N,...,5=N / DEPARTMENTS: e1=dept,...,e5=dept
Grading: 0.1 per correct rank (partial 0.05 if off by one) + 0.1 per correct department.

## Baseline Performance

| Task                     | Model                          | Score |
|--------------------------|--------------------------------|-------|
| classify_priority        | Llama-3.1-8B-Instruct          | 1.00  |
| categorize_and_summarize | Llama-3.1-8B-Instruct          | 0.70  |
| inbox_triage             | Llama-3.1-8B-Instruct          | 0.45  |

## Setup and Usage

### Run locally with Docker

```bash
docker build -t email-triage-env .
docker run -p 7860:7860 email-triage-env
```

### Test the endpoints

```bash
# Health check
curl http://localhost:7860/health

# Reset (start a task)
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_name": "classify_priority"}'

# Step (submit an answer; use the session_id from reset)
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"session_id": "<SESSION_ID>", "action": {"response": "urgent"}}'
```

### Run inference

```bash
export HF_TOKEN=your_token_here
python inference.py
```
