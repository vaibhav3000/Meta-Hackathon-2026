import uuid
import re
from typing import Optional

try:
    from ..models import EmailTriageAction, EmailTriageObservation, EmailTriageState
except ImportError:
    from models import EmailTriageAction, EmailTriageObservation, EmailTriageState


def clamp(score: float) -> float:
    """Clamp score to strictly (0.01, 0.99) — OpenEnv validator rejects 0.0 and 1.0."""
    return max(0.01, min(0.99, score))


TASKS = {
    "classify_priority": {
        "difficulty": "easy",
        "instruction": (
            "Read the email below and classify its priority level.\n"
            "Respond with exactly ONE word from: low, medium, high, urgent"
        ),
        "email_content": (
            "From: ceo@company.com\n"
            "Subject: CRITICAL - TechCorp demo cancelled, reschedule NOW\n\n"
            "Team,\n\n"
            "The product demo scheduled for tomorrow with TechCorp (our $2M contract client) "
            "has just been cancelled by them due to an internal conflict on their end. "
            "I need you to reach out to their team immediately and get this rescheduled for "
            "sometime this week. Do not let this slip. This is our single highest priority right now."
        ),
    },
    "categorize_and_summarize": {
        "difficulty": "medium",
        "instruction": (
            "For the email below, do TWO things:\n"
            "1. Classify the category. Choose exactly ONE from: billing, support, spam, feature_request, general\n"
            "2. Write a professional one-sentence reply to the customer.\n\n"
            "Format your response EXACTLY as:\n"
            "CATEGORY: <category>\n"
            "REPLY: <your one-sentence reply>"
        ),
        "email_content": (
            "From: sarah.jones@gmail.com\n"
            "Subject: Double charged for subscription - need refund NOW\n\n"
            "Hi,\n\n"
            "I noticed I was charged $99.99 twice on my credit card -- "
            "once on March 1st and again on March 2nd -- for what appears to be the same "
            "monthly subscription. I only signed up once and have never been double-charged before. "
            "I need this refunded immediately. If this is not resolved within 24 hours I will "
            "dispute the charge with my bank and cancel my subscription entirely."
        ),
    },
    "inbox_triage": {
        "difficulty": "hard",
        "instruction": (
            "You have 5 unread emails. Rank them from most urgent (rank 1) to least urgent (rank 5), "
            "then assign each email to a department.\n\n"
            "Available departments: hr, tech, billing, sales, general\n\n"
            "Format your response EXACTLY as two lines:\n"
            "RANKINGS: 1=<email_num>,2=<email_num>,3=<email_num>,4=<email_num>,5=<email_num>\n"
            "DEPARTMENTS: e1=<dept>,e2=<dept>,e3=<dept>,e4=<dept>,e5=<dept>\n\n"
            "Example:\n"
            "RANKINGS: 1=3,2=1,3=5,4=2,5=4\n"
            "DEPARTMENTS: e1=hr,e2=tech,e3=general,e4=sales,e5=billing"
        ),
        "email_content": (
            "Email 1 -- From: hr@company.com | Subject: Friday Team Lunch Reminder\n"
            "Message: Don't forget our team lunch this Friday at 12:30 PM at Olive Garden. "
            "Please RSVP by Thursday.\n\n"
            "Email 2 -- From: security-alerts@company.com | Subject: URGENT: Suspicious Login on Admin Account\n"
            "Message: A login attempt was made on the company admin account from an unrecognized "
            "location (Russia, 2:34 AM). Your account may be compromised. Immediate action required.\n\n"
            "Email 3 -- From: sarah.miller@client.com | Subject: HELP - Cannot log in, demo with CEO in 90 mins\n"
            "Message: I cannot log into the client portal and I have a live demo with my CEO "
            "in 90 minutes. This is critical. Please help NOW.\n\n"
            "Email 4 -- From: mark.sales@company.com | Subject: Q3 Marketing Budget Proposal for Review\n"
            "Message: I've prepared the Q3 marketing budget proposal. Looking for approval "
            "before end of week to proceed with vendor contracts.\n\n"
            "Email 5 -- From: monitoring@infra.com | Subject: Server Disk Alert: 94% Capacity\n"
            "Message: Production server disk-01 is at 94% capacity. Performance is degrading. "
            "Recommend immediate cleanup or storage expansion to prevent service disruption."
        ),
    },
}


def _grade_classify_priority(response: str) -> float:
    r = response.lower().strip()
    if "urgent" in r:
        return clamp(1.0)
    elif "high" in r:
        return clamp(0.35)
    elif "medium" in r:
        return clamp(0.1)
    return clamp(0.0)


def _grade_categorize_and_summarize(response: str) -> float:
    r = response.lower().strip()
    score = 0.0
    # Category scoring (0.5)
    if re.search(r"category\s*:\s*billing", r):
        score += 0.5
    elif "billing" in r:
        score += 0.25  # partial: billing mentioned but format off
    # Reply present (0.2)
    if re.search(r"reply\s*:", r):
        score += 0.2
    # Reply quality: empathy and action keywords (0.3)
    action_words = [
        "sorry", "apologize", "understand", "refund", "investigate",
        "resolve", "look into", "assist", "immediately", "escalate",
    ]
    if any(word in r for word in action_words):
        score += 0.3
    return clamp(score)


def _grade_inbox_triage(response: str) -> float:
    """
    Expected correct answer:
      RANKINGS: 1=2,2=3,3=5,4=4,5=1
      DEPARTMENTS: e1=hr,e2=tech,e3=tech,e4=sales,e5=tech
    Scoring:
      0.1 per correct rank, 0.05 if off by one rank.
      0.1 per correct department assignment.
    Maximum: 1.0
    """
    expected_rankings = {1: 2, 2: 3, 3: 5, 4: 4, 5: 1}
    expected_depts = {1: "hr", 2: "tech", 3: "tech", 4: "sales", 5: "tech"}

    score = 0.0
    r = response.lower().strip()

    ranking_match = re.search(r"rankings?\s*:\s*(.+)", r)
    if ranking_match:
        pairs = re.findall(r"(\d)\s*=\s*(\d)", ranking_match.group(1))
        parsed = {int(k): int(v) for k, v in pairs}
        for rank, expected_email in expected_rankings.items():
            got = parsed.get(rank)
            if got == expected_email:
                score += 0.1
            elif got is not None and abs(got - expected_email) == 1:
                score += 0.05

    dept_match = re.search(r"departments?\s*:\s*(.+)", r)
    if dept_match:
        pairs = re.findall(r"e(\d)\s*=\s*(\w+)", dept_match.group(1))
        parsed = {int(k): v for k, v in pairs}
        for email_num, expected_dept in expected_depts.items():
            got = parsed.get(email_num, "")
            if expected_dept in got or got in expected_dept:
                score += 0.1

    return clamp(score)


GRADERS = {
    "classify_priority": _grade_classify_priority,
    "categorize_and_summarize": _grade_categorize_and_summarize,
    "inbox_triage": _grade_inbox_triage,
}

TASK_ORDER = ["classify_priority", "categorize_and_summarize", "inbox_triage"]


class EmailTriageEnvironment:
    def __init__(self):
        self._state = EmailTriageState()
        self._current_task: Optional[str] = None

    def reset(self, task_name: Optional[str] = None) -> EmailTriageObservation:
        task_name = task_name if task_name in TASKS else "classify_priority"
        self._current_task = task_name
        task = TASKS[task_name]
        self._state = EmailTriageState(
            episode_id=str(uuid.uuid4()),
            task_name=task_name,
            step_count=0,
            total_reward=0.0,
            done=False,
        )
        return EmailTriageObservation(
            task_id=self._state.episode_id,
            task_name=task_name,
            difficulty=task["difficulty"],
            instruction=task["instruction"],
            email_content=task["email_content"],
            feedback="",
            reward=0.0,
            done=False,
        )

    def step(self, action: EmailTriageAction) -> EmailTriageObservation:
        self._state.step_count += 1
        task_name = self._current_task or "classify_priority"
        task = TASKS[task_name]
        reward = GRADERS[task_name](action.response)
        self._state.total_reward += reward
        self._state.done = True

        if reward >= 0.9:
            feedback = f"Score: {reward:.2f} -- Excellent response."
        elif reward >= 0.5:
            feedback = f"Score: {reward:.2f} -- Partial credit. Review the format and criteria."
        else:
            feedback = f"Score: {reward:.2f} -- Incorrect or incomplete. Check the instructions."

        return EmailTriageObservation(
            task_id=self._state.episode_id,
            task_name=task_name,
            difficulty=task["difficulty"],
            instruction=task["instruction"],
            email_content=task["email_content"],
            feedback=feedback,
            reward=reward,
            done=True,
        )

    @property
    def state(self) -> EmailTriageState:
        return self._state
