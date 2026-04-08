---
title: Customer Support Triage
emoji: 🎫
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# 🎫 Customer Support Triage — OpenEnv Environment

An AI agent environment for **customer support ticket triage** — a high-impact, real-world workflow
used by support teams at every company with a customer base.

---

## 🌍 Problem Description & Real-World Motivation

Customer support teams handle thousands of tickets daily. Misclassified tickets, wrong urgency
assignments, and poorly drafted responses cost companies money and customer trust.
This environment trains AI agents to autonomously triage tickets the way an expert support
engineer would:

- Identify the category (billing, technical, account, etc.)
- Assign the right urgency (SLA-critical vs. routine)
- Draft empathetic, accurate responses
- Request missing information when needed
- Escalate to the right specialist team
- Flag churn-risk customers

This is directly deployable as a pre-screening layer in any customer support pipeline.

---

## 🏗️ Environment Design

The environment follows the OpenEnv specification with:

- **Typed Pydantic models** for Observation, Action, and State
- **REST API** (`/reset`, `/step`, `/state`) via FastAPI
- **Dense reward function** providing signal at every step
- **3 tasks** of increasing difficulty

### State Machine

```
RESET → [classify] → [set_urgency] → [request_info?] → [draft_response] → [escalate?] → [resolve]
                                                                                              ↓
                                                                                           DONE
```

Each action moves the agent forward through the triage workflow. Steps can be reordered, but
optimal scoring requires the logical sequence above.

---

## 🎯 Task Descriptions

### Easy — `easy_billing_inquiry`
**Difficulty:** Easy | **Max Steps:** 10

A standard-tier customer emails asking about an unexpected charge on their invoice.

**Objective:** Classify as billing, set medium urgency, draft a helpful explanation, resolve.

**Expected score range:** 0.70–0.95 for a competent agent.

---

### Medium — `medium_technical_outage`
**Difficulty:** Medium | **Max Steps:** 15

A premium-tier CTO reports their API is completely down, blocking a production deployment,
with a client demo in 4 hours.

**Objective:** Classify as technical, set HIGH urgency, request diagnostic info (region, error logs,
reproduction steps), escalate to the technical team, draft an empathetic acknowledgment.

**Expected score range:** 0.55–0.80 for a competent agent.

---

### Hard — `hard_enterprise_churn_risk`
**Difficulty:** Hard | **Max Steps:** 20

An enterprise client ($148K/year, 6-week renewal window) sends a complex complaint with:
1. Billing dispute over contract terms
2. GDPR/DPA data residency compliance concern
3. API latency degradation affecting their SLAs

The ticket signals contract termination risk.

**Objective:** Identify CRITICAL urgency, handle all 3 issues, escalate to enterprise account team,
draft a comprehensive executive-level response, flag churn risk in resolution notes.

**Expected score range:** 0.40–0.70 for a frontier model.

---

## 📊 Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `ticket` | object | Full ticket: subject, body, sender info, tier, attachments |
| `step` | int | Current step number |
| `classified` | bool | Whether category has been set |
| `urgency_set` | bool | Whether urgency has been set |
| `response_drafted` | bool | Whether a response has been drafted |
| `current_category` | string | Current ticket category |
| `current_urgency` | string | Current urgency level |
| `escalated` | bool | Whether ticket was escalated |
| `escalation_team` | string | Team escalated to |
| `resolved` | bool | Whether ticket is resolved |
| `info_requested` | bool | Whether additional info was requested |
| `feedback` | string | Feedback from the last action |
| `available_actions` | list | Currently valid action types |

---

## ⚡ Action Space

| Action | Fields | Description |
|--------|--------|-------------|
| `classify` | `category` | Classify ticket into one of 7 categories |
| `set_urgency` | `urgency` | Set urgency: critical/high/medium/low |
| `draft_response` | `response_text` | Write a response to the customer |
| `request_info` | `info_request` | Ask customer for more details |
| `escalate` | `escalation_team` | Route to specialist team |
| `resolve` | `resolution_notes` | Mark ticket as resolved |
| `mark_spam` | — | Mark as spam (penalized if incorrect) |

**Categories:** `billing | technical | account | shipping | refund | general | spam`

**Urgency levels:** `critical | high | medium | low`

---

## 🏆 Reward Logic

Dense rewards at every step:

| Event | Reward |
|-------|--------|
| Correct classification | +0.15 |
| Related (partial) classification | +0.04 |
| Wrong classification | -0.05 |
| Correct urgency | +0.10 |
| Off-by-one urgency | +0.05 |
| Wrong urgency | -0.05 |
| Draft response (base) | +0.10 |
| Quality response bonus | +0.00 to +0.10 |
| Correct escalation | +0.15 |
| Wrong escalation | -0.10 |
| Useful info request | +0.05 to +0.08 |
| Resolve (with response) | +0.15 |
| Loop detection | -0.08 |
| Redundant action | -0.05 |
| False spam mark | -0.15 |

---

## 🔧 Setup Instructions

### Prerequisites
- Python 3.11+
- Docker (for containerized deployment)

### Local Development

```bash
git clone <your-hf-space-repo-url>
cd openenv-support-triage

pip install -r requirements.txt

# Run the server
python app.py
# or
uvicorn app:app --host 0.0.0.0 --port 7860 --reload
```

### Docker

```bash
# Build
docker build -t support-triage-env .

# Run
docker run -p 7860:7860 support-triage-env

# With API credentials for inference
docker run -p 7860:7860 \
  -e HF_TOKEN=your_token \
  -e API_BASE_URL=https://router.huggingface.co/v1 \
  -e MODEL_NAME=Qwen/Qwen2.5-72B-Instruct \
  support-triage-env
```

---

## 🚀 Run Instructions

### Start the environment server

```bash
uvicorn app:app --host 0.0.0.0 --port 7860
```

### Quick API test

```bash
# Reset environment
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task": "easy_billing_inquiry"}'

# Take a step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"task": "easy_billing_inquiry", "action": {"action_type": "classify", "category": "billing"}}'

# Check state
curl http://localhost:7860/state?task=easy_billing_inquiry
```

### Run inference (all 3 tasks)

```bash
export HF_TOKEN=your_token
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct

python inference.py
```

---

## 📋 Example Output

```
[START] task=easy_billing_inquiry env=support_triage model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action={"action_type": "classify", "category": "billing"} reward=0.15 done=false error=null
[STEP] step=2 action={"action_type": "set_urgency", "urgency": "medium"} reward=0.10 done=false error=null
[STEP] step=3 action={"action_type": "draft_response", "response_text": "Hi John, thank you for reaching out..."} reward=0.18 done=false error=null
[STEP] step=4 action={"action_type": "resolve", "resolution_notes": "Explained Premium Add-on charge, offered refund"} reward=0.15 done=true error=null
[END] success=true steps=4 score=0.920 rewards=0.15,0.10,0.18,0.15

[START] task=medium_technical_outage env=support_triage model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action={"action_type": "classify", "category": "technical"} reward=0.15 done=false error=null
[STEP] step=2 action={"action_type": "set_urgency", "urgency": "high"} reward=0.10 done=false error=null
[STEP] step=3 action={"action_type": "request_info", "info_request": "Please provide your region and error logs..."} reward=0.07 done=false error=null
[STEP] step=4 action={"action_type": "escalate", "escalation_team": "technical"} reward=0.15 done=false error=null
[STEP] step=5 action={"action_type": "draft_response", "response_text": "We sincerely apologize for the disruption..."} reward=0.16 done=false error=null
[STEP] step=6 action={"action_type": "resolve", "resolution_notes": "Escalated to technical team, acknowledged urgency"} reward=0.15 done=true error=null
[END] success=true steps=6 score=0.760 rewards=0.15,0.10,0.07,0.15,0.16,0.15

[START] task=hard_enterprise_churn_risk env=support_triage model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action={"action_type": "classify", "category": "billing"} reward=0.15 done=false error=null
[STEP] step=2 action={"action_type": "set_urgency", "urgency": "critical"} reward=0.10 done=false error=null
...
[END] success=true steps=8 score=0.620 rewards=0.15,0.10,...

[SUMMARY] Ran 3 tasks
  [SUCCESS] easy_billing_inquiry | score=0.920 | steps=4
  [SUCCESS] medium_technical_outage | score=0.760 | steps=6
  [SUCCESS] hard_enterprise_churn_risk | score=0.620 | steps=8
  [AVG_SCORE] 0.767
```

---

## 📈 Baseline Scores

| Task | Model | Score | Steps |
|------|-------|-------|-------|
| easy_billing_inquiry | Qwen2.5-72B | ~0.85–0.95 | 4–6 |
| medium_technical_outage | Qwen2.5-72B | ~0.65–0.80 | 5–8 |
| hard_enterprise_churn_risk | Qwen2.5-72B | ~0.50–0.65 | 7–12 |

---

## 📁 Project Structure

```
openenv-support-triage/
├── env/
│   ├── __init__.py
│   ├── environment.py     # Core OpenEnv environment
│   ├── models.py          # Pydantic models (Observation, Action, State)
│   ├── tasks.py           # Task definitions (easy/medium/hard)
│   └── grader.py          # Deterministic scoring graders
├── openenv.yaml           # OpenEnv metadata
├── inference.py           # Baseline inference script
├── app.py                 # FastAPI server for HF Space
├── Dockerfile             # Container configuration
├── requirements.txt
└── README.md
```

---

## 🔒 License

MIT License — Open for research and evaluation use.
