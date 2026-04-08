"""
Remote Inference Script — Testing against live Hugging Face Space
================================================================
This script calls the REST API endpoints of the deployed environment.
"""

import json
import os
import textwrap
import requests
from typing import Any, Dict, List, Optional
from openai import OpenAI

# ─── Config ──────────────────────────────────────────────────────────────────

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
LLM_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

# TARGET SPACE URL
SPACE_URL = "https://rajadityaaaaaa-openenv-support-triage.hf.space"

BENCHMARK = "support_triage"
MAX_STEPS = 15
TEMPERATURE = 0.2
SUCCESS_SCORE_THRESHOLD = 0.5

# ─── Logging ─────────────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

# ─── LLM Agent ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are an expert customer support AI triaging tickets. 
Respond ONLY with a JSON object.

Mandatory Schema:
{
  "action_type": "<classify | set_urgency | draft_response | escalate | resolve | request_info | mark_spam>",
  "category": "<billing | technical | account | shipping | refund | general | spam>",
  "urgency": "<critical | high | medium | low>",
  "response_text": "text for draft_response",
  "info_request": "text for request_info",
  "escalation_team": "team name",
  "resolution_notes": "notes for resolve"
}

IMPORTANT: 
- Use "action_type" key, NOT "action".
- Categories and urgency must be lowercase exactly as shown above.
""").strip()

def fix_action(raw_json: str) -> Dict[str, Any]:
    """Small self-healing Layer for LLM quirks."""
    try:
        data = json.loads(raw_json)
    except:
        return {"action_type": "classify", "category": "general"}
    
    # 1. Key healing
    if "action" in data and "action_type" not in data:
        data["action_type"] = data.pop("action")
    
    # 2. Category/Urgency healing (lowercase)
    for key in ["category", "urgency"]:
        if key in data and isinstance(data[key], str):
            val = data[key].lower()
            if "billing" in val: data[key] = "billing"
            elif "tech" in val: data[key] = "technical"
            elif "account" in val: data[key] = "account"
            elif "high" in val: data[key] = "high"
            elif "med" in val: data[key] = "medium"
            elif "crit" in val: data[key] = "critical"
            elif "low" in val: data[key] = "low"
            else: data[key] = val.split()[0] # Take first word
            
    return data

def get_agent_action(client: OpenAI, obs_str: str) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Current State: {obs_str}\n\nTake action:"}
    ]
    completion = client.chat.completions.create(
        model=MODEL_NAME, messages=messages, temperature=TEMPERATURE
    )
    raw = (completion.choices[0].message.content or "").strip()
    if "```json" in raw: raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw: raw = raw.split("```")[1].split("```")[0].strip()
    
    return fix_action(raw)

# ─── Run One Episode via API ──────────────────────────────────────────────────────────

def run_remote_episode(client: OpenAI, task_name: str) -> Dict[str, Any]:
    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
    rewards = []
    
    # 1. Reset
    resp = requests.post(f"{SPACE_URL}/reset", json={"task": task_name})
    if resp.status_code != 200:
        print(f"Failed to reset: {resp.text}")
        return {}
    
    data = resp.json()
    obs = data["observation"]
    
    steps_taken = 0
    success = False
    
    for step in range(1, MAX_STEPS + 1):
        # 2. Get LLM Action
        action_dict = get_agent_action(client, str(obs))
        
        # 3. Step in Remote Env
        step_resp = requests.post(f"{SPACE_URL}/step", json={
            "task": task_name,
            "action": action_dict
        })
        
        if step_resp.status_code != 200:
            log_step(step, json.dumps(action_dict), 0.0, False, f"API Error: {step_resp.status_code} - {step_resp.text[:100]}")
            break
            
        res = step_resp.json()
        obs = res["observation"]
        reward = res["reward"]
        done = res["done"]
        
        rewards.append(reward)
        steps_taken = step
        log_step(step, json.dumps(action_dict), reward, done, None)
        
        if done: break

    # 4. Get Score
    score_resp = requests.get(f"{SPACE_URL}/score", params={"task": task_name})
    score = score_resp.json().get("score", 0.0)
    success = score >= SUCCESS_SCORE_THRESHOLD
    
    log_end(success, steps_taken, score, rewards)
    return {"task": task_name, "score": score, "success": success}

def main():
    client = OpenAI(base_url=LLM_BASE_URL, api_key=API_KEY)
    # Get task list from API
    tasks_resp = requests.get(f"{SPACE_URL}/tasks")
    tasks = [t["name"] for t in tasks_resp.json()["tasks"]]
    
    for task in tasks:
        run_remote_episode(client, task)

if __name__ == "__main__":
    if not API_KEY:
        print("Error: HF_TOKEN not set.")
    else:
        main()
