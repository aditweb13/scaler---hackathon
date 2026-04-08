"""
Inference Script — Customer Support Triage OpenEnv
===================================================
MANDATORY FORMAT:
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>

Environment variables:
    API_BASE_URL   The API endpoint for the LLM.
    MODEL_NAME     The model identifier.
    HF_TOKEN       Your Hugging Face / API key.
"""

import json
import os
import textwrap
from typing import Any, Dict, List, Optional

from openai import OpenAI

from openenv_triage import SupportTriageEnv, Action, ActionType, TicketCategory, UrgencyLevel, list_tasks

# ─── Config ──────────────────────────────────────────────────────────────────

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
BENCHMARK = "support_triage"
MAX_STEPS_OVERRIDE = int(os.getenv("MAX_STEPS", "0"))  # 0 = use task default
TEMPERATURE = 0.2
MAX_TOKENS = 512
SUCCESS_SCORE_THRESHOLD = 0.5


# ─── Logging ─────────────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ─── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are an expert customer support agent AI. You will receive a customer support ticket 
and the current environment state. You must take ONE action per turn to triage the ticket.

Available actions and their JSON format:

1. Classify the ticket:
   {"action_type": "classify", "category": "<billing|technical|account|shipping|refund|general|spam>"}

2. Set urgency:
   {"action_type": "set_urgency", "urgency": "<critical|high|medium|low>"}

3. Draft a response:
   {"action_type": "draft_response", "response_text": "<your response to the customer>"}

4. Request more information:
   {"action_type": "request_info", "info_request": "<what info you need and why>"}

5. Escalate the ticket:
   {"action_type": "escalate", "escalation_team": "<technical|billing|enterprise_account|legal|general>"}

6. Resolve the ticket:
   {"action_type": "resolve", "resolution_notes": "<summary of resolution and any follow-up notes>"}

7. Mark as spam:
   {"action_type": "mark_spam"}

STRATEGY:
- Always classify first, then set urgency
- For complex tickets, request info before drafting response
- Escalate when the issue requires specialist teams
- Include "churn", "renewal", or "retention" in resolution_notes for enterprise clients at risk
- Draft a thorough, empathetic response before resolving
- Resolve only after you've drafted a response

Respond ONLY with a valid JSON object for the action. No explanation, no markdown, just JSON.
""").strip()


# ─── Observation Formatter ────────────────────────────────────────────────────

def format_observation(obs: Dict[str, Any], step: int) -> str:
    ticket = obs.get("ticket", {})
    lines = [
        f"=== Step {step} ===",
        f"TICKET ID: {ticket.get('ticket_id', 'N/A')}",
        f"SUBJECT: {ticket.get('subject', '')}",
        f"SENDER: {ticket.get('sender_email', '')} (Tier: {ticket.get('sender_tier', 'standard')})",
        f"PREVIOUS TICKETS: {ticket.get('previous_tickets', 0)}",
        f"HOURS SINCE SUBMITTED: {ticket.get('hours_since_submitted', 0)}",
        "",
        f"BODY:\n{ticket.get('body', '')}",
        "",
        "--- CURRENT STATE ---",
        f"Classified: {obs.get('classified', False)} | Category: {obs.get('current_category', 'N/A')}",
        f"Urgency Set: {obs.get('urgency_set', False)} | Urgency: {obs.get('current_urgency', 'N/A')}",
        f"Response Drafted: {obs.get('response_drafted', False)}",
        f"Info Requested: {obs.get('info_requested', False)}",
        f"Escalated: {obs.get('escalated', False)} | Team: {obs.get('escalation_team', 'N/A')}",
        f"Resolved: {obs.get('resolved', False)}",
        "",
        f"Last feedback: {obs.get('feedback', '')}",
        f"Available actions: {', '.join(obs.get('available_actions', []))}",
    ]
    return "\n".join(lines)


# ─── Agent ────────────────────────────────────────────────────────────────────

def get_agent_action(
    client: OpenAI,
    obs: Dict[str, Any],
    step: int,
    history: List[Dict],
) -> Optional[Action]:
    """Call the LLM and parse the returned action JSON."""
    user_prompt = format_observation(obs, step)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Add last 3 turns for context
    for h in history[-3:]:
        messages.append({"role": "user", "content": h["obs"]})
        messages.append({"role": "assistant", "content": h["action_json"]})
    messages.append({"role": "user", "content": user_prompt})

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        raw = (completion.choices[0].message.content or "").strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        action_dict = json.loads(raw)
        action = Action(**action_dict)
        return action, raw

    except json.JSONDecodeError as e:
        print(f"[DEBUG] JSON parse error: {e} | raw: {raw[:200]}", flush=True)
        # Fallback: classify as general
        fallback = Action(action_type=ActionType.CLASSIFY, category=TicketCategory.GENERAL)
        return fallback, '{"action_type": "classify", "category": "general"}'

    except Exception as e:
        print(f"[DEBUG] Agent error at step {step}: {e}", flush=True)
        fallback = Action(action_type=ActionType.CLASSIFY, category=TicketCategory.GENERAL)
        return fallback, '{"action_type": "classify", "category": "general"}'


# ─── Run One Episode ──────────────────────────────────────────────────────────

def run_episode(client: OpenAI, task_name: str) -> Dict[str, Any]:
    """Run one full episode and return results dict."""
    env = SupportTriageEnv(task_name=task_name)
    max_steps = env._task_config["max_steps"]
    if MAX_STEPS_OVERRIDE > 0:
        max_steps = MAX_STEPS_OVERRIDE

    rewards: List[float] = []
    steps_taken = 0
    success = False
    score = 0.0
    history = []

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs_obj = env.reset()
        obs = obs_obj.model_dump()

        for step in range(1, max_steps + 1):
            if obs.get("resolved", False):
                break

            result = get_agent_action(client, obs, step, history)
            if result is None:
                log_step(step=step, action="null", reward=0.0, done=False, error="agent_returned_none")
                break

            action, action_json = result

            try:
                obs_obj, reward, done, info = env.step(action)
                obs = obs_obj.model_dump()
                error_msg = None
            except Exception as e:
                reward = 0.0
                done = False
                error_msg = str(e)[:100]
                obs = obs if obs else {}

            rewards.append(reward)
            steps_taken = step

            log_step(
                step=step,
                action=action_json.replace("\n", " "),
                reward=reward,
                done=done,
                error=error_msg,
            )

            history.append({"obs": format_observation(obs, step), "action_json": action_json})

            if done:
                break

        score = env.get_final_score()
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {"task": task_name, "success": success, "score": score, "steps": steps_taken}


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    tasks = list_tasks()

    all_results = []
    for task_name in tasks:
        result = run_episode(client, task_name)
        all_results.append(result)

    # Summary
    print(f"\n[SUMMARY] Ran {len(all_results)} tasks", flush=True)
    for r in all_results:
        status = "SUCCESS" if r["success"] else "FAIL"
        print(
            f"  [{status}] {r['task']} | score={r['score']:.3f} | steps={r['steps']}",
            flush=True,
        )
    avg = sum(r["score"] for r in all_results) / len(all_results) if all_results else 0.0
    print(f"  [AVG_SCORE] {avg:.3f}", flush=True)


if __name__ == "__main__":
    main()
