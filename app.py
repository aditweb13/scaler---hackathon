"""
FastAPI application for the Customer Support Triage OpenEnv environment.
Exposes HTTP endpoints compatible with the OpenEnv specification.
"""

import os
import datetime
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from pydantic import BaseModel

from openenv_triage import SupportTriageEnv, Action, list_tasks

app = FastAPI(
    title="Customer Support Triage - OpenEnv",
    description="OpenEnv environment for AI-powered customer support ticket triage.",
    version="1.0.0",
)

# ─── Per-session environment store ──────────────────────────────────────────
# For simplicity (single-user HF Space), we keep one env per task.
_envs: Dict[str, SupportTriageEnv] = {}


def _get_or_create_env(task_name: str) -> SupportTriageEnv:
    if task_name not in _envs:
        _envs[task_name] = SupportTriageEnv(task_name=task_name)
    return _envs[task_name]


# ─── Request/Response schemas ────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task: Optional[str] = "easy_billing_inquiry"


class StepRequest(BaseModel):
    task: Optional[str] = "easy_billing_inquiry"
    action: Dict[str, Any]


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Customer Support Triage - OpenEnv</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary: #6366f1;
                --secondary: #4f46e5;
                --bg: #0f172a;
                --card-bg: #1e293b;
                --text: #f8fafc;
                --accent: #818cf8;
            }
            body {
                font-family: 'Inter', sans-serif;
                background-color: var(--bg);
                color: var(--text);
                margin: 0;
                line-height: 1.6;
            }
            .hero {
                background: linear-gradient(135deg, #4f46e5 0%, #06b6d4 100%);
                padding: 80px 20px;
                text-align: center;
                clip-path: polygon(0 0, 100% 0, 100% 85%, 0 100%);
            }
            .logo-img {
                width: 120px;
                height: 120px;
                margin-bottom: 20px;
                filter: drop-shadow(0 0 15px var(--primary));
                animation: pulse 4s infinite ease-in-out;
            }
            @keyframes pulse {
                0%, 100% { transform: scale(1); filter: drop-shadow(0 0 15px var(--primary)); }
                50% { transform: scale(1.05); filter: drop-shadow(0 0 25px var(--accent)); }
            }
            .hero h1 {
                font-size: 3.5rem;
                font-weight: 800;
                margin-bottom: 20px;
                letter-spacing: -0.025em;
            }
            .hero p {
                font-size: 1.25rem;
                max-width: 800px;
                margin: 0 auto;
                opacity: 0.9;
            }
            .container {
                max-width: 1000px;
                margin: -50px auto 100px;
                padding: 0 20px;
            }
            .card {
                background: var(--card-bg);
                border-radius: 20px;
                padding: 40px;
                box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
                margin-bottom: 40px;
                border: 1px solid rgba(255,255,255,0.05);
            }
            .welcome-speech {
                font-size: 1.1rem;
                font-weight: 300;
                font-style: italic;
                color: var(--accent);
                border-left: 4px solid var(--primary);
                padding-left: 20px;
                margin: 40px 0;
            }
            h2 {
                color: var(--accent);
                font-weight: 600;
                font-size: 1.75rem;
                margin-top: 0;
            }
            .grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
            }
            .endpoint-card {
                background: rgba(15, 23, 42, 0.5);
                padding: 20px;
                border-radius: 12px;
                border: 1px solid rgba(255,255,255,0.1);
                transition: transform 0.3s ease;
            }
            .endpoint-card:hover {
                transform: translateY(-5px);
                border-color: var(--primary);
            }
            .terminal {
                background: #000;
                color: #10b981;
                font-family: 'Courier New', Courier, monospace;
                padding: 20px;
                border-radius: 12px;
                height: 300px;
                overflow-y: auto;
                font-size: 0.85rem;
                border: 1px solid #1e293b;
                box-shadow: inset 0 0 10px rgba(16, 185, 129, 0.2);
                margin-bottom: 40px;
            }
            .terminal-line { margin-bottom: 5px; border-bottom: 1px solid #111; padding-bottom: 2px; }
            .terminal-timestamp { color: #6366f1; margin-right: 10px; }
            .terminal-task { color: #fbbf24; margin-right: 10px; font-weight: bold; }
            .terminal-action { color: #f8fafc; }
            .terminal-reward { color: #ef4444; float: right; }
            .terminal-reward.pos { color: #10b981; }
            
            code {
                background: #000;
                padding: 2px 6px;
                border-radius: 4px;
                color: #fbbf24;
            }
            pre {
                background: #000;
                padding: 20px;
                border-radius: 12px;
                overflow-x: auto;
                color: #a7f3d0;
                font-size: 0.9rem;
            }
            .badge {
                display: inline-block;
                padding: 4px 12px;
                background: var(--primary);
                border-radius: 99px;
                font-size: 0.75rem;
                font-weight: 600;
                margin-right: 10px;
            }
            .status-dot {
                display: inline-block;
                width: 10px;
                height: 10px;
                background: #10b981;
                border-radius: 50%;
                margin-right: 8px;
                box-shadow: 0 0 10px #10b981;
            }
            footer {
                text-align: center;
                padding: 40px;
                opacity: 0.5;
                font-size: 0.8rem;
            }
        </style>
    </head>
    <body>
        <div class="hero">
            <img src="/logo.png" class="logo-img" alt="Logo">
            <h1>Customer Support Triage</h1>
            <p>Empowering AI agents to handle real-world customer service workflows with precision and empathy.</p>
        </div>
        
        <div class="container">
            <div class="card">
                <h2><span class="status-dot"></span> Welcome Speech</h2>
                <div class="welcome-speech">
                    "Welcome to the next generation of clinical and support triaging. This environment is designed 
                    to simulate the high-pressure, complex decision-making of enterprise customer service. 
                    From routine billing to critical production outages, we provide the platform for models to 
                    prove their autonomy, accuracy, and professional tone. We are thrilled to have you here 
                    shaping the future of AI-driven support."
                </div>

                <h2>📡 Live Activity Monitor</h2>
                <div class="terminal" id="terminal">
                    <div class="terminal-line">System initialized. Waiting for actions...</div>
                </div>
                
                <h2>📈 Documentation & Endpoints</h2>
                <p>All endpoints are verified and <code>HEALTHY</code>. Use the Swagger UI at <a href="/docs" style="color:white">/docs</a> for interactive testing.</p>
                
                <div class="grid">
                    <div class="endpoint-card">
                        <h3><span class="badge">POST</span> /reset</h3>
                        <p>Initializes a new session for a specific task.</p>
                        <code>{ "task": "easy_billing_inquiry" }</code>
                    </div>
                    <div class="endpoint-card">
                        <h3><span class="badge">POST</span> /step</h3>
                        <p>Performs an action in the environment.</p>
                        <code>{ "action": { "action_type": "classify", ... } }</code>
                    </div>
                    <div class="endpoint-card">
                        <h3><span class="badge">GET</span> /tasks</h3>
                        <p>Lists all available triage scenarios.</p>
                    </div>
                    <div class="endpoint-card">
                        <h3><span class="badge">GET</span> /health</h3>
                        <p>Heartbeat diagnostic endpoint.</p>
                    </div>
                </div>
                
                <h2 style="margin-top: 40px;">🚀 Quick Start (cURL)</h2>
                <pre>
curl -X POST "https://rajadityaaaaaa-openenv-support-triage.hf.space/reset" \\
     -H "Content-Type: application/json" \\
     -d '{"task": "easy_billing_inquiry"}'</pre>
            </div>
            
            <footer>
                Powered by OpenEnv Architecture & Hugging Face Spaces &copy; 2026
            </footer>
        </div>

        <script>
            async function fetchActivity() {
                try {
                    const res = await fetch('/activity');
                    const data = await res.json();
                    const terminal = document.getElementById('terminal');
                    if (data.activity && data.activity.length > 0) {
                        terminal.innerHTML = '';
                        data.activity.reverse().forEach(act => {
                            const line = document.createElement('div');
                            line.className = 'terminal-line';
                            const rewardClass = act.reward >= 0 ? 'pos' : '';
                            line.innerHTML = `
                                <span class="terminal-timestamp">[${act.timestamp}]</span>
                                <span class="terminal-task">${act.task}</span>
                                <span class="terminal-action">${act.action.toUpperCase()}</span>
                                <span class="terminal-reward ${rewardClass}">${act.reward >= 0 ? '+' : ''}${act.reward.toFixed(2)}</span>
                            `;
                            terminal.appendChild(line);
                        });
                    }
                } catch (e) { console.error("Log fetch failed", e); }
            }
            setInterval(fetchActivity, 3000);
            fetchActivity();
        </script>
    </body>
    </html>
    """
    return html_content


@app.get("/logo.png")
def get_logo():
    logo_path = os.path.join(os.path.dirname(__file__), "logo.png")
    if not os.path.exists(logo_path):
        raise HTTPException(status_code=404, detail="Logo not found")
    return FileResponse(logo_path)


@app.get("/activity")
def get_activity():
    all_actions = []
    for task_name, env in _envs.items():
        if env._state:
            for act in env._state.action_history:
                all_actions.append({
                    "task": task_name,
                    "step": act.get("step", 0),
                    "action": act.get("action_type", "unknown"),
                    "timestamp": act.get("timestamp", "N/A"),
                    "reward": act.get("reward", 0.0)
                })
    return {"activity": sorted(all_actions, key=lambda x: x["timestamp"])[-20:]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
def reset(request: ResetRequest = None):
    task_name = (request.task if request else None) or "easy_billing_inquiry"
    try:
        env = SupportTriageEnv(task_name=task_name)
        _envs[task_name] = env
        obs = env.reset()
        return JSONResponse(content={
            "observation": obs.model_dump(),
            "task": task_name,
            "message": f"Environment reset for task: {task_name}",
        })
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step")
def step(request: StepRequest):
    task_name = request.task or "easy_billing_inquiry"
    env = _envs.get(task_name)
    if env is None:
        raise HTTPException(
            status_code=400,
            detail=f"No active environment for task '{task_name}'. Call /reset first."
        )
    try:
        action = Action(**request.action)
        obs, reward, done, info = env.step(action)
        return JSONResponse(content={
            "observation": obs.model_dump(),
            "reward": reward,
            "done": done,
            "info": info,
        })
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/state")
def get_state(task: str = "easy_billing_inquiry"):
    env = _envs.get(task)
    if env is None:
        raise HTTPException(
            status_code=400,
            detail=f"No active environment for task '{task}'. Call /reset first."
        )
    return JSONResponse(content=env.state())


@app.get("/tasks")
def get_tasks():
    from openenv_triage.tasks import TASKS
    return JSONResponse(content={
        "tasks": [
            {
                "name": t["name"],
                "difficulty": t["difficulty"],
                "description": t["description"],
                "max_steps": t["max_steps"],
            }
            for t in TASKS.values()
        ]
    })


@app.get("/score")
def get_score(task: str = "easy_billing_inquiry"):
    env = _envs.get(task)
    if env is None:
        raise HTTPException(status_code=400, detail=f"No active environment for task '{task}'.")
    score = env.get_final_score()
    return {"task": task, "score": score}


def main():
    import uvicorn
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
