"""
FastAPI server for Co-Scientist frontend.
Provides REST API and WebSocket endpoints for real-time log streaming.
"""

import asyncio
import json
import logging
import queue
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import jwt as pyjwt
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Co-Scientist API",
    description="API for autonomous AI research assistant",
    version="1.0.0"
)

# CORS middleware for frontend
import os as _os
_cors_origins = _os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:4321,http://localhost:5555,http://localhost:8888").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ---------------------------------------------------------------------------
# API key authentication + Google OAuth + JWT sessions
# ---------------------------------------------------------------------------
API_SECRET_KEY = _os.getenv("API_SECRET_KEY")
FIREBASE_PROJECT_ID = _os.getenv("FIREBASE_PROJECT_ID", "axion-orbital")
JWT_SECRET = _os.getenv("API_SECRET_KEY", "dev-secret-key-change-in-production")
JWT_ALGORITHM = "HS256"


def _verify_firebase_token(token: str) -> dict:
    """Verify a Firebase ID token and return the decoded claims."""
    try:
        claims = google_id_token.verify_firebase_token(
            token, google_requests.Request(), audience=FIREBASE_PROJECT_ID
        )
        return claims
    except Exception:
        return None


async def verify_api_key(request: Request):
    if not API_SECRET_KEY and not FIREBASE_PROJECT_ID:
        return  # Auth disabled for local development
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing authorization")
    token = auth[7:]
    # Try API key first (for CI/scripts)
    if API_SECRET_KEY and token == API_SECRET_KEY:
        return
    # Try Firebase ID token
    claims = _verify_firebase_token(token)
    if claims:
        return
    # Try legacy JWT
    try:
        pyjwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return
    except Exception:
        pass
    raise HTTPException(status_code=401, detail="Invalid credentials")


# ---------------------------------------------------------------------------
# In-memory rate limiter
# ---------------------------------------------------------------------------
from collections import defaultdict
import time as _time

_rate_limits = defaultdict(list)  # ip -> [timestamps]
RATE_LIMIT_MAX = 5  # max runs per hour
RATE_LIMIT_WINDOW = 3600  # 1 hour


def check_rate_limit(request: Request):
    if not API_SECRET_KEY:
        return  # Skip rate limiting in local dev
    ip = request.client.host if request.client else "unknown"
    now = _time.time()
    _rate_limits[ip] = [t for t in _rate_limits[ip] if now - t < RATE_LIMIT_WINDOW]
    if len(_rate_limits[ip]) >= RATE_LIMIT_MAX:
        raise HTTPException(status_code=429, detail="Rate limited: max 5 runs per hour")
    _rate_limits[ip].append(now)


# Store active WebSocket connections per run
active_connections: Dict[str, List[WebSocket]] = {}

# ---------------------------------------------------------------------------
# Persistent run store (JSON-file-backed)
# ---------------------------------------------------------------------------
OUTPUTS_ROOT = Path(__file__).resolve().parents[3] / "outputs"
_RUNS_DB = OUTPUTS_ROOT / ".runs_db.json"


def _load_runs_db():
    if _RUNS_DB.exists():
        try:
            return json.loads(_RUNS_DB.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_runs_db(data):
    _RUNS_DB.parent.mkdir(parents=True, exist_ok=True)
    _RUNS_DB.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


runs = _load_runs_db()

# Expert-in-the-loop: pending items from the API
_pending_feedback: Dict[str, List[str]] = {}
_pending_hypotheses: Dict[str, List[dict]] = {}
_pending_goal_refinements: Dict[str, str] = {}

# Per-user budget tracking
_user_budgets: Dict[str, float] = {}  # email -> total_spent_usd
USER_BUDGET_LIMIT = float(_os.getenv("USER_BUDGET_LIMIT", "100.0"))


def get_pending_expert_input(run_id: str) -> Dict[str, Any]:
    """Retrieve and clear any pending expert input for a run.

    Called by the supervisor at the start of each iteration to consume
    queued feedback, hypotheses, and goal refinements injected via the
    REST API while the pipeline is running.
    """
    result: Dict[str, Any] = {
        "feedback": _pending_feedback.pop(run_id, []),
        "hypotheses": _pending_hypotheses.pop(run_id, []),
        "goal_refinement": _pending_goal_refinements.pop(run_id, None),
    }
    return result


class ResearchRequest(BaseModel):
    """Request model for starting a research run."""
    goal: Optional[str] = None
    prompt: Optional[str] = None
    options: Optional[dict] = None

    def get_prompt(self) -> str:
        return self.goal or self.prompt or ""


class RunStatus(BaseModel):
    """Response model for run status."""
    run_id: str
    status: str
    phase: Optional[str] = None
    progress: Optional[float] = None
    started_at: str
    logs: List[str] = []


class ConnectionManager:
    """Manages WebSocket connections for real-time updates."""
    
    def __init__(self):
        self.active_connections: Dict[str, List[WebSocket]] = {}
    
    async def connect(self, websocket: WebSocket, run_id: str):
        await websocket.accept()
        if run_id not in self.active_connections:
            self.active_connections[run_id] = []
        self.active_connections[run_id].append(websocket)
        logger.info(f"WebSocket connected for run {run_id}")
    
    def disconnect(self, websocket: WebSocket, run_id: str):
        if run_id in self.active_connections:
            if websocket in self.active_connections[run_id]:
                self.active_connections[run_id].remove(websocket)
            if not self.active_connections[run_id]:
                del self.active_connections[run_id]
        logger.info(f"WebSocket disconnected for run {run_id}")
    
    async def broadcast(self, run_id: str, message: dict):
        if run_id in self.active_connections:
            disconnected = []
            for connection in self.active_connections[run_id]:
                try:
                    await connection.send_json(message)
                except Exception as e:
                    logger.error(f"Error sending to websocket: {e}")
                    disconnected.append(connection)
            # Clean up disconnected sockets
            for conn in disconnected:
                self.disconnect(conn, run_id)


manager = ConnectionManager()


@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "ok", "service": "co-scientist-api", "version": "1.0.0"}


@app.get("/api/health")
async def health_check():
    """Detailed health check."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "active_runs": len(runs),
        "active_connections": sum(len(c) for c in manager.active_connections.values())
    }


# ---------------------------------------------------------------------------
# Google OAuth endpoints
# ---------------------------------------------------------------------------

@app.post("/api/auth/google")
async def google_login(body: dict):
    token = body.get("credential", "")
    if not token:
        raise HTTPException(status_code=400, detail="Missing credential")
    try:
        idinfo = google_id_token.verify_oauth2_token(
            token, google_requests.Request(), GOOGLE_CLIENT_ID
        )
        email = idinfo.get("email", "")
        name = idinfo.get("name", "")
        picture = idinfo.get("picture", "")

        session_token = pyjwt.encode(
            {"email": email, "name": name, "picture": picture},
            JWT_SECRET,
            algorithm=JWT_ALGORITHM,
        )
        return {
            "token": session_token,
            "user": {"email": email, "name": name, "picture": picture},
        }
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid Google token: {exc}")


@app.get("/api/auth/me")
async def get_current_user(request: Request):
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return {"user": None}
    try:
        payload = pyjwt.decode(auth[7:], JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return {"user": payload}
    except Exception:
        return {"user": None}


# ---- GPU & Instance endpoints ----
ALL_GPU_TYPES = {
    "gpu_1x_h100_sxm5": {"name": "1x H100 80GB SXM5", "vram": "80GB", "price": "$2.49/hr"},
    "gpu_1x_gh200": {"name": "1x GH200 96GB", "vram": "96GB", "price": "$2.49/hr"},
    "gpu_8x_h100_sxm5": {"name": "8x H100 80GB SXM5", "vram": "640GB", "price": "$23.92/hr"},
    "gpu_1x_a100_sxm4": {"name": "1x A100 80GB SXM4", "vram": "80GB", "price": "$1.29/hr"},
    "gpu_8x_a100_80gb_sxm4": {"name": "8x A100 80GB SXM4", "vram": "640GB", "price": "$10.32/hr"},
    "gpu_1x_a10": {"name": "1x A10 24GB", "vram": "24GB", "price": "$0.60/hr"},
    "gpu_1x_a6000": {"name": "1x A6000 48GB", "vram": "48GB", "price": "$0.80/hr"},
}

@app.get("/api/running-instances")
async def running_instances():
    """List currently running Lambda instances that can be reused."""
    try:
        from co_scientist.config import get_settings
        settings = get_settings()
        if not settings.lambda_api_key:
            return {"instances": []}
        from co_scientist.infra.lambda_api import LambdaAPIClient
        client = LambdaAPIClient(api_key=settings.lambda_api_key, base_url="https://cloud.lambdalabs.com/api/v1")
        data = client.list_instances()
        instances = []
        for inst in data.get("instances", []):
            if isinstance(inst, dict) and inst.get("status") == "active":
                raw_ip = inst.get("ip", "")
                masked_ip = raw_ip[:raw_ip.rfind(".")] + ".***" if raw_ip and "." in raw_ip else raw_ip
                instances.append({
                    "id": inst.get("id", ""),
                    "ip": masked_ip,
                    "instance_type": inst.get("instance_type", {}).get("name", "") if isinstance(inst.get("instance_type"), dict) else str(inst.get("instance_type", "")),
                    "region": inst.get("region", {}).get("name", "") if isinstance(inst.get("region"), dict) else str(inst.get("region", "")),
                    "status": inst.get("status", ""),
                })
        return {"instances": instances}
    except Exception as exc:
        logger.warning("Failed to list instances: %s", exc)
        return {"instances": []}


@app.get("/api/gpu-availability")
async def gpu_availability():
    """Check which GPUs are available on Lambda right now."""
    try:
        from co_scientist.config import get_settings
        settings = get_settings()
        if not settings.lambda_api_key:
            return {"gpus": [{"id": k, "name": v["name"], "vram": v["vram"], "price": v["price"], "available": False, "reason": "API key not configured"} for k, v in ALL_GPU_TYPES.items()]}

        from co_scientist.infra.lambda_api import LambdaAPIClient
        client = LambdaAPIClient(api_key=settings.lambda_api_key, base_url="https://cloud.lambdalabs.com/api/v1")
        availability = client.check_gpu_availability(list(ALL_GPU_TYPES.keys()))

        gpus = []
        for gpu_id, gpu_info in ALL_GPU_TYPES.items():
            gpus.append({
                "id": gpu_id,
                "name": gpu_info["name"],
                "vram": gpu_info["vram"],
                "price": gpu_info["price"],
                "available": availability.get(gpu_id, False),
            })
        return {"gpus": gpus}
    except Exception as exc:
        logger.warning("GPU availability check failed: %s", exc)
        return {"gpus": [{"id": k, "name": v["name"], "vram": v["vram"], "price": v["price"], "available": False} for k, v in ALL_GPU_TYPES.items()]}


@app.post("/api/run", dependencies=[Depends(verify_api_key), Depends(check_rate_limit)])
async def start_research(request: ResearchRequest, background_tasks: BackgroundTasks, raw_request: Request):
    """
    Start a new research run.
    Returns a run_id that can be used to track progress via WebSocket.
    """
    # Extract user email from JWT for budget tracking
    auth = raw_request.headers.get("Authorization", "")
    user_email = "anonymous"
    if auth.startswith("Bearer "):
        try:
            payload = pyjwt.decode(auth[7:], JWT_SECRET, algorithms=[JWT_ALGORITHM])
            user_email = payload.get("email", "anonymous")
        except Exception:
            pass

    spent = _user_budgets.get(user_email, 0.0)
    if spent >= USER_BUDGET_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=f"Budget limit reached: ${spent:.2f} / ${USER_BUDGET_LIMIT:.2f}",
        )

    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    runs[run_id] = {
        "run_id": run_id,
        "status": "initializing",
        "phase": "startup",
        "progress": 0.0,
        "prompt": request.prompt,
        "goal": request.get_prompt(),
        "options": request.options or {},
        "started_at": datetime.now().isoformat(),
        "logs": []
    }
    _save_runs_db(runs)

    # Start the research pipeline in background
    background_tasks.add_task(run_research_pipeline, run_id, request.get_prompt(), request.options or {})

    return {"run_id": run_id, "status": "started"}


# ---- PDF upload endpoint for reference papers ----



@app.get("/api/run/{run_id}")
async def get_run_status(run_id: str):
    """Get the current status of a research run."""
    if run_id not in runs:
        raise HTTPException(status_code=404, detail="Run not found")
    return runs[run_id]


@app.get("/api/runs")
async def list_runs():
    """List all research runs (in-memory + on-disk history)."""
    all_runs = list(runs.values())
    # Also scan outputs/ for past runs with saved logs
    if OUTPUTS_ROOT.exists():
        for d in sorted(OUTPUTS_ROOT.iterdir(), reverse=True):
            if d.is_dir() and d.name.startswith("run_"):
                rid = d.name
                if any(r.get("run_id") == rid for r in all_runs):
                    continue
                log_file = d / "frontend_logs.json"
                goal_text = ""
                if (d / "literature_review.md").exists():
                    try:
                        header = (d / "literature_review.md").read_text(encoding="utf-8")[:300]
                        import re as _re
                        m = _re.search(r"\*\*Goal:\*\*\s*(.+)", header)
                        if m:
                            goal_text = m.group(1).strip()
                    except Exception:
                        pass
                all_runs.append({
                    "run_id": rid,
                    "status": "completed" if (d / "paper" / "main.tex").exists() else "finished",
                    "phase": "complete",
                    "progress": 1.0,
                    "prompt": goal_text,
                    "started_at": rid.replace("run_", "")[:15],
                    "has_logs": log_file.exists(),
                    "has_pdf": (d / "paper" / "main.pdf").exists(),
                })
    return {"runs": all_runs}


@app.get("/api/run/{run_id}/logs")
async def get_run_logs(run_id: str):
    """Return saved logs for a past run."""
    # Check in-memory first
    if run_id in runs and runs[run_id].get("logs"):
        return {"logs": runs[run_id]["logs"]}
    # Check on-disk
    log_file = OUTPUTS_ROOT / run_id / "frontend_logs.json"
    if log_file.exists():
        return {"logs": json.loads(log_file.read_text(encoding="utf-8"))}
    raise HTTPException(status_code=404, detail="Logs not found")


# ---- PDF endpoint: serve the generated paper PDF ----

@app.get("/api/paper/{run_id}")
async def get_paper(run_id: str):
    """Serve the generated paper PDF for a given run."""
    # Try the specific run directory first
    pdf_path = OUTPUTS_ROOT / run_id / "paper" / "main.pdf"
    if pdf_path.exists():
        return FileResponse(str(pdf_path), media_type="application/pdf", filename="co_scientist_paper.pdf")
    # Fallback: find the most recent run with a PDF
    if OUTPUTS_ROOT.exists():
        for d in sorted(OUTPUTS_ROOT.iterdir(), reverse=True):
            candidate = d / "paper" / "main.pdf"
            if candidate.exists():
                return FileResponse(str(candidate), media_type="application/pdf", filename="co_scientist_paper.pdf")
    raise HTTPException(status_code=404, detail="Paper PDF not found")


# ---------------------------------------------------------------------------
# Expert-in-the-loop endpoints
# ---------------------------------------------------------------------------


def _persist_expert_input(run_id: str) -> None:
    """Save current pending expert input to disk for crash recovery."""
    data = {
        "feedback": _pending_feedback.get(run_id, []),
        "hypotheses": _pending_hypotheses.get(run_id, []),
        "goal_refinement": _pending_goal_refinements.get(run_id),
    }
    path = OUTPUTS_ROOT / run_id / "expert_input.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@app.post("/api/run/{run_id}/feedback", dependencies=[Depends(verify_api_key)])
async def inject_feedback(run_id: str, body: dict):
    """Inject expert feedback mid-run. Stored and picked up by the supervisor
    at the start of its next iteration so all agents can incorporate it."""
    feedback_text = (body.get("feedback", "") or "").strip()
    if not feedback_text:
        raise HTTPException(status_code=400, detail="feedback field required")
    if len(feedback_text) > 5000:
        raise HTTPException(status_code=400, detail="feedback too long (max 5000 chars)")
    _pending_feedback.setdefault(run_id, []).append(feedback_text)
    logger.info("Expert feedback queued for run %s: %s", run_id, feedback_text[:120])
    _persist_expert_input(run_id)
    return {"status": "ok", "message": "Feedback queued for next supervisor iteration"}


@app.post("/api/run/{run_id}/hypothesis", dependencies=[Depends(verify_api_key)])
async def inject_hypothesis(run_id: str, body: dict):
    """Inject a scientist's own hypothesis into the tournament.

    The hypothesis will be added to the research state at the start of
    the next supervisor iteration and will participate in ranking,
    reflection, and evolution like any LLM-generated hypothesis.
    """
    title = (body.get("title", "") or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="title field required")
    if len(title) > 500:
        raise HTTPException(status_code=400, detail="title too long (max 500 chars)")
    hyp_data = {
        "title": title,
        "description": body.get("description", ""),
        "rationale": body.get("rationale", "Expert-provided hypothesis"),
        "proposal": body.get("proposal", ""),
    }
    _pending_hypotheses.setdefault(run_id, []).append(hyp_data)
    logger.info("Expert hypothesis queued for run %s: %s", run_id, title[:80])
    _persist_expert_input(run_id)
    return {"status": "ok", "message": "Hypothesis queued for next supervisor iteration"}


@app.post("/api/run/{run_id}/refine-goal", dependencies=[Depends(verify_api_key)])
async def refine_goal(run_id: str, body: dict):
    """Refine the research goal mid-run.

    The new goal replaces the existing one at the start of the next
    supervisor iteration, causing all subsequent agent calls to work
    towards the updated research direction.
    """
    new_goal = (body.get("goal", "") or "").strip()
    if not new_goal:
        raise HTTPException(status_code=400, detail="goal field required")
    if len(new_goal) > 2000:
        raise HTTPException(status_code=400, detail="goal too long (max 2000 chars)")
    _pending_goal_refinements[run_id] = new_goal
    logger.info("Goal refinement queued for run %s: %s", run_id, new_goal[:120])
    _persist_expert_input(run_id)
    return {"status": "ok", "message": "Goal refinement queued for next supervisor iteration"}


@app.delete("/api/run/{run_id}", dependencies=[Depends(verify_api_key)])
async def cancel_run(run_id: str):
    """Cancel a running research pipeline."""
    if run_id not in runs:
        raise HTTPException(status_code=404, detail="Run not found")
    
    runs[run_id]["status"] = "cancelled"
    _save_runs_db(runs)
    await manager.broadcast(run_id, {
        "type": "status",
        "status": "cancelled",
        "message": "Run cancelled by user"
    })

    return {"status": "cancelled", "run_id": run_id}


@app.websocket("/ws/logs/{run_id}")
async def websocket_endpoint(websocket: WebSocket, run_id: str):
    """
    WebSocket endpoint for real-time log streaming.
    Clients connect to this endpoint to receive live updates.
    """
    await manager.connect(websocket, run_id)
    
    # Send initial state if run exists
    if run_id in runs:
        await websocket.send_json({
            "type": "init",
            "run": runs[run_id]
        })
    
    try:
        while True:
            # Keep connection alive and handle any client messages
            data = await websocket.receive_text()
            message = json.loads(data)
            
            # Handle ping/pong for keepalive
            if message.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
                
    except WebSocketDisconnect:
        manager.disconnect(websocket, run_id)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket, run_id)


# ---------------------------------------------------------------------------
# Node-name → (frontend phase, progress) mapping
# ---------------------------------------------------------------------------
NODE_PHASE_MAP: Dict[str, tuple] = {
    "ingest":            ("literature_ingestion",   0.10),
    "mine_gaps":         ("literature_ingestion",   0.20),
    "generate":          ("hypothesis_generation",  0.30),
    "reflect":           ("hypothesis_generation",  0.42),
    "rank":              ("tournament",             0.52),
    "evolve":            ("tournament",             0.60),
    "meta_review":       ("tournament",             0.65),
    "code_and_execute":  ("experiment_execution",   0.72),
    "analyze":           ("paper_writing",          0.88),
    "write_paper":       ("paper_writing",          0.93),
    "compile_pdf_remote":("paper_writing",          0.97),
}


class _QueueLogHandler(logging.Handler):
    """Logging handler that puts records into a thread-safe queue."""

    def __init__(self, q: queue.Queue) -> None:
        super().__init__()
        self.q = q

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.q.put_nowait(record)
        except queue.Full:
            pass  # Drop log rather than OOM


# Sanitize internal terminology before sending to frontend
_INTERNAL_TERMS = {
    'trueskill': 'scoring', 'TrueSkill': 'scoring',
    'tournament': 'evaluation', 'Elo': 'ranking',
    'meta_review': 'review', 'meta-review': 'review',
    'hypothesis': 'research idea', 'Hypothesis': 'Research idea',
    'hypotheses': 'research ideas', 'Hypotheses': 'Research ideas',
}


def _sanitize_log(msg):
    for old, new in _INTERNAL_TERMS.items():
        msg = msg.replace(old, new)
    return msg


async def _drain_log_queue(
    q: queue.Queue,
    run_id: str,
    stop_event: asyncio.Event,
) -> None:
    """Async loop that drains the thread-safe queue and broadcasts to WebSocket."""
    while not stop_event.is_set() or not q.empty():
        try:
            record: logging.LogRecord = q.get_nowait()
        except Exception:
            await asyncio.sleep(0.15)
            continue

        msg = record.getMessage()
        timestamp = datetime.now().isoformat()

        # Determine phase/progress from node markers in the log message
        phase = None
        progress = None
        for node_name, (p, pr) in NODE_PHASE_MAP.items():
            if f"[node] {node_name}" in msg:
                phase = p
                progress = pr
                break

        if run_id in runs:
            runs[run_id]["logs"].append(f"[{timestamp}] {msg}")
            if phase:
                runs[run_id]["phase"] = phase
            if progress is not None:
                runs[run_id]["progress"] = progress

        await manager.broadcast(run_id, {
            "type": "log",
            "message": _sanitize_log(msg),
            "timestamp": timestamp,
            "phase": phase or runs.get(run_id, {}).get("phase"),
            "progress": progress or runs.get(run_id, {}).get("progress", 0),
        })


async def run_research_pipeline(run_id: str, prompt: str, options: dict):
    """
    Execute the Co-Scientist research pipeline.
    Captures all co_scientist.* logs and broadcasts them to the frontend via WebSocket.
    """
    async def ws_log(message: str, phase: str = None, progress: float = None):
        """Directly broadcast a message (used for server-level events)."""
        timestamp = datetime.now().isoformat()
        if run_id in runs:
            runs[run_id]["logs"].append(f"[{timestamp}] {message}")
            if phase:
                runs[run_id]["phase"] = phase
            if progress is not None:
                runs[run_id]["progress"] = progress
        await manager.broadcast(run_id, {
            "type": "log",
            "message": message,
            "timestamp": timestamp,
            "phase": phase or runs.get(run_id, {}).get("phase"),
            "progress": progress or runs.get(run_id, {}).get("progress", 0),
        })

    # Set up log-forwarding: pipeline thread → queue → async consumer → WebSocket
    log_queue: queue.Queue = queue.Queue(maxsize=10000)
    handler = _QueueLogHandler(log_queue)
    handler.setLevel(logging.INFO)
    pipeline_logger = logging.getLogger("co_scientist")
    pipeline_logger.addHandler(handler)
    stop_event = asyncio.Event()
    drain_task = asyncio.create_task(_drain_log_queue(log_queue, run_id, stop_event))

    try:
        from co_scientist.config import get_settings
        from co_scientist.orchestration import CoScientistPipeline

        runs[run_id]["status"] = "running"
        _save_runs_db(runs)
        await ws_log("🔬 Initializing Co-Scientist pipeline...", phase="initialization", progress=0.05)

        settings = get_settings()
        pipeline = CoScientistPipeline(settings)
        await ws_log("✅ Configuration loaded — starting pipeline...", phase="literature_ingestion", progress=0.08)

        # Run the full pipeline in a background thread (it's synchronous)
        result_run_id, final_state = await asyncio.to_thread(
            pipeline.run,
            goal=prompt,
            constraints=options,
            execute_remote=True,
        )

        # Stop the drain loop and flush remaining logs
        stop_event.set()
        await drain_task

        runs[run_id]["status"] = "completed"
        runs[run_id]["progress"] = 1.0
        _save_runs_db(runs)
        await ws_log("✅ Research pipeline completed successfully!", phase="complete", progress=1.0)

        # Persist logs to disk so history can replay them
        _save_logs_to_disk(result_run_id, runs.get(run_id, {}).get("logs", []))

        await manager.broadcast(run_id, {
            "type": "complete",
            "status": "completed",
            "runId": result_run_id,
            "summary": (
                f"Research completed! Generated {len(final_state.hypotheses)} hypotheses, "
                f"{len(final_state.verdicts)} verdicts. Paper PDF is ready."
            ),
            "message": "Pipeline finished successfully",
        })

    except Exception as e:
        stop_event.set()
        await drain_task
        logger.error(f"Pipeline error: {e}")
        runs[run_id]["status"] = "error"
        _save_runs_db(runs)
        await ws_log(f"❌ Error: {str(e)}", phase="error")
        await manager.broadcast(run_id, {
            "type": "error",
            "status": "error",
            "message": str(e),
        })
    finally:
        pipeline_logger.removeHandler(handler)



def _save_logs_to_disk(pipeline_run_id: str, logs: list) -> None:
    """Persist frontend logs to the run directory for history replay."""
    try:
        run_dir = OUTPUTS_ROOT / pipeline_run_id
        if run_dir.exists():
            (run_dir / "frontend_logs.json").write_text(
                json.dumps(logs, indent=2), encoding="utf-8"
            )
    except Exception as exc:
        logger.warning("Failed to save logs to disk: %s", exc)


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
