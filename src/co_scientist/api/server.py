"""
FastAPI server for Co-Scientist frontend.
Provides REST API and WebSocket endpoints for real-time log streaming.
"""

import asyncio
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store active WebSocket connections per run
active_connections: Dict[str, List[WebSocket]] = {}

# Store run states
runs: Dict[str, dict] = {}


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


@app.post("/api/run")
async def start_research(request: ResearchRequest, background_tasks: BackgroundTasks):
    """
    Start a new research run.
    Returns a run_id that can be used to track progress via WebSocket.
    """
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    
    runs[run_id] = {
        "run_id": run_id,
        "status": "initializing",
        "phase": "startup",
        "progress": 0.0,
        "prompt": request.prompt,
        "options": request.options or {},
        "started_at": datetime.now().isoformat(),
        "logs": []
    }
    
    # Start the research pipeline in background
    background_tasks.add_task(run_research_pipeline, run_id, request.get_prompt(), request.options or {})
    
    return {"run_id": run_id, "status": "started"}


@app.get("/api/run/{run_id}")
async def get_run_status(run_id: str):
    """Get the current status of a research run."""
    if run_id not in runs:
        raise HTTPException(status_code=404, detail="Run not found")
    return runs[run_id]


@app.get("/api/runs")
async def list_runs():
    """List all research runs."""
    return {"runs": list(runs.values())}


# ---- PDF endpoint: serve the generated paper PDF ----
OUTPUTS_ROOT = Path(__file__).resolve().parents[3] / "outputs"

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


@app.delete("/api/run/{run_id}")
async def cancel_run(run_id: str):
    """Cancel a running research pipeline."""
    if run_id not in runs:
        raise HTTPException(status_code=404, detail="Run not found")
    
    runs[run_id]["status"] = "cancelled"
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


async def run_research_pipeline(run_id: str, prompt: str, options: dict):
    """
    Execute the Co-Scientist research pipeline.
    Broadcasts progress updates via WebSocket.
    """
    async def log(message: str, phase: str = None, progress: float = None):
        """Helper to log and broadcast messages."""
        timestamp = datetime.now().isoformat()
        log_entry = f"[{timestamp}] {message}"
        
        if run_id in runs:
            runs[run_id]["logs"].append(log_entry)
            if phase:
                runs[run_id]["phase"] = phase
            if progress is not None:
                runs[run_id]["progress"] = progress
        
        await manager.broadcast(run_id, {
            "type": "log",
            "message": message,
            "timestamp": timestamp,
            "phase": phase or runs.get(run_id, {}).get("phase"),
            "progress": progress or runs.get(run_id, {}).get("progress", 0)
        })
    
    try:
        from co_scientist.config import get_settings
        from co_scientist.orchestration import CoScientistPipeline

        runs[run_id]["status"] = "running"
        await log("Initializing Co-Scientist pipeline...", phase="initialization", progress=0.05)

        settings = get_settings()
        pipeline = CoScientistPipeline(settings)
        await log("Configuration loaded, starting pipeline...", phase="literature_ingestion", progress=0.1)

        # Run the full pipeline in a background thread (it's synchronous)
        result_run_id, final_state = await asyncio.to_thread(
            pipeline.run,
            goal=prompt,
            constraints=options,
            execute_remote=True,
        )

        runs[run_id]["status"] = "completed"
        runs[run_id]["progress"] = 1.0
        await log("Research pipeline completed successfully!", phase="complete", progress=1.0)

        await manager.broadcast(run_id, {
            "type": "complete",
            "status": "completed",
            "runId": run_id,
            "summary": f"Research completed! Generated {len(final_state.hypotheses)} hypotheses, {len(final_state.verdicts)} verdicts. Paper PDF is ready.",
            "message": "Pipeline finished successfully",
        })

    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        runs[run_id]["status"] = "error"
        await log(f"Error: {str(e)}", phase="error")
        await manager.broadcast(run_id, {
            "type": "error",
            "status": "error",
            "message": str(e)
        })



def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
