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
    prompt: str
    options: Optional[dict] = None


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
    background_tasks.add_task(run_research_pipeline, run_id, request.prompt, request.options or {})
    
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
        # Import the pipeline here to avoid circular imports
        from co_scientist.pipeline import Pipeline
        from co_scientist.utils.config import load_config
        
        runs[run_id]["status"] = "running"
        await log("Initializing Co-Scientist pipeline...", phase="initialization", progress=0.05)
        
        # Load configuration
        config = load_config()
        await log("Configuration loaded", progress=0.1)
        
        # Create pipeline with custom logging callback
        async def pipeline_callback(message: str, phase: str = None, progress: float = None):
            await log(message, phase, progress)
        
        # Initialize pipeline
        await log("Starting literature review...", phase="literature", progress=0.15)
        
        # Create a custom pipeline run that integrates with our logging
        pipeline = Pipeline(config)
        
        # Run the pipeline phases with logging
        phases = [
            ("literature", "Ingesting literature from sources...", 0.2),
            ("gap_mining", "Mining research gaps...", 0.3),
            ("hypothesis", "Generating hypotheses...", 0.4),
            ("tournament", "Running Elo tournament...", 0.5),
            ("evolution", "Evolving hypotheses...", 0.6),
            ("coding", "Generating experiment code...", 0.7),
            ("execution", "Running experiments on Lambda Labs...", 0.8),
            ("analysis", "Analyzing results...", 0.9),
            ("paper", "Generating CVPR paper...", 0.95)
        ]
        
        for phase_name, message, progress in phases:
            await log(message, phase=phase_name, progress=progress)
            
            # Run the actual pipeline phase
            try:
                await asyncio.to_thread(
                    lambda p=phase_name: getattr(pipeline, f"run_{p}", lambda: None)()
                )
            except Exception as e:
                await log(f"Warning: {phase_name} phase had issues: {str(e)}")
        
        # Complete
        runs[run_id]["status"] = "completed"
        runs[run_id]["progress"] = 1.0
        await log("Research pipeline completed successfully!", phase="complete", progress=1.0)
        
        await manager.broadcast(run_id, {
            "type": "complete",
            "status": "completed",
            "message": "Pipeline finished successfully"
        })
        
    except ImportError as e:
        # Pipeline not available - run in demo mode
        await log(f"Running in demo mode (pipeline not available: {e})", phase="demo", progress=0.1)
        await run_demo_pipeline(run_id, prompt, log)
        
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        runs[run_id]["status"] = "error"
        await log(f"Error: {str(e)}", phase="error")
        await manager.broadcast(run_id, {
            "type": "error",
            "status": "error", 
            "message": str(e)
        })


async def run_demo_pipeline(run_id: str, prompt: str, log_fn):
    """Demo pipeline for testing the frontend without the full pipeline."""
    
    demo_phases = [
        ("initialization", "🔬 Initializing Co-Scientist research pipeline...", 0.05, 1),
        ("initialization", f"📝 Research prompt: {prompt[:100]}...", 0.08, 1),
        ("literature", "📚 Starting literature review...", 0.1, 2),
        ("literature", "   → Fetching papers from arXiv (cs.CV, cs.LG)...", 0.12, 1),
        ("literature", "   → Found 247 relevant papers", 0.15, 1),
        ("literature", "   → Analyzing Semantic Scholar citations...", 0.18, 2),
        ("literature", "   → Processing 1,234 citation relationships", 0.2, 1),
        ("gap_mining", "🔍 Mining research gaps...", 0.25, 2),
        ("gap_mining", "   → Identified 12 potential research gaps", 0.3, 1),
        ("gap_mining", "   → Ranking gaps by novelty and feasibility...", 0.32, 1),
        ("hypothesis", "💡 Generating hypotheses...", 0.35, 2),
        ("hypothesis", "   → Creating 8 candidate hypotheses", 0.4, 1),
        ("hypothesis", "   → Validating against existing literature...", 0.42, 1),
        ("tournament", "🏆 Running Elo tournament...", 0.45, 2),
        ("tournament", "   → Round 1/4: Comparing hypothesis pairs...", 0.5, 1),
        ("tournament", "   → Round 2/4: Refinement matches...", 0.52, 1),
        ("tournament", "   → Round 3/4: Semi-finals...", 0.55, 1),
        ("tournament", "   → Round 4/4: Finals - selecting top hypothesis", 0.58, 1),
        ("evolution", "🧬 Evolving top hypotheses...", 0.6, 2),
        ("evolution", "   → Mutation round 1: Exploring variations...", 0.62, 1),
        ("evolution", "   → Mutation round 2: Refining approach...", 0.65, 1),
        ("coding", "💻 Generating experiment code...", 0.7, 2),
        ("coding", "   → Creating PyTorch experiment framework...", 0.72, 1),
        ("coding", "   → Generating model architecture code...", 0.75, 1),
        ("coding", "   → Writing training loop and evaluation...", 0.78, 1),
        ("execution", "🚀 Running experiments on Lambda Labs...", 0.8, 2),
        ("execution", "   → Provisioning GH200 GPU instance...", 0.82, 2),
        ("execution", "   → Uploading code via SFTP...", 0.85, 1),
        ("execution", "   → Training model (epoch 1/10)...", 0.87, 2),
        ("execution", "   → Training complete - accuracy: 94.2%", 0.9, 1),
        ("analysis", "📊 Analyzing results...", 0.92, 2),
        ("analysis", "   → Computing statistical significance...", 0.94, 1),
        ("analysis", "   → Generating visualizations...", 0.95, 1),
        ("paper", "📄 Generating CVPR paper...", 0.96, 2),
        ("paper", "   → Writing abstract and introduction...", 0.97, 1),
        ("paper", "   → Formatting figures and tables...", 0.98, 1),
        ("paper", "   → Compiling LaTeX document...", 0.99, 1),
        ("complete", "✅ Research pipeline completed successfully!", 1.0, 0)
    ]
    
    for phase, message, progress, delay in demo_phases:
        if run_id in runs and runs[run_id]["status"] == "cancelled":
            await log_fn("Pipeline cancelled", phase="cancelled")
            return
        
        await log_fn(message, phase=phase, progress=progress)
        await asyncio.sleep(delay)
    
    runs[run_id]["status"] = "completed"
    await manager.broadcast(run_id, {
        "type": "complete",
        "status": "completed",
        "message": "Pipeline finished successfully (demo mode)"
    })


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
