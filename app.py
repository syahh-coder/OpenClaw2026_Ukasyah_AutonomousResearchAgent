import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn
from dotenv import load_dotenv

from agent import run_research
from config import OUTPUT_DIR
from fastapi.middleware.cors import CORSMiddleware
load_dotenv()

app = FastAPI(
    title="Autonomous Research Agent API",
    description=(
        "Multi-agent research system using LangGraph + LangChain. "
        "LLM: Google Gemini. Integrates SerpAPI (Google Scholar), Kaggle API, and Python REPL training."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class LabRequest(BaseModel):
    topic: str = Field(..., min_length=3, example="wine quality classification")


class LabResponse(BaseModel):
    status: str
    topic: str
    phase: str
    accuracy: float
    dataset_found: bool
    loop_count: int
    training_metrics: dict[str, Any]
    papers_count: int
    datasets_count: int
    papers: list[Any]       # ← tambah
    datasets: list[Any]
    report: str
    final_message: str


@app.get("/")
def root():
    return {
        "message": "Autonomous Research Agent API is Online!",
        "agents": ["coordinator", "researcher", "coding", "writer"],
        "integrations": ["Google Gemini", "SerpAPI Google Scholar", "Kaggle API", "scikit-learn REPL"],
        "endpoints": {
            "POST /run_lab": "Run full autonomous research pipeline",
            "GET /health": "Health check",
            "GET /reports/{filename}": "Download generated Markdown report",
        },
    }


@app.get("/health")
def health():
    keys = {
        "gemini": bool(
            os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        ),
        "serpapi": bool(os.getenv("SERPAPI_API_KEY")),
        "kaggle": bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")),
    }
    return {"status": "ok", "api_keys_configured": keys}


@app.post("/run_lab", response_model=LabResponse)
async def handle_research(request: LabRequest):
    try:
        result = run_research(request.topic)

        messages = result.get("messages", [])
        final_message = messages[-1].content if messages else "Pipeline completed."

        return LabResponse(
            status="success" if result.get("report") else "partial",
            topic=result["topic"],
            phase=result.get("phase", "unknown"),
            accuracy=result.get("accuracy", 0.0),
            dataset_found=result.get("dataset_found", False),
            loop_count=result.get("loop_count", 0),
            training_metrics=result.get("training_metrics", {}),
            papers_count=len(result.get("papers", [])),
            datasets_count=len(result.get("datasets", [])),
            papers=result.get("papers", []),        # ← tambah
            datasets=result.get("datasets", []),
            report=result.get("report", ""),
            final_message=final_message,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/reports/{filename}")
def get_report(filename: str):
    safe_name = os.path.basename(filename)
    path = OUTPUT_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(path, media_type="text/markdown", filename=safe_name)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
