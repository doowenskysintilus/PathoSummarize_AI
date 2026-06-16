from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.inference import generate_summary

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw patient journey text to summarize.")
    temperature: float | None = Field(default=None, ge=0.0, description="Optional generation temperature override.")
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, description="Optional nucleus sampling top_p override.")
    max_tokens: int | None = Field(default=None, gt=0, description="Optional max_new_tokens override.")
    model_name: str | None = Field(default=None, description="Optional Hydra model override.")
    adapter_path: str | None = Field(default=None, description="Optional LoRA adapter path override.")


class SummarizeResponse(BaseModel):
    summary: str
    model_name: str | None = None


app = FastAPI(
    title="PathoSummarize AI API",
    version="0.1.0",
    description="FastAPI service for LoRA-based patient journey summarization.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(request: SummarizeRequest) -> SummarizeResponse:
    try:
        summary = generate_summary(
            text=request.text,
            project_root=PROJECT_ROOT,
            model_name=request.model_name,
            adapter_path=request.adapter_path,
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}") from exc

    return SummarizeResponse(summary=summary, model_name=request.model_name)
