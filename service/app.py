"""FastAPI completion service (local, CPU, no outbound calls at request time).

    TINYCODE_MODEL=export/onnx TINYCODE_TOKENIZER=data/tokenizer.json \
        uvicorn service.app:app --host 127.0.0.1 --port 8000

    curl -s localhost:8000/complete -H 'content-type: application/json' \
        -d '{"prompt": "def add(a, b):\n    return ", "stop": "line"}'
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .engine import MAX_NEW_TOKENS, MAX_PROMPT_CHARS, Engine

_state = {"engine": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if _state["engine"] is None:
        _state["engine"] = Engine()
        # warm up so the first real request does not pay one-time costs
        _state["engine"].complete("def f(x):\n    return ", max_new_tokens=4)
    yield


app = FastAPI(title="tinycode completion service", version="0.1.0", lifespan=lifespan)


class CompleteRequest(BaseModel):
    prompt: str = Field(..., max_length=MAX_PROMPT_CHARS * 4, description="code before the cursor")
    max_new_tokens: int = Field(48, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_k: int = Field(0, ge=0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stop: Literal["line", "block", "none"] = "line"
    max_lines: int = Field(8, ge=1, le=64)
    stop_strings: Optional[List[str]] = None
    seed: int = 0


class CompleteResponse(BaseModel):
    completion: str
    tokens_generated: int
    prompt_tokens: int
    latency_ms: float
    time_to_first_token_ms: float
    stop_reason: str
    backend: str


@app.get("/health")
def health():
    eng = _state["engine"]
    return {"status": "ok" if eng else "loading", "backend": eng.description if eng else None}


@app.post("/complete", response_model=CompleteResponse)
async def complete(req: CompleteRequest):
    eng = _state["engine"]
    if eng is None:
        raise HTTPException(503, "model not loaded")
    result = await run_in_threadpool(eng.complete, **req.model_dump())
    return CompleteResponse(**{k: result[k] for k in CompleteResponse.model_fields})
