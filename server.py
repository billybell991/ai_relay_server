"""
AI Relay Server v2 — Smart Bridge between VS Code Copilot and Desktop Gemini.

Uses the prompt engine for structured, platform-aware, style-aware prompts.
Parses Gemini's responses into clean code blocks ready for Copilot to apply.

Endpoints:
    POST /relay              — Smart freestyle prompt (with platform/style context)
    POST /relay/draw         — Draw a game object / character / item
    POST /relay/background   — Draw a full-screen scene / background
    POST /relay/palette      — Generate a color palette
    POST /relay/animate      — Create an animation effect
    POST /relay/particles    — Build a particle system
    POST /relay/ui           — Design a UI component
    POST /relay/refine       — Refine existing code
    GET  /relay/options      — List platforms, styles, request types
    POST /relay/chat         — Multi-turn conversation
    GET  /health             — Server health check
    GET  /history            — View recent relay history
    DELETE /history          — Clear relay history
"""

import os
import sys
import time
import logging
from datetime import datetime, timezone
from collections import deque
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import google.generativeai as genai

# Add our directory so prompt_engine can be imported
sys.path.insert(0, os.path.dirname(__file__))
from prompt_engine import (
    build_system_prompt,
    build_prompt,
    build_summary,
    parse_response,
    format_for_copilot,
    PLATFORM_CONTEXTS,
    STYLE_PRESETS,
    REQUEST_TEMPLATES,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
RELAY_HOST = os.getenv("RELAY_HOST", "127.0.0.1")
RELAY_PORT = int(os.getenv("RELAY_PORT", "5000"))
MAX_HISTORY = 50

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("relay")

# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------

def _init_gemini():
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your-api-key-here":
        log.error("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        sys.exit(1)
    genai.configure(api_key=GEMINI_API_KEY)
    log.info("Gemini configured  model=%s", GEMINI_MODEL)


def _call_gemini(prompt: str, system_prompt: str,
                 temperature: float = 0.7, max_tokens: int = 8192,
                 request_description: str = "") -> dict:
    """Core Gemini call with response parsing and user-facing summary."""
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system_prompt,
    )
    config = genai.GenerationConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    t0 = time.perf_counter()
    try:
        result = model.generate_content(prompt, generation_config=config)
    except Exception as exc:
        log.exception("Gemini call failed")
        raise HTTPException(status_code=502, detail=f"Gemini error: {exc}") from exc
    latency = int((time.perf_counter() - t0) * 1000)

    raw_text = result.text or ""
    parsed = parse_response(raw_text)

    summary = build_summary(
        request_description=request_description or prompt[:100],
        parsed=parsed,
        latency_ms=latency,
        model=GEMINI_MODEL,
    )
    formatted = format_for_copilot(parsed, summary=summary)
    now = datetime.now(timezone.utc).isoformat()

    log.info("RELAY  %dms  blocks=%d  prompt=%s…",
             latency, len(parsed.code_blocks), prompt[:60])

    history.append(HistoryEntry(
        prompt_preview=prompt[:120],
        response_preview=raw_text[:120],
        model=GEMINI_MODEL,
        latency_ms=latency,
        timestamp=now,
    ))

    return {
        "response": formatted,
        "primary_code": parsed.primary_code,
        "primary_language": parsed.primary_language,
        "num_code_blocks": len(parsed.code_blocks),
        "explanation": parsed.explanation,
        "raw": raw_text,
        "model": GEMINI_MODEL,
        "latency_ms": latency,
        "timestamp": now,
    }


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class SmartRelayRequest(BaseModel):
    """Freestyle prompt with smart context."""
    prompt: str = Field(..., min_length=1)
    platform: str = Field("android_kotlin", description="Target platform")
    style: str = Field("cel_shaded", description="Visual style preset")
    existing_code: str = Field("", description="Existing code for style matching")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(8192, ge=1, le=65536)


class DrawRequest(BaseModel):
    """Draw a game object / character / item."""
    subject: str = Field(..., min_length=1, description="What to draw")
    function_name: str = Field("", description="Name for the draw function")
    platform: str = Field("android_kotlin")
    style: str = Field("cel_shaded")
    extra_requirements: str = Field("")
    existing_code: str = Field("")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(8192, ge=1, le=65536)


class RefineRequest(BaseModel):
    """Send code back for refinement."""
    current_code: str = Field(..., min_length=1)
    feedback: str = Field(..., min_length=1)
    platform: str = Field("android_kotlin")
    style: str = Field("cel_shaded")
    temperature: float = Field(0.5, ge=0.0, le=2.0)
    max_tokens: int = Field(8192, ge=1, le=65536)


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|model)$")
    content: str


class ChatRequest(BaseModel):
    """Multi-turn conversation."""
    messages: list[ChatMessage] = Field(..., min_length=1)
    platform: str = Field("android_kotlin")
    style: str = Field("cel_shaded")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(8192, ge=1, le=65536)


class HistoryEntry(BaseModel):
    prompt_preview: str
    response_preview: str
    model: str
    latency_ms: int
    timestamp: str


# ---------------------------------------------------------------------------
# In-memory history
# ---------------------------------------------------------------------------
history: deque[HistoryEntry] = deque(maxlen=MAX_HISTORY)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_gemini()
    log.info("Relay server v2 ready at http://%s:%s", RELAY_HOST, RELAY_PORT)
    yield
    log.info("Relay server shutting down")


app = FastAPI(
    title="AI Relay Server v2",
    description="Smart bridge: VS Code Copilot ↔ Desktop Gemini",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1", "http://localhost"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "model": GEMINI_MODEL,
        "platforms": list(PLATFORM_CONTEXTS.keys()),
        "styles": list(STYLE_PRESETS.keys()),
        "uptime_requests": len(history),
    }


@app.get("/relay/options")
async def list_options():
    """List all available platforms, styles, and request types."""
    return {
        "platforms": {k: v["label"] for k, v in PLATFORM_CONTEXTS.items()},
        "styles": {k: v[:80] + "…" for k, v in STYLE_PRESETS.items()},
        "request_types": {k: v["description"] for k, v in REQUEST_TEMPLATES.items()},
    }


@app.post("/relay")
async def relay(req: SmartRelayRequest):
    """Smart freestyle relay with platform/style context."""
    system = build_system_prompt(
        platform=req.platform,
        style=req.style,
        extra_context=req.existing_code,
    )
    return _call_gemini(req.prompt, system, req.temperature, req.max_tokens)


def _make_specialized_route(request_type: str):
    """Factory for template-based routes (draw, background, palette, etc.)."""
    async def handler(req: DrawRequest):
        system = build_system_prompt(
            platform=req.platform,
            style=req.style,
            extra_context=req.existing_code,
        )
        prompt = build_prompt(
            request_type=request_type,
            subject=req.subject,
            function_name=req.function_name,
            extra_requirements=req.extra_requirements,
            existing_code=req.existing_code,
        )
        return _call_gemini(prompt, system, req.temperature, req.max_tokens)
    return handler


# Register all specialized routes
for route_name, req_type in [
    ("draw", "draw_object"),
    ("background", "draw_background"),
    ("palette", "color_palette"),
    ("animate", "animation"),
    ("particles", "particle_effect"),
    ("ui", "ui_component"),
]:
    app.post(f"/relay/{route_name}")(_make_specialized_route(req_type))


@app.post("/relay/refine")
async def refine(req: RefineRequest):
    """Send code back to Gemini for refinement."""
    system = build_system_prompt(platform=req.platform, style=req.style)
    prompt = (
        f"Here is my current code:\n\n```\n{req.current_code}\n```\n\n"
        f"Please refine it: {req.feedback}\n\n"
        "Return the COMPLETE updated code (not a diff). "
        "Keep everything that works, only change what I asked for."
    )
    return _call_gemini(prompt, system, req.temperature, req.max_tokens)


@app.post("/relay/chat")
async def relay_chat(req: ChatRequest):
    """Multi-turn chat with platform/style context."""
    system = build_system_prompt(platform=req.platform, style=req.style)
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system,
    )
    config = genai.GenerationConfig(
        temperature=req.temperature,
        max_output_tokens=req.max_tokens,
    )

    gemini_history = []
    for msg in req.messages[:-1]:
        gemini_history.append({"role": msg.role, "parts": [msg.content]})

    t0 = time.perf_counter()
    try:
        chat = model.start_chat(history=gemini_history)
        last_msg = req.messages[-1].content
        result = chat.send_message(last_msg, generation_config=config)
    except Exception as exc:
        log.exception("Gemini chat failed")
        raise HTTPException(status_code=502, detail=f"Gemini error: {exc}") from exc
    latency = int((time.perf_counter() - t0) * 1000)

    raw_text = result.text or ""
    parsed = parse_response(raw_text)

    summary = build_summary(
        request_description=f"Chat: {last_msg[:80]}",
        parsed=parsed,
        latency_ms=latency,
        model=GEMINI_MODEL,
    )
    formatted = format_for_copilot(parsed, summary=summary)
    now = datetime.now(timezone.utc).isoformat()

    log.info("CHAT   %dms  blocks=%d  last=%s…",
             latency, len(parsed.code_blocks), last_msg[:60])

    history.append(HistoryEntry(
        prompt_preview=last_msg[:120],
        response_preview=raw_text[:120],
        model=GEMINI_MODEL,
        latency_ms=latency,
        timestamp=now,
    ))

    return {
        "response": formatted,
        "primary_code": parsed.primary_code,
        "primary_language": parsed.primary_language,
        "model": GEMINI_MODEL,
        "latency_ms": latency,
        "timestamp": now,
    }


@app.get("/history", response_model=list[HistoryEntry])
async def get_history():
    return list(history)


@app.delete("/history")
async def clear_history():
    history.clear()
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=RELAY_HOST,
        port=RELAY_PORT,
        reload=False,
        log_level="info",
    )
