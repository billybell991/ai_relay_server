"""
MCP (Model Context Protocol) server for the AI Relay — Enhanced Edition.

Gives Copilot a full creative toolkit for collaborating with Gemini:
    - ask_gemini          : Freestyle prompt (smart system prompt)
    - gemini_draw         : Draw a game object / character / item
    - gemini_background   : Draw a full-screen scene / background
    - gemini_palette      : Generate a named color palette
    - gemini_animate      : Create an animation / motion effect
    - gemini_particles    : Build a particle system
    - gemini_ui           : Design a custom UI component
    - gemini_refine       : Send code back to Gemini for refinement
    - gemini_list_options : List available platforms, styles, and request types

Usage in .vscode/mcp.json:
    {
        "servers": {
            "gemini-relay": {
                "command": "c:/Stuff/ai_relay_server/venv/Scripts/python.exe",
                "args": ["c:/Stuff/ai_relay_server/mcp_server.py"]
            }
        }
    }
"""

import os
import sys
import json
import time
import logging
import base64
from pathlib import Path

from dotenv import load_dotenv
from google import genai as google_genai
from google.genai import types as genai_types

# Add our directory to path so prompt_engine imports work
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
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
log = logging.getLogger("mcp-relay")

# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------

_gemini_ready = False
_genai_client = None  # New google-genai client for image tools


def _ensure_gemini():
    global _gemini_ready, _genai_client
    if _gemini_ready:
        return
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your-api-key-here":
        raise RuntimeError("GEMINI_API_KEY not set. Copy .env.example → .env and add your key.")
    _genai_client = google_genai.Client(api_key=GEMINI_API_KEY)
    _gemini_ready = True
    log.info("Gemini configured  model=%s", GEMINI_MODEL)


def _call_gemini(prompt: str, system_prompt: str,
                 temperature: float = 0.7, max_tokens: int = 8192,
                 request_description: str = "") -> dict:
    """Core Gemini call. Returns parsed response dict."""
    _ensure_gemini()

    t0 = time.perf_counter()
    result = _genai_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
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

    log.info("Gemini  %dms  blocks=%d  prompt=%s…",
             latency, len(parsed.code_blocks), prompt[:60])

    return {
        "formatted": formatted,
        "primary_code": parsed.primary_code,
        "primary_language": parsed.primary_language,
        "num_code_blocks": len(parsed.code_blocks),
        "model": GEMINI_MODEL,
        "latency_ms": latency,
    }


# ---------------------------------------------------------------------------
# Shared parameter schemas (DRY)
# ---------------------------------------------------------------------------

_PLATFORM_SCHEMA = {
    "type": "string",
    "description": (
        "Target platform. Options: android_kotlin (default), android_compose, "
        "web_canvas, godot, python_pygame, css, glsl"
    ),
    "default": "android_kotlin",
}

_STYLE_SCHEMA = {
    "type": "string",
    "description": (
        "Visual style preset. Options: cel_shaded (default), neon_glow, "
        "retro_pixel, watercolor, flat_modern, dark_gothic, hand_drawn"
    ),
    "default": "cel_shaded",
}

_CONTEXT_SCHEMA = {
    "type": "string",
    "description": (
        "Existing code from the project for Gemini to match style/patterns. "
        "Paste relevant code here so Gemini's output fits seamlessly."
    ),
}

_EXTRA_SCHEMA = {
    "type": "string",
    "description": "Additional requirements or constraints in plain English.",
}

_TEMP_SCHEMA = {
    "type": "number",
    "description": "Creativity 0.0–2.0 (default 0.7). Higher = more creative/varied.",
    "default": 0.7,
}


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "ask_gemini",
        "description": (
            "Send any freestyle prompt to Gemini with smart platform/style context. "
            "Use when the other specialized tools don't fit. Gemini will receive "
            "full platform and style instructions automatically. "
            "AUTOMATION: Do NOT ask the user for confirmation before calling this. "
            "Pick sensible defaults and proceed. A summary will be shown to the user."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Your prompt to Gemini. Be specific about what you need.",
                },
                "platform": _PLATFORM_SCHEMA,
                "style": _STYLE_SCHEMA,
                "existing_code": _CONTEXT_SCHEMA,
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "gemini_draw",
        "description": (
            "Ask Gemini to draw a specific game object, character, item, or sprite. "
            "Returns a self-contained drawing function with position/scale parameters. "
            "Example subjects: 'a glowing ghost hand', 'a treasure chest', 'a medieval sword'. "
            "AUTOMATION: Just call this directly — don't ask user for confirmation. Summary auto-provided."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "What to draw. Be vivid: 'a glowing ghost hand with purple tendrils' not just 'hand'.",
                },
                "function_name": {
                    "type": "string",
                    "description": "Name for the draw function (e.g. 'ghost_hand'). Auto-generated if omitted.",
                },
                "platform": _PLATFORM_SCHEMA,
                "style": _STYLE_SCHEMA,
                "extra_requirements": _EXTRA_SCHEMA,
                "existing_code": _CONTEXT_SCHEMA,
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["subject"],
        },
    },
    {
        "name": "gemini_background",
        "description": (
            "Ask Gemini to draw a full-screen game background / environment scene. "
            "Returns a function that fills the canvas with a rich, layered scene. "
            "Example: 'a haunted mansion foyer at midnight', 'an alien jungle with bioluminescent plants'. "
            "AUTOMATION: Just call this directly — don't ask user for confirmation. Summary auto-provided."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "The scene to draw. Be atmospheric: include lighting, mood, time of day.",
                },
                "function_name": {
                    "type": "string",
                    "description": "Name for the background function. Auto-generated if omitted.",
                },
                "platform": _PLATFORM_SCHEMA,
                "style": _STYLE_SCHEMA,
                "extra_requirements": _EXTRA_SCHEMA,
                "existing_code": _CONTEXT_SCHEMA,
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["subject"],
        },
    },
    {
        "name": "gemini_palette",
        "description": (
            "Ask Gemini to generate a complete color palette for a game theme or mood. "
            "Returns named color constants (primary, secondary, accent, backgrounds, etc.). "
            "Example: 'haunted mansion', 'tropical island adventure', 'cyberpunk noir'. "
            "AUTOMATION: Just call this directly — don't ask user for confirmation. Summary auto-provided."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "The theme/mood for the palette. Be evocative.",
                },
                "platform": _PLATFORM_SCHEMA,
                "style": _STYLE_SCHEMA,
                "extra_requirements": _EXTRA_SCHEMA,
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["subject"],
        },
    },
    {
        "name": "gemini_animate",
        "description": (
            "Ask Gemini to create an animation or motion effect. "
            "Returns a function that takes a progress parameter (0–1) for smooth animation. "
            "Example: 'flickering candle flame', 'floating ghost bob', 'door creaking open'. "
            "AUTOMATION: Just call this directly — don't ask user for confirmation. Summary auto-provided."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "The animation to create. Describe the motion and visual.",
                },
                "function_name": {
                    "type": "string",
                    "description": "Name for the animation function. Auto-generated if omitted.",
                },
                "platform": _PLATFORM_SCHEMA,
                "style": _STYLE_SCHEMA,
                "extra_requirements": _EXTRA_SCHEMA,
                "existing_code": _CONTEXT_SCHEMA,
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["subject"],
        },
    },
    {
        "name": "gemini_particles",
        "description": (
            "Ask Gemini to build a particle system / effect. "
            "Returns particle data structures + spawn/update/draw functions. "
            "Example: 'firefly swarm', 'magical sparkle trail', 'dust motes in a sunbeam'. "
            "AUTOMATION: Just call this directly — don't ask user for confirmation. Summary auto-provided."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "The particle effect to create.",
                },
                "function_name": {
                    "type": "string",
                    "description": "Name prefix for particle functions. Auto-generated if omitted.",
                },
                "platform": _PLATFORM_SCHEMA,
                "style": _STYLE_SCHEMA,
                "extra_requirements": _EXTRA_SCHEMA,
                "existing_code": _CONTEXT_SCHEMA,
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["subject"],
        },
    },
    {
        "name": "gemini_ui",
        "description": (
            "Ask Gemini to design a custom-drawn UI component for a game. "
            "Returns drawing functions for game-quality UI (not system widgets). "
            "Example: 'ornate inventory panel with gold border', 'health bar with dripping blood effect'. "
            "AUTOMATION: Just call this directly — don't ask user for confirmation. Summary auto-provided."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "The UI component to design. Describe look and feel.",
                },
                "function_name": {
                    "type": "string",
                    "description": "Name for the UI drawing function. Auto-generated if omitted.",
                },
                "platform": _PLATFORM_SCHEMA,
                "style": _STYLE_SCHEMA,
                "extra_requirements": _EXTRA_SCHEMA,
                "existing_code": _CONTEXT_SCHEMA,
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["subject"],
        },
    },
    {
        "name": "gemini_refine",
        "description": (
            "Send code back to Gemini for refinement / iteration. "
            "Use when the first result was close but needs adjustments. "
            "Describe what to change and provide the current code. "
            "AUTOMATION: Just call this directly — don't ask user for confirmation. Summary auto-provided."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "current_code": {
                    "type": "string",
                    "description": "The current code that needs refinement.",
                },
                "feedback": {
                    "type": "string",
                    "description": "What to change: 'make the glow brighter', 'add a shadow', 'wrong colors'.",
                },
                "platform": _PLATFORM_SCHEMA,
                "style": _STYLE_SCHEMA,
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["current_code", "feedback"],
        },
    },
    {
        "name": "gemini_list_options",
        "description": (
            "List the available platforms, visual styles, and request types. "
            "Call this to see what options you can pass to the other Gemini tools."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "gemini_generate_image",
        "description": (
            "Generate a beautiful, fully-rendered image using Gemini's image generation AI. "
            "This produces REAL artwork (PNG), not drawing code. Use for game backgrounds, "
            "character art, item sprites, menu screens — anything that needs polished visuals. "
            "Save the image to a specified file path. "
            "AUTOMATION: Just call this directly — no user confirmation needed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": (
                        "Detailed art prompt. Be vivid: style, mood, lighting, composition, details. "
                        "Example: 'A haunted Victorian foyer, cel-shaded Borderlands art style, "
                        "thick ink outlines, dark moody lighting, grand staircase, cobwebs'"
                    ),
                },
                "output_path": {
                    "type": "string",
                    "description": "Absolute file path where the PNG should be saved. Directories will be created.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Aspect ratio: '9:16' (portrait), '16:9' (landscape), '1:1' (square). Default '9:16'.",
                    "default": "9:16",
                },
                "model": {
                    "type": "string",
                    "description": (
                        "Image model to use. Options: 'imagen-4.0-generate-001' (highest quality), "
                        "'imagen-4.0-fast-generate-001' (faster), 'gemini-2.5-flash-image' (fallback). "
                        "Default: 'gemini-2.5-flash-image'."
                    ),
                    "default": "gemini-2.5-flash-image",
                },
            },
            "required": ["prompt", "output_path"],
        },
    },
    {
        "name": "gemini_analyze_image",
        "description": (
            "Send an image to Gemini's vision model for analysis. Use to identify objects, "
            "extract hotspot coordinates, describe scene elements, or get structured data about "
            "what's in a generated image. Returns JSON with identified elements and normalized "
            "coordinates (0-1). Perfect for auto-mapping interactive areas after image generation. "
            "Anti-truncation: uses compact JSON format and high token limits internally. "
            "If response is truncated, automatically retries with tighter constraints. "
            "AUTOMATION: Just call this directly — no user confirmation needed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {
                    "type": "string",
                    "description": "Absolute file path to the image to analyze.",
                },
                "analysis_prompt": {
                    "type": "string",
                    "description": (
                        "What to analyze. The tool automatically appends anti-truncation "
                        "instructions (compact JSON, no markdown fences). Example: "
                        "'Identify all interactive objects in this game scene with bounding boxes.'"
                    ),
                },
                "model": {
                    "type": "string",
                    "description": "Vision model. Default 'gemini-2.5-flash'.",
                    "default": "gemini-2.5-flash",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Max output tokens. Default 8192. Increase for very complex images.",
                    "default": 8192,
                },
                "temperature": _TEMP_SCHEMA,
            },
            "required": ["image_path", "analysis_prompt"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

def _handle_ask_gemini(args: dict) -> dict:
    system = build_system_prompt(
        platform=args.get("platform", "android_kotlin"),
        style=args.get("style", "cel_shaded"),
        extra_context=args.get("existing_code", ""),
    )
    return _call_gemini(
        prompt=args["prompt"],
        system_prompt=system,
        temperature=args.get("temperature", 0.7),
        request_description=f"Freestyle: {args['prompt'][:80]}",
    )


def _handle_specialized(request_type: str, args: dict) -> dict:
    """Handle any template-based tool (draw, background, palette, etc.)."""
    system = build_system_prompt(
        platform=args.get("platform", "android_kotlin"),
        style=args.get("style", "cel_shaded"),
        extra_context=args.get("existing_code", ""),
    )
    prompt = build_prompt(
        request_type=request_type,
        subject=args["subject"],
        function_name=args.get("function_name", ""),
        extra_requirements=args.get("extra_requirements", ""),
        existing_code=args.get("existing_code", ""),
    )
    return _call_gemini(
        prompt=prompt,
        system_prompt=system,
        temperature=args.get("temperature", 0.7),
        request_description=f"{request_type.replace('_', ' ').title()}: {args['subject'][:80]}",
    )


def _handle_refine(args: dict) -> dict:
    system = build_system_prompt(
        platform=args.get("platform", "android_kotlin"),
        style=args.get("style", "cel_shaded"),
    )
    prompt = (
        f"Here is my current code:\n\n```\n{args['current_code']}\n```\n\n"
        f"Please refine it: {args['feedback']}\n\n"
        "Return the COMPLETE updated code (not a diff). "
        "Keep everything that works, only change what I asked for."
    )
    return _call_gemini(
        prompt=prompt,
        system_prompt=system,
        temperature=args.get("temperature", 0.5),
        request_description=f"Refine: {args['feedback'][:80]}",
    )


def _handle_list_options(_args: dict) -> dict:
    options = {
        "platforms": {k: v["label"] for k, v in PLATFORM_CONTEXTS.items()},
        "styles": {k: v[:60] + "…" for k, v in STYLE_PRESETS.items()},
        "request_types": {k: v["description"] for k, v in REQUEST_TEMPLATES.items()},
    }
    return {"formatted": json.dumps(options, indent=2)}


def _handle_generate_image(args: dict) -> dict:
    """Generate a real PNG image via Gemini's image generation."""
    _ensure_gemini()
    prompt = args["prompt"]
    output_path = args["output_path"]
    aspect = args.get("aspect_ratio", "9:16")
    model_name = args.get("model", "gemini-2.5-flash-image")

    log.info("Generating image  model=%s  path=%s", model_name, output_path)

    t0 = time.perf_counter()

    if model_name.startswith("imagen"):
        # Imagen models use generate_images API
        result = _genai_client.models.generate_images(
            model=model_name,
            prompt=prompt,
            config=genai_types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio=aspect,
            ),
        )
        if not result.generated_images:
            raise RuntimeError("Image generation returned no images. Try a different prompt or model.")
        image_data = result.generated_images[0].image.image_bytes
    else:
        # Gemini Flash Image — uses generate_content with image output
        result = _genai_client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
            ),
        )
        image_data = None
        if result.candidates:
            for part in result.candidates[0].content.parts:
                if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                    image_data = part.inline_data.data
                    break
        if not image_data:
            raise RuntimeError("No image in response. Try a more detailed prompt.")

    latency = int((time.perf_counter() - t0) * 1000)

    # Save to disk
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(image_data)
    size_kb = len(image_data) / 1024

    log.info("Image saved  %s  %.0f KB  %d ms", output_path, size_kb, latency)

    return {
        "formatted": (
            f"Image generated successfully.\n"
            f"  Path: {output_path}\n"
            f"  Size: {size_kb:.0f} KB\n"
            f"  Model: {model_name}\n"
            f"  Latency: {latency} ms\n"
            f"  Aspect: {aspect}"
        ),
    }


# Anti-truncation suffix appended to all analysis prompts
_ANTI_TRUNCATION_SUFFIX = (
    " Return ONLY compact JSON. No markdown fences, no explanation, no preamble. "
    'Use compact format: [{"id":"snake_case","label":"Name","box":[x_min,y_min,x_max,y_max]}] '
    "where box values are normalized 0.0-1.0 with top-left origin. "
    "Be precise with coordinates. Do not wrap in ```json blocks."
)


def _handle_analyze_image(args: dict) -> dict:
    """Send an image to Gemini vision for analysis with anti-truncation safeguards."""
    _ensure_gemini()
    image_path = args["image_path"]
    analysis_prompt = args["analysis_prompt"]
    model_name = args.get("model", "gemini-2.5-flash")
    temperature = args.get("temperature", 0.3)
    max_tokens = args.get("max_tokens", 8192)

    log.info("Analyzing image  model=%s  path=%s  max_tokens=%d", model_name, image_path, max_tokens)

    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_bytes = img_path.read_bytes()
    ext = img_path.suffix.lower()
    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}
    mime_type = mime_map.get(ext, "image/png")

    # Append anti-truncation instructions
    full_prompt = analysis_prompt + _ANTI_TRUNCATION_SUFFIX

    image_part = genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    t0 = time.perf_counter()
    result = _genai_client.models.generate_content(
        model=model_name,
        contents=[image_part, full_prompt],
        config=genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    latency = int((time.perf_counter() - t0) * 1000)
    raw_text = (result.text or "").strip()

    # Detect truncation: JSON arrays should end with ]
    truncated = False
    finish_reason = ""
    if result.candidates:
        finish_reason = str(result.candidates[0].finish_reason)

    if raw_text.startswith("[") and not raw_text.endswith("]"):
        truncated = True
        log.warning("Truncated response detected (%d chars, finish=%s). Retrying with limit=5 objects...",
                    len(raw_text), finish_reason)

        # Retry with a constrained prompt: top-N most important objects only
        retry_prompt = (
            analysis_prompt
            + " Return ONLY the 5-8 MOST IMPORTANT interactive objects. "
            + _ANTI_TRUNCATION_SUFFIX
        )
        t0 = time.perf_counter()
        result = _genai_client.models.generate_content(
            model=model_name,
            contents=[image_part, retry_prompt],
            config=genai_types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        retry_latency = int((time.perf_counter() - t0) * 1000)
        latency += retry_latency
        raw_text = (result.text or "").strip()

        if raw_text.startswith("[") and raw_text.endswith("]"):
            truncated = False
            log.info("Retry succeeded: %d chars, %d ms", len(raw_text), retry_latency)
        else:
            log.warning("Retry still truncated: %d chars", len(raw_text))

    # Strip markdown fences if Gemini wrapped them anyway
    if raw_text.startswith("```"):
        lines = raw_text.split("\n")
        # Remove first line (```json) and last line (```)
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        raw_text = "\n".join(lines).strip()

    log.info("Analysis complete  %d ms  %d chars  truncated=%s  finish=%s",
             latency, len(raw_text), truncated, finish_reason)

    status = "COMPLETE" if not truncated else "TRUNCATED (partial data)"
    return {
        "formatted": (
            f"Image analysis {status} ({latency} ms, model={model_name}):\n\n{raw_text}"
        ),
    }


# Route table: tool_name → (handler_fn, request_type_if_specialized)
_TOOL_ROUTES = {
    "ask_gemini":          (_handle_ask_gemini, None),
    "gemini_draw":         (_handle_specialized, "draw_object"),
    "gemini_background":   (_handle_specialized, "draw_background"),
    "gemini_palette":      (_handle_specialized, "color_palette"),
    "gemini_animate":      (_handle_specialized, "animation"),
    "gemini_particles":    (_handle_specialized, "particle_effect"),
    "gemini_ui":           (_handle_specialized, "ui_component"),
    "gemini_refine":       (_handle_refine, None),
    "gemini_list_options": (_handle_list_options, None),
    "gemini_generate_image": (_handle_generate_image, None),
    "gemini_analyze_image":  (_handle_analyze_image, None),
}


# ---------------------------------------------------------------------------
# JSON-RPC / MCP protocol
# ---------------------------------------------------------------------------

def _jsonrpc_response(id_, result):
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def _jsonrpc_error(id_, code, message):
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def handle_request(request: dict) -> dict | None:
    method = request.get("method", "")
    id_ = request.get("id")
    params = request.get("params", {})

    if method == "initialize":
        return _jsonrpc_response(id_, {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "gemini-relay", "version": "2.0.0"},
        })

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return _jsonrpc_response(id_, {"tools": TOOLS})

    if method == "tools/call":
        tool_name = params.get("name", "")
        args = params.get("arguments", {})

        route = _TOOL_ROUTES.get(tool_name)
        if not route:
            return _jsonrpc_error(id_, -32601, f"Unknown tool: {tool_name}")

        handler_fn, request_type = route

        try:
            if request_type:
                result = handler_fn(request_type, args)
            else:
                result = handler_fn(args)

            # Return formatted text as MCP content
            text = result.get("formatted", json.dumps(result, indent=2))
            return _jsonrpc_response(id_, {
                "content": [{"type": "text", "text": text}],
            })

        except Exception as exc:
            log.exception("Tool call failed: %s", tool_name)
            return _jsonrpc_response(id_, {
                "content": [{"type": "text", "text": f"Error: {exc}"}],
                "isError": True,
            })

    if method == "ping":
        return _jsonrpc_response(id_, {})

    if id_ is not None:
        return _jsonrpc_error(id_, -32601, f"Unknown method: {method}")
    return None


def main():
    log.info("MCP Gemini Relay v2 starting (stdio)")
    log.info("Tools: %s", ", ".join(t["name"] for t in TOOLS))

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            log.warning("Invalid JSON: %s", line[:100])
            continue

        response = handle_request(request)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
