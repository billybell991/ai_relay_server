"""
Prompt engineering, response parsing, and project context for the relay.

This is the "brain" — it turns my rough requests into perfectly structured
prompts that Gemini can't misunderstand, and parses Gemini's responses into
clean, ready-to-apply code blocks.
"""

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Parsed response
# ---------------------------------------------------------------------------

@dataclass
class CodeBlock:
    """A single code block extracted from Gemini's response."""
    language: str        # "kotlin", "python", "glsl", "css", etc.
    code: str            # The raw code, no fences
    label: str = ""      # Optional label/filename if Gemini provided one


@dataclass
class ParsedResponse:
    """Structured result from Gemini."""
    raw: str                              # Full raw response
    code_blocks: list[CodeBlock] = field(default_factory=list)
    explanation: str = ""                 # Any non-code text
    primary_code: str = ""                # The main/largest code block (convenience)
    primary_language: str = ""            # Language of the primary block


def parse_response(raw: str) -> ParsedResponse:
    """Extract code blocks and explanation from Gemini's markdown response."""
    # Match ```language\ncode\n``` blocks
    pattern = r"```(\w*)\s*\n(.*?)```"
    matches = list(re.finditer(pattern, raw, re.DOTALL))

    blocks = []
    for m in matches:
        lang = m.group(1).lower() or "text"
        code = m.group(2).strip()
        blocks.append(CodeBlock(language=lang, code=code))

    # Everything outside code fences is explanation
    explanation = re.sub(pattern, "", raw, flags=re.DOTALL).strip()
    # Clean up excessive blank lines in explanation
    explanation = re.sub(r"\n{3,}", "\n\n", explanation)

    primary = max(blocks, key=lambda b: len(b.code)) if blocks else None

    return ParsedResponse(
        raw=raw,
        code_blocks=blocks,
        explanation=explanation,
        primary_code=primary.code if primary else raw,
        primary_language=primary.language if primary else "",
    )


# ---------------------------------------------------------------------------
# Project context presets
# ---------------------------------------------------------------------------

# These tell Gemini exactly what tech stack and style we're targeting.
# Eliminates wrong-language guesses entirely.

PLATFORM_CONTEXTS = {
    "android_kotlin": {
        "label": "Android / Kotlin Canvas",
        "instruction": (
            "Target platform: Android (Kotlin). "
            "Use android.graphics.Canvas, Paint, Path, RectF, Color. "
            "Use Float coordinates. Assume the drawing function receives "
            "(canvas: Canvas, width: Float, height: Float). "
            "Use normalized 0f–1f coordinates multiplied by width/height for positioning. "
            "Import only from android.graphics.* and kotlin.math.*. "
            "No Jetpack Compose. No XML. Pure Canvas drawing."
        ),
    },
    "android_compose": {
        "label": "Android / Jetpack Compose",
        "instruction": (
            "Target platform: Android with Jetpack Compose. "
            "Use Compose Canvas (DrawScope), Compose Color, Offset, Size. "
            "Write @Composable functions. Use Modifier.drawBehind or Canvas {}. "
            "Material3 theming when applicable."
        ),
    },
    "web_canvas": {
        "label": "Web / HTML5 Canvas",
        "instruction": (
            "Target platform: Web browser. "
            "Use HTML5 Canvas 2D context (ctx). "
            "Assume function receives (ctx: CanvasRenderingContext2D, w: number, h: number). "
            "Use normalized 0–1 coordinates multiplied by w/h. "
            "Plain JavaScript, no frameworks. No DOM manipulation beyond the canvas."
        ),
    },
    "godot": {
        "label": "Godot 4 / GDScript",
        "instruction": (
            "Target platform: Godot 4 engine. "
            "Use GDScript. Use _draw() override, draw_rect, draw_circle, draw_line, etc. "
            "For 3D, use MeshInstance3D with procedural meshes (BoxMesh, SphereMesh, etc.). "
            "Use @export annotations for tweakable parameters."
        ),
    },
    "python_pygame": {
        "label": "Python / Pygame",
        "instruction": (
            "Target platform: Python with Pygame. "
            "Use pygame.draw, pygame.Surface. "
            "Assume surface and dimensions are provided. "
            "Use (r, g, b) tuples for colors."
        ),
    },
    "css": {
        "label": "CSS / Web Styling",
        "instruction": (
            "Target platform: Modern CSS. "
            "Use CSS custom properties (--var), gradients, box-shadow, backdrop-filter. "
            "Mobile-first responsive. Prefer flexbox/grid. No preprocessors."
        ),
    },
    "glsl": {
        "label": "GLSL Shaders",
        "instruction": (
            "Target: GLSL ES 3.0 fragment shaders. "
            "Provide both vertex and fragment shaders if needed. "
            "Use uniform float u_time for animation. "
            "Normalize coordinates to 0–1 range."
        ),
    },
}

# ---------------------------------------------------------------------------
# Visual style presets
# ---------------------------------------------------------------------------

STYLE_PRESETS = {
    "cel_shaded": (
        "Visual style: Modern cel-shaded / toonish. "
        "Bold outlines (2–4px dark stroke around shapes). "
        "Flat color fills with at most 2–3 shading steps (no smooth gradients for shading). "
        "High contrast. Saturated, punchy colors. "
        "Think Ghibli-meets-Borderlands for game art."
    ),
    "neon_glow": (
        "Visual style: Neon glow / cyberpunk. "
        "Dark backgrounds (#0a0a1a or similar). "
        "Bright neon colors with glow effects (use blur/shadow layers). "
        "Bloom-like halos around light sources. "
        "Think Tron / Blade Runner aesthetic."
    ),
    "retro_pixel": (
        "Visual style: Retro pixel art. "
        "Use a limited palette (8–16 colors). "
        "Crisp edges, no anti-aliasing. "
        "Dithering patterns for gradients. "
        "Think SNES / GBA era."
    ),
    "watercolor": (
        "Visual style: Soft watercolor / painterly. "
        "Soft edges, slight color bleed between shapes. "
        "Muted, natural palette with warm undertones. "
        "Subtle texture overlays. "
        "Think children's book illustration."
    ),
    "flat_modern": (
        "Visual style: Flat modern / Material Design. "
        "Clean geometric shapes, no outlines. "
        "Subtle shadows (elevation). Consistent padding/spacing. "
        "Google Material 3 color system. "
        "Think polished mobile app."
    ),
    "dark_gothic": (
        "Visual style: Dark gothic / horror. "
        "Very dark palette with desaturated accent colors (blood red, sickly green). "
        "Heavy vignetting. Harsh shadows. "
        "Cracked/decayed texture suggestions. "
        "Think Darkest Dungeon / Limbo."
    ),
    "hand_drawn": (
        "Visual style: Hand-drawn / sketchy. "
        "Irregular line widths (simulate pen pressure). "
        "Slightly off-axis shapes (nothing perfectly straight). "
        "Warm paper-tone background. Crosshatch shading. "
        "Think notebook doodle brought to life."
    ),
}

# ---------------------------------------------------------------------------
# Request types — specialized prompt templates
# ---------------------------------------------------------------------------

REQUEST_TEMPLATES = {
    "draw_object": {
        "description": "Draw a specific game object / character / item",
        "template": (
            "Draw {subject}.\n\n"
            "Requirements:\n"
            "- Complete, self-contained drawing function\n"
            "- Position parameters: x, y (center point, normalized 0–1)\n"
            "- Scale parameter: size (normalized, e.g. 0.15 = 15% of screen)\n"
            "- Rich detail: use layers of shapes to build up the visual\n"
            "- Include shading/highlights to give depth\n"
            "{extra_requirements}\n\n"
            "Return ONLY the drawing function. No main/setup code. No explanation.\n"
            "Name the function: draw_{function_name}"
        ),
    },
    "draw_background": {
        "description": "Draw a full-screen game background / scene",
        "template": (
            "Draw a full-screen background for: {subject}.\n\n"
            "Requirements:\n"
            "- Fill the entire canvas\n"
            "- Use atmospheric perspective (darker/bluer in distance)\n"
            "- Include at least 3 depth layers (far, mid, near)\n"
            "- Environmental details (particles, lighting effects)\n"
            "- Must feel like a real game environment, not a flat color\n"
            "{extra_requirements}\n\n"
            "Return ONLY the drawing function. No main/setup code. No explanation.\n"
            "Name the function: draw_{function_name}_background"
        ),
    },
    "color_palette": {
        "description": "Generate a color palette for a theme/mood",
        "template": (
            "Generate a complete color palette for: {subject}.\n\n"
            "Return exactly this structure:\n"
            "- primary: main color (hex)\n"
            "- secondary: complementary color (hex)\n"
            "- accent: pop/highlight color (hex)\n"
            "- background_dark: deep background (hex)\n"
            "- background_light: lighter background (hex)\n"
            "- text_primary: main text color (hex)\n"
            "- text_secondary: dimmer text color (hex)\n"
            "- success / warning / danger: status colors (hex)\n"
            "- shadow: shadow color with alpha\n"
            "- 3 additional thematic colors with descriptive names\n"
            "{extra_requirements}\n\n"
            "Return as a code constant/object. No explanation."
        ),
    },
    "animation": {
        "description": "Create an animation / motion effect",
        "template": (
            "Create an animation for: {subject}.\n\n"
            "Requirements:\n"
            "- Takes a progress parameter t (0.0 to 1.0) for the animation cycle\n"
            "- Smooth easing (not linear unless specified)\n"
            "- Include both the drawing and the motion math\n"
            "- Should loop seamlessly if repeated\n"
            "{extra_requirements}\n\n"
            "Return ONLY the animation drawing function. No timer/loop setup code.\n"
            "Name the function: animate_{function_name}"
        ),
    },
    "particle_effect": {
        "description": "Create a particle system / effect",
        "template": (
            "Create a particle effect for: {subject}.\n\n"
            "Requirements:\n"
            "- Particle data class/struct with: x, y, vx, vy, life, color, size\n"
            "- Spawn function that creates particles at a given position\n"
            "- Update function that moves/ages particles (takes deltaTime)\n"
            "- Draw function that renders all active particles\n"
            "- Use alpha fade-out as particles age\n"
            "- At least 3 visual variation types within the system\n"
            "{extra_requirements}\n\n"
            "Return all functions as a cohesive unit. No main loop. No explanation."
        ),
    },
    "ui_component": {
        "description": "Design a UI element (button, dialog, HUD, menu)",
        "template": (
            "Design a UI component: {subject}.\n\n"
            "Requirements:\n"
            "- Clean, polished game UI (not default/system widgets)\n"
            "- Custom drawn (no framework widgets)\n"
            "- Include: background, border/frame, content area, shadow\n"
            "- Touch/click-friendly sizing (min 44dp/px hit area)\n"
            "- State variants if applicable (normal, pressed, disabled)\n"
            "{extra_requirements}\n\n"
            "Return ONLY the drawing function(s). No explanation.\n"
            "Name the main function: draw_{function_name}"
        ),
    },
    "shader": {
        "description": "Write a visual shader effect",
        "template": (
            "Write a shader for: {subject}.\n\n"
            "Requirements:\n"
            "- Production-quality visual effect\n"
            "- Parameterized (uniform controls for intensity, color, speed)\n"
            "- Optimized for mobile GPU if applicable\n"
            "- Include comments explaining the math\n"
            "{extra_requirements}\n\n"
            "Return the complete shader code. No explanation."
        ),
    },
    "freestyle": {
        "description": "Open-ended creative request (any art/visual task)",
        "template": (
            "{subject}\n\n"
            "{extra_requirements}\n\n"
            "Return clean, production-ready code. Fenced in a code block. "
            "Minimize explanation — let the code speak."
        ),
    },
}


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_system_prompt(
    platform: str = "android_kotlin",
    style: str = "cel_shaded",
    extra_context: str = "",
) -> str:
    """Build a rich system prompt from platform + style + context."""
    parts = [
        "You are a senior game artist and graphics programmer working on BellForge.",
        "BellForge is a project by Billy Bell — a one-stop automated pipeline that lets "
        "a layman create their own Android game with a handful of simple prompts. "
        "Copilot (Claude) handles architecture/logic; you (Gemini) handle all visual/creative code.",
        "You produce beautiful, production-ready visual code.",
        "Your code is clean, well-structured, and immediately usable.",
        "",
        "=== TARGET PLATFORM ===",
        PLATFORM_CONTEXTS.get(platform, PLATFORM_CONTEXTS["android_kotlin"])["instruction"],
        "",
        "=== VISUAL STYLE ===",
        STYLE_PRESETS.get(style, STYLE_PRESETS["cel_shaded"]),
        "",
        "=== OUTPUT RULES ===",
        "1. Return code in fenced code blocks with the correct language tag.",
        "2. One function per task unless multiple are logically needed.",
        "3. Use descriptive variable names (not a, b, c).",
        "4. Include inline comments only for non-obvious math/logic.",
        "5. No boilerplate. No main(). No setup code. Just the drawing functions.",
        "6. No placeholder comments like '// add more here'. Ship complete code.",
        "7. Use rich visual detail — multiple shape layers, gradients, shadows.",
        "8. Colors as hex constants at the top of the function for easy tweaking.",
    ]

    if extra_context:
        parts.extend(["", "=== PROJECT CONTEXT ===", extra_context])

    return "\n".join(parts)


def build_prompt(
    request_type: str,
    subject: str,
    function_name: str = "",
    extra_requirements: str = "",
    existing_code: str = "",
) -> str:
    """Build a concrete prompt from a template + parameters."""
    template_info = REQUEST_TEMPLATES.get(request_type, REQUEST_TEMPLATES["freestyle"])
    template = template_info["template"]

    # Auto-generate function name from subject if not provided
    if not function_name:
        function_name = re.sub(r"[^a-z0-9]+", "_", subject.lower()).strip("_")
        # Shorten to something reasonable
        parts = function_name.split("_")[:4]
        function_name = "_".join(parts)

    prompt = template.format(
        subject=subject,
        function_name=function_name,
        extra_requirements=extra_requirements,
    )

    if existing_code:
        prompt += (
            "\n\n=== EXISTING CODE CONTEXT ===\n"
            "Match the style, naming conventions, and patterns of this existing code:\n"
            f"```\n{existing_code}\n```"
        )

    return prompt


# ---------------------------------------------------------------------------
# Summary builder — gives the user a quick digest of the Gemini exchange
# ---------------------------------------------------------------------------

def build_summary(
    request_description: str,
    parsed: "ParsedResponse",
    latency_ms: int = 0,
    model: str = "",
) -> str:
    """Build a short, user-friendly summary of the Gemini exchange."""
    lines = ["📋 **Gemini Bridge Summary**"]
    lines.append(f"  → Request: {request_description}")
    if model:
        lines.append(f"  → Model: {model}")
    if latency_ms:
        lines.append(f"  → Latency: {latency_ms}ms")
    if parsed.code_blocks:
        langs = ", ".join(dict.fromkeys(b.language for b in parsed.code_blocks))
        lines.append(f"  → Response: {len(parsed.code_blocks)} code block(s) [{langs}]")
    else:
        lines.append("  → Response: text only (no code blocks)")
    # Include first ~120 chars of explanation as a teaser
    if parsed.explanation:
        teaser = parsed.explanation[:150].replace("\n", " ").strip()
        if len(parsed.explanation) > 150:
            teaser += "…"
        lines.append(f"  → Gemini notes: {teaser}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convenience: format result for Copilot consumption
# ---------------------------------------------------------------------------

def format_for_copilot(parsed: ParsedResponse, summary: str = "") -> str:
    """Format a parsed response into a clean string optimized for Copilot to consume."""
    parts = []

    # Lead with the summary so the user sees the digest first
    if summary:
        parts.append(summary)
        parts.append("")

    if parsed.code_blocks:
        for i, block in enumerate(parsed.code_blocks):
            if len(parsed.code_blocks) > 1:
                label = block.label or f"Block {i + 1}"
                parts.append(f"--- {label} ({block.language}) ---")
            parts.append(f"```{block.language}")
            parts.append(block.code)
            parts.append("```")
            parts.append("")

    if parsed.explanation:
        parts.append("Notes from Gemini:")
        parts.append(parsed.explanation)

    return "\n".join(parts)
