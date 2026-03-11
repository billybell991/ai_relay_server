# AI Relay Server v2 — Smart Copilot ↔ Gemini Bridge

A local bridge that lets VS Code Copilot collaborate with your Desktop Google Gemini in real time. Not a dumb pipe — a **smart translator** that gives Gemini precise platform, style, and context instructions so you get beautiful, ready-to-paste code every time.

## What Makes v2 Different

| v1 (dumb pipe) | v2 (smart bridge) |
|---|---|
| Raw prompt → raw response | Platform-aware prompts (Kotlin Canvas, Web, Godot, etc.) |
| Copilot has to explain everything | Style presets (cel-shaded, neon glow, handdrawn, etc.) |
| Response = markdown blob | Response = parsed code blocks, extracted and labeled |
| One generic tool | 9 specialized tools (draw, background, palette, animate, etc.) |
| No context passing | Can send existing code so Gemini matches your patterns |
| No refinement loop | `gemini_refine` — iterate on results without starting over |

## Modes

| Mode | How Copilot Talks to It | Best For |
|------|------------------------|----------|
| **MCP Server** (`mcp_server.py`) | Native tool calls in chat | **Recommended** — seamless, automatic |
| **HTTP Server** (`server.py`) | REST API at localhost:5000 | External tools, manual testing |

## The Tools Copilot Gets

| Tool | What It Does | Example |
|------|-------------|---------|
| `ask_gemini` | Freestyle prompt with smart context | "Write me a screen transition effect" |
| `gemini_draw` | Draw a game object / character / sprite | "a glowing ghost hand with purple tendrils" |
| `gemini_background` | Full-screen scene / environment | "haunted mansion foyer at midnight" |
| `gemini_palette` | Named color palette for a theme | "cyberpunk noir" |
| `gemini_animate` | Animation / motion effect | "flickering candle flame" |
| `gemini_particles` | Particle system | "magical sparkle trail" |
| `gemini_ui` | Custom-drawn UI component | "ornate inventory panel with gold border" |
| `gemini_refine` | Iterate on previous result | "make the glow brighter, add a shadow" |
| `gemini_list_options` | List platforms, styles, request types | *(no Gemini call needed)* |

---

## Quick Start (5 minutes)

### 1. Get a Gemini API Key

Go to [Google AI Studio](https://aistudio.google.com/apikey) → Create API Key → Copy it.

### 2. Set Up Environment

```powershell
cd C:\Stuff\ai_relay_server

# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Create your config
Copy-Item .env.example .env
```

Now edit `.env` and paste your API key:
```
GEMINI_API_KEY=AIzaSy...your-key-here...
```

### 3A. Run as MCP Server (Recommended)

Add this to your VS Code settings. Open **Settings (JSON)** or create/edit `.vscode/mcp.json` in any workspace:

```json
{
    "servers": {
        "gemini-relay": {
            "command": "c:/Stuff/ai_relay_server/venv/Scripts/python.exe",
            "args": ["c:/Stuff/ai_relay_server/mcp_server.py"]
        }
    }
}
```

Restart VS Code. Copilot now has 9 specialized Gemini tools:
- **`ask_gemini`** — Freestyle with smart platform/style context
- **`gemini_draw`** — Draw objects, characters, sprites
- **`gemini_background`** — Full scenes and environments
- **`gemini_palette`** — Color palettes for any mood
- **`gemini_animate`** — Motion effects and animations
- **`gemini_particles`** — Particle systems
- **`gemini_ui`** — Custom game UI components
- **`gemini_refine`** — Iterate on Gemini's output
- **`gemini_list_options`** — See all available platforms & styles

### 3B. Run as HTTP Server (Alternative)

```powershell
cd C:\Stuff\ai_relay_server
.\venv\Scripts\Activate.ps1
python server.py
```

Server runs at `http://127.0.0.1:5000`. Endpoints:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Server status + available options |
| GET | `/relay/options` | List all platforms, styles, types |
| POST | `/relay` | Smart freestyle prompt |
| POST | `/relay/draw` | Draw a game object |
| POST | `/relay/background` | Draw a full scene |
| POST | `/relay/palette` | Generate color palette |
| POST | `/relay/animate` | Create animation |
| POST | `/relay/particles` | Build particle system |
| POST | `/relay/ui` | Design UI component |
| POST | `/relay/refine` | Refine existing code |
| POST | `/relay/chat` | Multi-turn conversation |
| GET | `/history` | View recent exchanges |
| DELETE | `/history` | Clear history |

---

## How the Collaboration Works

```
┌─────────────┐     prompt      ┌──────────────┐    API call    ┌─────────┐
│  VS Code    │ ──────────────► │  Relay       │ ─────────────► │ Google  │
│  Copilot    │                 │  Server      │                │ Gemini  │
│  (Logic)    │ ◄────────────── │  (Bridge)    │ ◄───────────── │ (Art)   │
└─────────────┘   art/code      └──────────────┘   response     └─────────┘
```

1. You ask Copilot to build a game
2. Copilot writes game logic, architecture, state management
3. When Copilot needs beautiful visuals, it calls specialized tools:
   - `gemini_draw("a glowing ghost hand with purple tendrils")` → drawing function
   - `gemini_palette("haunted Victorian mansion")` → complete color scheme
   - `gemini_background("moonlit graveyard with fog")` → full scene renderer
   - `gemini_animate("flickering candle flame")` → animation with easing
4. Each call includes the target platform (Kotlin/Canvas) and visual style (cel-shaded)
5. Gemini returns **parsed, ready-to-apply code** — not markdown soup
6. If the first result isn't right: `gemini_refine(code, "make the glow brighter")`
7. Copilot integrates it directly into the game files
8. You get a playable game — no copy-paste needed

### Supported Platforms

| Key | Target |
|-----|--------|
| `android_kotlin` | Android Canvas (Paint, Path, RectF) — **default** |
| `android_compose` | Jetpack Compose (DrawScope, Material3) |
| `web_canvas` | HTML5 Canvas 2D |
| `godot` | Godot 4 / GDScript |
| `python_pygame` | Python / Pygame |
| `css` | Modern CSS (gradients, shadows, animations) |
| `glsl` | GLSL ES 3.0 fragment shaders |

### Visual Styles

| Key | Look |
|-----|------|
| `cel_shaded` | Bold outlines, flat fills, high contrast — **default** |
| `neon_glow` | Dark backgrounds, bright neon, bloom effects |
| `retro_pixel` | Limited palette, crisp edges, dithering |
| `watercolor` | Soft edges, muted palette, painterly |
| `flat_modern` | Clean geometry, Material Design, subtle shadows |
| `dark_gothic` | Desaturated, heavy shadows, decayed textures |
| `hand_drawn` | Irregular lines, crosshatch, notebook feel |

---

## Testing

```powershell
# Test HTTP server (start server first)
python test_relay.py

# Test MCP server
python test_relay.py --mcp
```

---

## Configuration

All settings in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | *(required)* | Your Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Model to use |
| `RELAY_HOST` | `127.0.0.1` | Server bind address |
| `RELAY_PORT` | `5000` | Server port |
| `GEMINI_SYSTEM_PROMPT` | Art specialist | Default system prompt for Gemini |

### Changing Gemini's Role

Edit the system prompt in `.env` to make Gemini focus on different specialties:

```bash
# For pixel art
GEMINI_SYSTEM_PROMPT=You are a pixel art specialist. Generate sprite drawing code...

# For 3D shaders
GEMINI_SYSTEM_PROMPT=You are a shader programmer. Write GLSL/HLSL code...

# For UI/UX
GEMINI_SYSTEM_PROMPT=You are a UI designer. Create beautiful interface layouts...
```

---

## Security Notes

- Server binds to `127.0.0.1` only — not accessible from the network
- CORS restricted to localhost origins
- API key stays in `.env` (gitignored) — never transmitted except to Google
- No data stored to disk — history is in-memory only

---

## File Structure

```
ai_relay_server/
├── server.py          # HTTP relay server v2 (FastAPI + prompt engine)
├── mcp_server.py      # MCP server v2 (9 specialized tools)
├── prompt_engine.py   # Smart prompts, response parsing, presets
├── test_relay.py      # Smoke tests for both modes
├── requirements.txt   # Python dependencies
├── .env.example       # Config template
├── .env               # Your actual config (gitignored)
├── .gitignore         # Git exclusions
└── README.md          # This file
```
