"""Quick unit test for prompt_engine — no Gemini call needed."""
from prompt_engine import build_system_prompt, build_prompt, parse_response, format_for_copilot

# 1. System prompt
sp = build_system_prompt("android_kotlin", "neon_glow", "fun drawRoom(canvas: Canvas) {...}")
assert "android.graphics.Canvas" in sp
assert "neon" in sp.lower()
assert "drawRoom" in sp
print("System prompt: OK  (%d lines)" % len(sp.split("\n")))

# 2. Prompt building
p = build_prompt("draw_object", "a glowing ghost hand", "ghost_hand", "make it spooky")
assert "ghost_hand" in p
assert "glowing ghost hand" in p
assert "spooky" in p
print("Prompt building: OK")

# 3. Response parsing
fake = (
    "Here is the code:\n"
    "```kotlin\n"
    "fun drawGhostHand(canvas: Canvas, x: Float, y: Float) {\n"
    '    val paint = Paint()\n'
    '    paint.color = Color.parseColor("#8B5CF6")\n'
    '    canvas.drawCircle(x, y, 50f, paint)\n'
    "}\n"
    "```\n"
    "This draws a purple circle as a placeholder."
)
parsed = parse_response(fake)
assert len(parsed.code_blocks) == 1
assert parsed.code_blocks[0].language == "kotlin"
assert "drawGhostHand" in parsed.primary_code
assert "placeholder" in parsed.explanation
print("Response parsing: OK  (blocks=%d)" % len(parsed.code_blocks))

# 4. Formatting
fmt = format_for_copilot(parsed)
assert "kotlin" in fmt
assert "drawGhostHand" in fmt
print("Formatting: OK")

# 5. All request types generate valid prompts
from prompt_engine import REQUEST_TEMPLATES
for req_type in REQUEST_TEMPLATES:
    p = build_prompt(req_type, "test subject", "test_fn", "test extra")
    assert len(p) > 20, f"Template {req_type} produced empty prompt"
print("All %d request templates: OK" % len(REQUEST_TEMPLATES))

print("\nAll prompt_engine tests passed!")
