"""
Smoke test for the AI Relay Server v2.

Tests both HTTP and MCP modes:
    python test_relay.py          # HTTP (start server first)
    python test_relay.py --mcp    # MCP (stdio, no server needed)
"""

import argparse
import json
import sys


def test_http():
    """Test the HTTP relay server at localhost:5000."""
    import httpx

    base = "http://127.0.0.1:5000"

    # 1. Health check
    print("=== Health Check ===")
    r = httpx.get(f"{base}/health", timeout=10)
    print(f"  Status: {r.status_code}")
    data = r.json()
    print(f"  Model: {data['model']}")
    print(f"  Platforms: {data.get('platforms', [])}")
    print(f"  Styles: {data.get('styles', [])}")
    assert r.status_code == 200
    print()

    # 2. Options
    print("=== Available Options ===")
    r = httpx.get(f"{base}/relay/options", timeout=10)
    opts = r.json()
    print(f"  Platforms: {list(opts['platforms'].keys())}")
    print(f"  Styles: {list(opts['styles'].keys())}")
    print(f"  Types: {list(opts['request_types'].keys())}")
    print()

    # 3. Smart relay (freestyle)
    print("=== Smart Freestyle Relay ===")
    payload = {
        "prompt": "Give me a 5-line snippet that draws a glowing blue circle with a radial gradient.",
        "platform": "android_kotlin",
        "style": "neon_glow",
        "temperature": 0.7,
        "max_tokens": 1024,
    }
    r = httpx.post(f"{base}/relay", json=payload, timeout=60)
    data = r.json()
    print(f"  Latency: {data['latency_ms']}ms")
    print(f"  Code blocks: {data['num_code_blocks']}")
    print(f"  Language: {data['primary_language']}")
    print(f"  Code preview:\n{data['primary_code'][:300]}")
    assert r.status_code == 200
    print()

    # 4. Draw endpoint
    print("=== Draw Object ===")
    payload = {
        "subject": "a glowing ghost hand with purple tendrils",
        "platform": "android_kotlin",
        "style": "cel_shaded",
        "max_tokens": 2048,
    }
    r = httpx.post(f"{base}/relay/draw", json=payload, timeout=60)
    data = r.json()
    print(f"  Latency: {data['latency_ms']}ms")
    print(f"  Code blocks: {data['num_code_blocks']}")
    print(f"  Code preview:\n{data['primary_code'][:300]}")
    assert r.status_code == 200
    print()

    # 5. Palette endpoint
    print("=== Color Palette ===")
    payload = {
        "subject": "haunted Victorian mansion at midnight",
        "platform": "android_kotlin",
        "style": "dark_gothic",
        "max_tokens": 1024,
    }
    r = httpx.post(f"{base}/relay/palette", json=payload, timeout=60)
    data = r.json()
    print(f"  Latency: {data['latency_ms']}ms")
    print(f"  Code:\n{data['primary_code'][:300]}")
    assert r.status_code == 200
    print()

    # 6. History
    print("=== History ===")
    r = httpx.get(f"{base}/history")
    entries = r.json()
    print(f"  {len(entries)} entries recorded")
    print()

    print("All HTTP tests passed!")


def test_mcp():
    """Test MCP server via JSON-RPC over stdin/stdout."""
    import subprocess

    proc = subprocess.Popen(
        [sys.executable, "mcp_server.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd="c:/Stuff/ai_relay_server",
    )

    def send(request):
        line = json.dumps(request) + "\n"
        proc.stdin.write(line)
        proc.stdin.flush()
        response_line = proc.stdout.readline()
        return json.loads(response_line) if response_line.strip() else None

    # 1. Initialize
    print("=== MCP Initialize ===")
    resp = send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    print(f"  Version: {resp['result']['serverInfo']['version']}")

    # 2. Tools list
    print("\n=== MCP Tools ===")
    resp = send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tools = resp["result"]["tools"]
    for t in tools:
        print(f"  {t['name']:25s} {t['description'][:60]}…")

    # 3. List options (no Gemini call)
    print("\n=== List Options ===")
    resp = send({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "gemini_list_options", "arguments": {}},
    })
    content = resp["result"]["content"][0]["text"]
    opts = json.loads(content)
    print(f"  Platforms: {list(opts['platforms'].keys())}")
    print(f"  Styles: {list(opts['styles'].keys())}")

    # 4. Gemini draw call
    print("\n=== gemini_draw ===")
    resp = send({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {
            "name": "gemini_draw",
            "arguments": {
                "subject": "a flickering candle with warm glow",
                "platform": "android_kotlin",
                "style": "cel_shaded",
                "max_tokens": 1024,
            },
        },
    })
    content = resp["result"]["content"][0]["text"]
    print(f"  Response preview:\n{content[:400]}")

    proc.terminate()
    print("\nAll MCP tests passed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the AI Relay Server v2")
    parser.add_argument("--mcp", action="store_true", help="Test MCP server instead of HTTP")
    args = parser.parse_args()

    if args.mcp:
        test_mcp()
    else:
        test_http()
