import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tools import execute_tool, tools

URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3.5:4b"
SYSTEM_PROMPT = """You are Emma, a helpful personal AI assistant.
Use get_time for current times and calculate for arithmetic.
For a combined request, call all necessary tools. Never invent results.
Use successful results without repeating the same calls. If a tool fails,
correct the arguments or explain the error. Answer concisely."""


def call_model(messages):
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.2, "num_predict": 512, "num_ctx": 4096, "num_gpu": 0},
    }
    request = Request(URL, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=300) as response:
            return json.load(response)["message"]
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Check that ollama serve is running. {exc}") from exc


def run_agent(user_message, max_iterations=8):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        print(f"[Model call {iteration}/{max_iterations}]")
        assistant = call_model(messages)
        messages.append(assistant)  # Keep the request before its tool results.

        calls = assistant.get("tool_calls")
        if not calls:
            return assistant.get("content") or "The model returned no text."

        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                function = {}
            name = function.get("name", "unknown")
            arguments = function.get("arguments", {})
            try:
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                result = execute_tool(name, arguments)
                content = result if isinstance(result, str) else json.dumps(result, allow_nan=False)
            except Exception as exc:
                content = f"Error: {exc}"

            print(f"Tool: {name!r} | Arguments: {arguments!r} | Result: {content!r}")
            messages.append({"role": "tool", "tool_name": str(name), "content": content})

    return f"Stopped after {max_iterations} model calls without a final answer."

