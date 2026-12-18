"""Plain HTTP transport. The application owns the agent loop and the vector index."""
import json
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))


class ModelError(Exception):
    """A model is unavailable or returned an invalid response."""


class Provider:
    def __init__(self):
        self.base = (os.getenv("API_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
        self.chat_model = os.getenv("CHAT_MODEL") or "qwen2.5:3b"
        self.embed_base = (os.getenv("EMBED_BASE_URL") or self.base).rstrip("/")
        self.embed_model = os.getenv("EMBED_MODEL") or "nomic-embed-text"
        self.key = os.getenv("API_KEY")
        self.embed_key = os.getenv("EMBED_API_KEY") or (
            self.key if self.base == self.embed_base else None
        )

    @staticmethod
    def _post(url, key, payload):
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            request = Request(url, data=json.dumps(payload).encode(), headers=headers)
            with urlopen(request, timeout=90) as result:
                return json.load(result)
        except (OSError, ValueError) as exc:
            raise ModelError("Model request failed. Check the endpoint and model name.") from exc

    def embed(self, texts, query=False):
        prefix = ""
        if "nomic-embed-text" in self.embed_model.lower():
            prefix = "search_query: " if query else "search_document: "
        rows = []
        for start in range(0, len(texts), 8):
            batch = [prefix + t for t in texts[start:start + 8]]
            data = self._post(self.embed_base + "/embeddings", self.embed_key,
                              {"model": self.embed_model, "input": batch})
            try:
                vectors = sorted(data["data"], key=lambda x: x["index"])
                if [item["index"] for item in vectors] != list(range(len(batch))):
                    raise ValueError("Invalid vector order")
                for item in vectors:
                    v = [float(n) for n in item["embedding"]]
                    norm = math.sqrt(sum(n*n for n in v))
                    if not norm or not math.isfinite(norm) or (rows and len(rows[0]) != len(v)):
                        raise ValueError("Invalid embedding")
                    rows.append([n / norm for n in v])
            except (KeyError, ValueError, TypeError) as exc:
                raise ModelError("Invalid embedding response.") from exc
        return rows

    def chat(self, messages, temperature, max_tokens, tools=None):
        payload = dict(model=self.chat_model, messages=messages, temperature=temperature,
                       max_tokens=max_tokens, stream=False)
        if tools:
            payload["tools"] = tools
        result = self._post(self.base + "/chat/completions", self.key, payload)
        try:
            reply = result["choices"][0]["message"]
            if not isinstance(reply, dict) or not (reply.get("content") or reply.get("tool_calls")):
                raise ValueError("Empty response")
            return reply
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise ModelError("Invalid chat response.") from exc
