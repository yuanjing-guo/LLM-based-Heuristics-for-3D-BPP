"""Chat completions and native Ollama generation share one prompt interface."""

import json
import re
from typing import Optional
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen


def is_ollama(api_url):
    return urlparse(api_url).path.rstrip("/") == "/api/generate"


def call_llm(
    api_url: str, api_key: str, model: str, prompt: str, timeout: int = 300
) -> Optional[str]:
    headers = {"Content-Type": "application/json"}
    if is_ollama(api_url):
        payload = {"model": model, "prompt": prompt, "stream": False}
    else:
        headers["Authorization"] = f"Bearer {api_key}"
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    request = Request(api_url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urlopen(request, timeout=timeout) as response:
        obj = json.load(response)
    if is_ollama(api_url):
        return obj["response"]
    return obj["choices"][0]["message"]["content"]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def official_response(key, model, prompt, timeout=300, *, schema=None, max_output=3500):
    """Send only the design brief and aggregate development feedback."""
    if not key:
        raise ValueError("An OpenAI API key is required")
    schema = schema or {
        "type": "object",
        "properties": {k: {"type": "string"} for k in ("hypothesis", "score")},
        "required": ["hypothesis", "score"],
        "additionalProperties": False,
    }
    body = {
        "model": model,
        "input": prompt,
        "store": False,
        "max_output_tokens": max_output,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "ranking",
                "strict": True,
                "schema": schema,
            }
        },
    }
    req = Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with build_opener(_NoRedirect).open(req, timeout=timeout) as response:
        obj = json.load(response)
    if obj.get("status") != "completed" or not (
        obj.get("model") == model
        or re.fullmatch(re.escape(model) + r"-\d{4}-\d{2}-\d{2}", obj.get("model", ""))
    ):
        raise ValueError("Incomplete response or unexpected model")
    text = "".join(
        part["text"]
        for item in obj["output"]
        if item.get("type") == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    )
    return {
        "response_id": obj["id"],
        "model": obj["model"],
        "usage": obj["usage"],
        "candidate": json.loads(text),
    }
