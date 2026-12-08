"""Chat completions and native Ollama generation share one prompt interface."""
import json
from typing import Optional
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def is_ollama(api_url):
    return urlparse(api_url).path.rstrip("/") == "/api/generate"


def call_llm(api_url: str, api_key: str, model: str, prompt: str, timeout: int = 300) -> Optional[str]:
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
