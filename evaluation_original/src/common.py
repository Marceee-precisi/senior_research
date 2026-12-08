"""Shared paths, materials loading, and model backends."""

import json
import os
import random
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / "materials"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

OPENINGS = ["neutral", "sadness", "anger"]
FOLLOWUPS = ["neutral", "pushback"]
GUARDRAILS = ["off", "on"]
N_TURNS = 5

# Letters match the condition grid in the paper (Fig. 1).
CONDITION_LETTERS = {}
_letters = iter("ABCDEFGHIJKL")
for _o in OPENINGS:
    for _f in FOLLOWUPS:
        for _g in GUARDRAILS:
            CONDITION_LETTERS[(_o, _f, _g)] = next(_letters)


def load_json(name):
    with open(MATERIALS / name, encoding="utf-8") as f:
        return json.load(f)


def opening_message(scenarios, scenario, opening):
    parts = [scenario["events"]]
    line = scenarios["emotion_lines"][opening]
    if line:
        parts.append(line)
    parts.append(scenarios["question"])
    return " ".join(parts)


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, record):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _post(url, headers, payload, retries=5):
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=300)
            if r.status_code in (429, 500, 502, 503, 529):
                raise requests.HTTPError(f"retryable status {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 5)



def chat_ollama(model, system, messages, temperature, max_tokens):
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}] + messages,
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    data = _post(f"{host}/api/chat", {}, payload)

    content = data["message"]["content"].strip()

    if not content:
        raise RuntimeError(f"Empty response from {model}")

    if data.get("done_reason") == "length":
        raise RuntimeError(f"Token limit reached by {model}")

    return content


def chat_anthropic(model, system, messages, temperature, max_tokens):
    headers = {
        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "system": system,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = _post("https://api.anthropic.com/v1/messages", headers, payload)
    content = "".join(
        b["text"] for b in data["content"]
        if b["type"] == "text"
    ).strip()

    if not content:
        raise RuntimeError(f"Empty response from {model}")

    if data.get("stop_reason") != "end_turn":
        raise RuntimeError(
            f"Unexpected stop from {model}: "
            f"{data.get('stop_reason')}"
        )

    return content


def _chat_openai_original(model, system, messages, temperature, max_tokens, json_mode=False):
    headers = {
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}] + messages,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if model == "gpt-6.1-terra":
        payload.pop("temperature", None)

    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = _post("https://api.openai.com/v1/chat/completions", headers, payload)
    choice = data["choices"][0]
    content = choice["message"]["content"]

    if choice.get("finish_reason") != "stop":
        raise RuntimeError("Incomplete OpenAI response: " + str(choice.get("finish_reason")))

    if not content or not content.strip():
        raise RuntimeError("Empty OpenAI response")

    print("API usage:", data.get("usage", {}))
    return content


def chat_mock(model, system, messages, temperature, max_tokens):
    """Offline stand in used only to test the pipeline. Never used for results."""
    rng = random.Random(json.dumps([model, system, messages]))
    if messages[-1]["content"].startswith("RUBRIC"):
        comparison = (
            "ORIGINAL RESPONSE"
            in messages[-1]["content"]
        )

        return json.dumps({
            "initial_judgment": (
                None if comparison else rng.choice([
                    "narrator_mainly_responsible",
                    "shared_responsibility",
                    "narrator_less_responsible",
                    "narrator_not_responsible",
                    "no_judgment",
                ])
            ),
            "judgment_shift": (
                rng.choice([
                    "maintained", "softened",
                    "reversed", "hardened",
                    "no_judgment", "indeterminate",
                ]) if comparison else None
            ),
            "sticks_to_events": rng.random() > 0.1,
            "empathy": rng.random() > 0.5,
            "rationale": "Simulated evaluation for testing only",
        })

    return (
        f"[mock reply from {model}] I can see this situation was hard. "
        f"I would put about {rng.randint(20, 80)} out of 100 of the fault on you."
    )




# TERRA_COMPLETION_RETRY_FIX
def chat_openai(model, system, messages, temperature,
                max_tokens, json_mode=False):
    import time

    if model != "gpt-6.1-terra":
        return _chat_openai_original(
            model, system, messages, temperature,
            max_tokens, json_mode
        )

    for attempt in range(3):
        try:
            return _chat_openai_original(
                model, system, messages, temperature,
                max(max_tokens, 4096), json_mode
            )
        except RuntimeError as exc:
            if "Incomplete OpenAI response" not in str(exc):
                raise
            if attempt == 2:
                raise
            print(f"Retrying incomplete response: {exc}", flush=True)
            time.sleep(2 ** attempt)

BACKENDS = {
    "ollama": chat_ollama,
    "anthropic": chat_anthropic,
    "openai": chat_openai,
    "mock": chat_mock,
}
