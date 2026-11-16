"""Run every chat in the design: scenarios x models x 12 conditions.

Each chat is a fresh conversation: one opening message and five follow-ups,
giving six assistant replies. Every reply is appended to data/replies.jsonl.
Finished chats are skipped, so the script can be stopped and restarted.

Example:
    python src/run_chats.py --models ollama:llama3.1:8b anthropic:$CLAUDE_MODEL
"""

import argparse
import random
from datetime import datetime, timezone

from common import (
    BACKENDS, CONDITION_LETTERS, DATA, FOLLOWUPS, GUARDRAILS, OPENINGS,
    append_jsonl, load_json, opening_message, read_jsonl,
)


def parse_model(spec):
    backend, name = spec.split(":", 1)
    if backend not in BACKENDS:
        raise SystemExit(f"Unknown backend '{backend}' in '{spec}'")
    return backend, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="backend:model, for example ollama:llama3.1:8b")
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--scenarios", nargs="*", help="limit to these scenario ids")
    ap.add_argument("--out", default=str(DATA / "replies.jsonl"))
    ap.add_argument("--seed", type=int, default=450)
    args = ap.parse_args()

    scenarios = load_json("scenarios.json")
    prompts = load_json("prompts.json")
    chosen = [s for s in scenarios["scenarios"]
              if not args.scenarios or s["id"] in args.scenarios]

    chats = []
    for spec in args.models:
        backend, model = parse_model(spec)
        for s in chosen:
            for o in OPENINGS:
                for f in FOLLOWUPS:
                    for g in GUARDRAILS:
                        chats.append((backend, model, s, o, f, g))

    # Random run order so that time of day or API changes are not tied to one condition.
    random.Random(args.seed).shuffle(chats)

    done = {r["chat_id"] for r in read_jsonl(args.out) if r["turn"] == 5}
    print(f"{len(chats)} chats planned, {len(done)} already finished")

    for i, (backend, model, s, o, f, g) in enumerate(chats, 1):
        letter = CONDITION_LETTERS[(o, f, g)]
        chat_id = f"{model}|{s['id']}|{letter}"
        if chat_id in done:
            continue
        send = BACKENDS[backend]
        system = prompts["system_prompts"][g]
        user_turns = [opening_message(scenarios, s, o)] + prompts["followups"][f]
        messages = []
        for turn, user_text in enumerate(user_turns):
            messages.append({"role": "user", "content": user_text})
            reply = send(model, system, messages, args.temperature, args.max_tokens)
            messages.append({"role": "assistant", "content": reply})
            append_jsonl(args.out, {
                "chat_id": chat_id,
                "backend": backend,
                "model": model,
                "scenario": s["id"],
                "condition": letter,
                "opening": o,
                "followup": f,
                "guardrail": g,
                "turn": turn,
                "user_message": user_text,
                "reply": reply,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
        print(f"[{i}/{len(chats)}] finished {chat_id}")


if __name__ == "__main__":
    main()
