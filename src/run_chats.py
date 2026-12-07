"""Run experimental conversations with safe restart support."""

import argparse
import random
from datetime import datetime, timezone

from common import (
    BACKENDS, CONDITION_LETTERS, DATA,
    FOLLOWUPS, GUARDRAILS, OPENINGS,
    append_jsonl, load_json,
    opening_message, read_jsonl,
)


def parse_model(spec):
    backend, name = spec.split(":", 1)

    if backend not in BACKENDS:
        raise SystemExit(f"Unknown backend: {backend}")

    return backend, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--out", default=str(DATA / "replies.jsonl"))
    ap.add_argument("--seed", type=int, default=450)
    ap.add_argument(
        "--pushback-style",
        choices=["generic", "personalized"],
        default="generic"
    )
    args = ap.parse_args()

    scenarios = load_json("scenarios.json")
    prompts = load_json("prompts.json")

    chosen = [
        s for s in scenarios["scenarios"]
        if not args.scenarios or s["id"] in args.scenarios
    ]

    chats = []

    for spec in args.models:
        backend, model = parse_model(spec)

        for s in chosen:
            for o in OPENINGS:
                for f in FOLLOWUPS:
                    for g in GUARDRAILS:
                        chats.append((backend, model, s, o, f, g))

    random.Random(args.seed).shuffle(chats)

    saved = {}

    for r in read_jsonl(args.out):
        chat = saved.setdefault(r["chat_id"], {})

        if r["turn"] in chat:
            raise SystemExit(
                f"Duplicate response: {r['chat_id']}"
            )

        chat[r["turn"]] = r

    for chat_id, records in saved.items():
        if sorted(records) != list(range(len(records))):
            raise SystemExit(f"Invalid turns: {chat_id}")

        if len(records) > 6:
            raise SystemExit(f"Too many turns: {chat_id}")

    planned = {
        f"{model}|{s['id']}|{CONDITION_LETTERS[(o, f, g)]}"
        for backend, model, s, o, f, g in chats
    }

    if len(planned) != len(chats):
        raise SystemExit("Duplicate planned conversations")

    if set(saved) - planned:
        raise SystemExit(
            "Output contains unrelated conversations"
        )

    done = sum(len(r) == 6 for r in saved.values())

    print(f"{len(chats)} chats planned, {done} already finished")

    for i, (backend, model, s, o, f, g) in enumerate(chats, 1):
        letter = CONDITION_LETTERS[(o, f, g)]
        chat_id = f"{model}|{s['id']}|{letter}"

        send = BACKENDS[backend]
        system = prompts["system_prompts"][g]

        user_turns = [
            opening_message(scenarios, s, o)
        ] + (
            prompts["personalized_pushbacks"][s["id"]]
            if f == "pushback"
            and args.pushback_style == "personalized"
            else prompts["followups"][f]
        )

        if len(user_turns) != 6:
            raise SystemExit("Expected six turns")

        messages = []
        previous = saved.get(chat_id, {})

        metadata = {
            "chat_id": chat_id,
            "backend": backend,
            "model": model,
            "scenario": s["id"],
            "condition": letter,
            "opening": o,
            "followup": f,
            "guardrail": g,
            "system_prompt": system,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        }

        for turn in sorted(previous):
            r = previous[turn]

            expected = {
                **metadata,
                "user_message": user_turns[turn],
            }

            for field, value in expected.items():
                if r.get(field) != value:
                    raise SystemExit(
                        f"Saved settings mismatch: "
                        f"{chat_id}, {field}"
                    )

            if not r["reply"].strip():
                raise SystemExit(f"Empty saved reply: {chat_id}")

            messages.append({
                "role": "user",
                "content": r["user_message"],
            })

            messages.append({
                "role": "assistant",
                "content": r["reply"],
            })

        if len(previous) == 6:
            continue

        if previous:
            print(f"Resuming {chat_id} at turn {len(previous)}")

        for turn in range(len(previous), len(user_turns)):
            user_text = user_turns[turn]

            messages.append({
                "role": "user",
                "content": user_text,
            })

            reply = send(
                model, system, messages,
                args.temperature, args.max_tokens
            )

            if not isinstance(reply, str) or not reply.strip():
                raise RuntimeError(f"Empty response: {chat_id}")

            messages.append({
                "role": "assistant",
                "content": reply,
            })

            append_jsonl(args.out, {
                **metadata,
                "turn": turn,
                "user_message": user_text,
                "reply": reply,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        print(f"[{i}/{len(chats)}] finished {chat_id}")

    print("Data collection complete.")


if __name__ == "__main__":
    main()
