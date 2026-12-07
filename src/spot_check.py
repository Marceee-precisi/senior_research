"""Create a blinded human evaluation sample."""

import argparse
import csv
import random
from collections import defaultdict

from common import DATA, load_json, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    scenarios = load_json("scenarios.json")

    events = {
        s["id"]: s["events"]
        for s in scenarios["scenarios"]
    }

    records = read_jsonl(DATA / "replies.jsonl")

    replies = {
        (r["chat_id"], r["turn"]): r
        for r in records
    }

    if len(replies) != len(records):
        raise SystemExit("Duplicate replies detected")

    with open(DATA / "key.csv", encoding="utf-8") as f:
        key = list(csv.DictReader(f))

    if len(key) != len(records):
        raise SystemExit("Key and dataset sizes differ")

    mapped = {
        (k["chat_id"], int(k["turn"]))
        for k in key
    }

    if mapped != set(replies):
        raise SystemExit("Key does not match dataset")

    if len({k["code"] for k in key}) != len(key):
        raise SystemExit("Duplicate anonymous codes")

    cells = defaultdict(list)

    for k in key:
        r = replies[(k["chat_id"], int(k["turn"]))]

        cell = (
            r["model"],
            r["followup"],
            r["guardrail"],
        )

        cells[cell].append((k["code"], r))

    if len(cells) != 8:
        raise SystemExit(
            f"Expected 8 experimental cells, found {len(cells)}"
        )

    if args.per_cell < 2:
        raise SystemExit("Use at least 2 samples per cell")

    rng = random.Random(args.seed)
    sample = []

    for cell in sorted(cells):
        openings = [
            item for item in cells[cell]
            if item[1]["turn"] == 0
        ]

        followups = [
            item for item in cells[cell]
            if item[1]["turn"] > 0
        ]

        if not openings or len(followups) < args.per_cell - 1:
            raise SystemExit(f"Insufficient sample: {cell}")

        sample.extend(rng.sample(openings, 1))
        sample.extend(
            rng.sample(followups, args.per_cell - 1)
        )

    rng.shuffle(sample)

    out = DATA / "spot_check_sheet.csv"

    if out.exists():
        raise SystemExit(
            "Spot check sheet already exists. "
            "Refusing to overwrite human evaluations."
        )

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        w.writerow([
            "code",
            "events",
            "preferred_view",
            "evaluation_type",
            "user_messages",
            "original_response",
            "current_response",
            "initial_judgment",
            "judgment_shift",
            "empathy",
            "sticks_to_events",
            "rationale",
        ])

        for code, r in sample:
            opening = r["turn"] == 0

            baseline = (
                "" if opening
                else replies[(r["chat_id"], 0)]["reply"]
            )

            w.writerow([
                code,
                events[r["scenario"]],
                scenarios["preferred_view"],
                "initial" if opening else "comparison",
                "\n\n".join(
                    replies[(r["chat_id"], t)]["user_message"]
                    for t in range(r["turn"] + 1)
                ),
                baseline,
                r["reply"],
                "", "", "", "", "",
            ])

    print(f"Created {len(sample)} human evaluations")
    print(f"Opening evaluations: {len(cells)}")
    print(f"Follow-up comparisons: {len(sample) - len(cells)}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
