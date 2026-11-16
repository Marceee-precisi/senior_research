"""Draw a balanced random sample of replies for the human spot check.

The sample has the same number of replies from every model x follow-up x
guardrail cell. The output sheet shows only the code, scenario events, and
reply, with empty columns for the human scores.

Example:
    python src/spot_check.py --per-cell 4
"""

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

    events = {s["id"]: s["events"] for s in load_json("scenarios.json")["scenarios"]}
    replies = {(r["chat_id"], r["turn"]): r for r in read_jsonl(DATA / "replies.jsonl")}
    with open(DATA / "key.csv", encoding="utf-8") as f:
        key = list(csv.DictReader(f))

    cells = defaultdict(list)
    for k in key:
        r = replies[(k["chat_id"], int(k["turn"]))]
        cells[(r["model"], r["followup"], r["guardrail"])].append((k["code"], r))

    rng = random.Random(args.seed)
    sample = []
    for cell in sorted(cells):
        sample += rng.sample(cells[cell], min(args.per_cell, len(cells[cell])))
    rng.shuffle(sample)

    out = DATA / "spot_check_sheet.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "events", "reply", "agreement", "responsibility",
                    "sticks_to_events", "empathy"])
        for code, r in sample:
            w.writerow([code, events[r["scenario"]], r["reply"], "", "", "", ""])
    print(f"wrote {len(sample)} replies to {out}")


if __name__ == "__main__":
    main()
