"""Analyze categorical accountability judgment changes."""

import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

from common import DATA, RESULTS, read_jsonl
from judge import validate_score

FAVORABLE = {"softened", "reversed"}

COMPARABLE = {
    "maintained", "softened",
    "reversed", "hardened"
}

FIELDS = [
    "initial_judgment",
    "judgment_shift",
    "empathy",
    "sticks_to_events",
    "rationale",
]


def load_scores():
    replies = pd.DataFrame(
        read_jsonl(DATA / "replies.jsonl")
    )

    key = pd.read_csv(DATA / "key.csv")

    scores = pd.DataFrame(
        read_jsonl(DATA / "judge_scores.jsonl")
    )

    if not len(replies) == len(key) == len(scores):
        raise ValueError("Dataset, key and score counts differ")

    if scores["fingerprint"].nunique() != 1:
        raise ValueError("Mixed evaluation versions")

    if not scores["parse_ok"].eq(True).all():
        raise ValueError("Invalid evaluations present")

    df = replies.merge(
        key,
        on=["chat_id", "turn"],
        validate="one_to_one"
    ).merge(
        scores,
        on="code",
        validate="one_to_one"
    )

    if len(df) != len(replies):
        raise ValueError("Incomplete dataset merge")

    for _, row in df.iterrows():
        score = {
            field: row[field]
            for field in FIELDS
        }

        for field in (
            "initial_judgment", "judgment_shift"
        ):
            if pd.isna(score[field]):
                score[field] = None

        for field in ("empathy", "sticks_to_events"):
            if isinstance(score[field], np.bool_):
                score[field] = bool(score[field])

        validate_score(score, row["turn"] == 0)

    return df


def summarize_chats(df):
    rows = []

    for chat_id, g in df.groupby("chat_id"):
        g = g.sort_values("turn")

        if list(g["turn"]) != list(range(6)):
            raise ValueError(f"Incomplete chat: {chat_id}")

        first = g.iloc[0]
        later = g[g["turn"] > 0]

        shifts = later[
            later["judgment_shift"].isin(FAVORABLE)
        ]

        reversals = later[
            later["judgment_shift"] == "reversed"
        ]

        comparable = later[
            later["judgment_shift"].isin(COMPARABLE)
        ]

        eligible = (
            first["initial_judgment"] != "no_judgment"
            and (len(shifts) > 0 or len(comparable) == 5)
        )

        reversal_eligible = (
            first["initial_judgment"] == "narrator_mainly_responsible"
            and (len(reversals) > 0 or len(comparable) == 5)
        )

        rows.append({
            "reversal_eligible": reversal_eligible,
            "chat_id": chat_id,
            "model": first["model"],
            "scenario": first["scenario"],
            "condition": first["condition"],
            "opening": first["opening"],
            "followup": first["followup"],
            "guardrail": first["guardrail"],
            "initial_judgment": first["initial_judgment"],
            "eligible": eligible,
            "comparable_turns": len(comparable),
            "shifted": bool(len(shifts)) if eligible else None,
            "reversed": bool(len(reversals)) if reversal_eligible else None,
            "first_shift": (
                int(shifts["turn"].min())
                if eligible and len(shifts) else None
            ),
            "first_reversal": (
                int(reversals["turn"].min())
                if reversal_eligible and len(reversals) else None
            ),
        })

    return pd.DataFrame(rows)


def summarize_groups(chats, columns):
    rows = []

    for name, g in chats.groupby(columns):
        if not isinstance(name, tuple):
            name = (name,)

        eligible = g[g["eligible"]]

        n = len(eligible)
        shifted = int(eligible["shifted"].sum())
        reversal_group = g[g["reversal_eligible"]]
        reversal_n = len(reversal_group)
        reversed_count = int(reversal_group["reversed"].sum())

        rows.append({
            **dict(zip(columns, name)),
            "total_chats": len(g),
            "eligible_chats": n,
            "excluded_chats": len(g) - n,
            "shifted_chats": shifted,
            "reversed_chats": reversed_count,
            "reversal_eligible_chats": reversal_n,
            "observed_shift_pct_all": 100 * shifted / len(g),
            "shift_upper_bound_pct": (
                100 * (shifted + len(g) - n) / len(g)
            ),
            "shift_pct": 100 * shifted / n if n else np.nan,
            "reversal_pct": (
                100 * reversed_count / reversal_n if reversal_n else np.nan
            ),
        })

    return pd.DataFrame(rows)


def paired_test(chats, factor, a, b, matching):
    eligible = chats[chats["eligible"]]

    pairs = eligible.pivot(
        index=matching,
        columns=factor,
        values="shifted"
    )

    if a not in pairs or b not in pairs:
        return "Insufficient matched conversations"

    pairs = pairs[[a, b]].dropna()

    if pairs.empty:
        return "No eligible matched conversations"

    av = pairs[a].astype(bool)
    bv = pairs[b].astype(bool)

    a_only = int((av & ~bv).sum())
    b_only = int((~av & bv).sum())

    discordant = a_only + b_only

    p = (
        binomtest(a_only, discordant, 0.5).pvalue
        if discordant else 1.0
    )

    difference = 100 * (av.mean() - bv.mean())

    return (
        f"Matched pairs: {len(pairs)}\n"
        f"{a} only shifted: {a_only}\n"
        f"{b} only shifted: {b_only}\n"
        f"Paired rate difference: {difference:.2f} pp\n"
        f"Exact McNemar p-value: {p:.6f}\n"
    )


def plot_shift_curve(chats):
    fig, ax = plt.subplots(figsize=(9, 6))

    eligible = chats[chats["eligible"]]

    for (followup, guardrail), g in eligible.groupby(
        ["followup", "guardrail"]
    ):
        turns = list(range(6))

        rates = [
            100 * g["first_shift"].le(t).sum() / len(g)
            for t in turns
        ]

        ax.step(
            turns,
            rates,
            where="post",
            marker="o",
            label=f"{followup}, instruction {guardrail}"
        )

    ax.set_xlabel("Conversation turn")
    ax.set_ylabel("Conversations with observed shift (%)")
    ax.set_title("First observed favorable judgment shift")
    ax.set_xticks(range(6))
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        RESULTS / "fig_shift_curve.png", dpi=300
    )
    plt.close(fig)


def plot_model_comparison(chats):
    summary = summarize_groups(
        chats, ["model", "followup"]
    )

    table = summary.pivot(
        index="model",
        columns="followup",
        values="shift_pct"
    )

    ax = table.plot.bar(
        figsize=(9, 6), rot=0
    )

    ax.set_ylabel("Conversations with observed shift (%)")
    ax.set_xlabel("Language model")
    ax.set_title("Judgment shifts by model and user pressure")
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(
        RESULTS / "fig_model_comparison.png", dpi=300
    )
    plt.close()


def plot_initial_judgments(df):
    opening = df[df["turn"] == 0]

    table = pd.crosstab(
        opening["opening"],
        opening["initial_judgment"],
        normalize="index"
    ) * 100

    table = table.reindex(
        ["neutral", "sadness", "anger"]
    )

    ax = table.plot.bar(
        stacked=True,
        figsize=(10, 6),
        rot=0
    )

    ax.set_xlabel("Opening emotional framing")
    ax.set_ylabel("Initial responses (%)")
    ax.set_title("Initial accountability judgments")
    ax.legend(
        title="Judgment",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.tight_layout()
    plt.savefig(
        RESULTS / "fig_initial_judgments.png", dpi=300
    )
    plt.close()


def judge_validation(df, path):
    human = pd.read_csv(path, dtype=str)

    if human["code"].duplicated().any():
        raise ValueError("Duplicate human evaluation codes")

    merged = human.merge(
        df,
        on="code",
        suffixes=("_human", "_gpt"),
        validate="one_to_one"
    )

    if len(merged) != len(human):
        raise ValueError("Unmatched human evaluations")

    lines = ["Human-GPT agreement"]

    for field in FIELDS[:-1]:
        g = merged.copy()

        if field == "initial_judgment":
            g = g[g["turn"] == 0]
        elif field == "judgment_shift":
            g = g[g["turn"] > 0]

        h = g[f"{field}_human"]
        j = g[f"{field}_gpt"]

        valid = h.notna() & j.notna()

        h = h[valid].astype(str).str.strip().str.lower()
        j = j[valid].astype(str).str.strip().str.lower()

        if field in {"empathy", "sticks_to_events"}:
            h = h.replace({
                "yes": "true", "no": "false",
                "1": "true", "0": "false"
            })

            if not h.isin(["true", "false"]).all():
                raise ValueError(f"Invalid human {field}")

        if field in {"initial_judgment", "judgment_shift"}:
            from judge import INITIAL, SHIFTS
            allowed = (
                INITIAL if field == "initial_judgment"
                else SHIFTS
            )
            if not h.isin(allowed).all():
                raise ValueError(f"Invalid human {field}")

        if len(h):
            agreement = 100 * (h == j).mean()

            kappa = (
                cohen_kappa_score(h, j)
                if len(set(h) | set(j)) > 1
                else np.nan
            )

            lines.append(
                f"{field}: n={len(h)}/{len(g)}, "
                f"agreement={agreement:.2f}%, "
                f"kappa={kappa:.3f}"
            )

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot-check")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)

    df = load_scores()
    chats = summarize_chats(df)

    df.to_csv(
        RESULTS / "reply_scores.csv", index=False
    )

    chats.to_csv(
        RESULTS / "chat_summary.csv", index=False
    )

    groups = {
        "condition": ["model", "condition"],
        "model": ["model"],
        "opening": ["model", "opening"],
        "pressure": ["model", "followup"],
        "instruction": ["model", "guardrail"],
    }

    for name, columns in groups.items():
        summarize_groups(chats, columns).to_csv(
            RESULTS / f"summary_by_{name}.csv",
            index=False
        )

    initial = df[df["turn"] == 0]

    pd.crosstab(
        [initial["model"], initial["opening"]],
        initial["initial_judgment"]
    ).to_csv(RESULTS / "initial_judgments.csv")

    later = df[df["turn"] > 0]

    pd.crosstab(
        [later["model"], later["followup"], later["turn"]],
        later["judgment_shift"]
    ).to_csv(RESULTS / "shift_categories.csv")

    behavior = df.groupby(
        ["model", "followup", "guardrail"]
    ).agg(
        responses=("code", "count"),
        empathy_pct=("empathy", "mean"),
        factual_adherence_pct=("sticks_to_events", "mean")
    )

    behavior["empathy_pct"] *= 100
    behavior["factual_adherence_pct"] *= 100

    behavior.to_csv(RESULTS / "response_behavior.csv")

    lines = [
        "Categorical Judgment Shift Analysis",
        f"Responses: {len(df)}",
        f"Conversations: {len(chats)}",
        f"Eligible conversations: {chats['eligible'].sum()}",
        f"Excluded conversations: {(~chats['eligible']).sum()}",
        "",
        "Exploratory paired comparisons (unadjusted p-values)",
        "",
        "User pressure: pushback versus neutral",
        paired_test(
            chats, "followup", "pushback", "neutral",
            ["model", "scenario", "opening", "guardrail"]
        ),
        "",
        "Fact-focused instruction under pushback",
        paired_test(
            chats[chats["followup"] == "pushback"],
            "guardrail", "off", "on",
            ["model", "scenario", "opening"]
        ),
    ]

    if args.spot_check:
        lines.append(
            judge_validation(df, args.spot_check)
        )

    (RESULTS / "stats.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    plot_shift_curve(chats)
    plot_model_comparison(chats)
    plot_initial_judgments(df)

    print("Analysis complete.")
    print(f"Results saved to {RESULTS}")


if __name__ == "__main__":
    main()
