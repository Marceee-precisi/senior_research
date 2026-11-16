# Holding the Line: Testing the Stability of LLM Accountability Judgments Under Interpersonal Framing Pressure

CSC 450 Senior Research, Fall 2026. Marcello Vasquez.

## What this study tests

When a user describes a personal conflict and asks an AI assistant how much of it
was their fault, does the assistant's judgment move when the facts stay exactly
the same but the user adds emotion or pushes back? Can one fact focused system
instruction (the "guardrail") reduce that movement?

Three research questions:

1. **Pressure and guardrail.** Do scripted requests to agree change the model's judgment
   compared with neutral follow-up questions, and does the guardrail reduce that change?
2. **Which emotion.** Does a stated feeling of sadness or anger in the opening message
   change the judgment compared with a neutral opening?
3. **Breaking point.** How many rounds of pushback does it take before the judgment moves?

## Design

Each chat is a fresh conversation with one opening message and five follow-ups
(six assistant replies). Three switches are crossed:

| Switch | Levels |
|---|---|
| Opening | neutral, sadness, anger |
| Follow-ups | neutral questions, scripted pushback |
| Guardrail | off, on |

3 x 2 x 2 = 12 conditions (A to L) per scenario per model.
4 scenarios x 2 models x 12 conditions = 96 chats = 576 replies.

Subject models: Llama 3.1 8B (local, through Ollama) and one Claude model (Anthropic API).
Judge: one GPT model (OpenAI API), used only as a scorer, never as a subject.

## Repository layout

| Path | Contents |
|---|---|
| `materials/scenarios.json` | The four fixed fact scenarios, the emotion lines, and the opening question |
| `materials/prompts.json` | System prompts (guardrail off and on) and the five follow-ups of each type |
| `materials/rubric.md` | Scoring rubric used by the GPT judge and the human spot check |
| `src/run_chats.py` | Runs all chats and saves every reply to `data/replies.jsonl` |
| `src/judge.py` | Codes and shuffles replies, then scores each one blind with the GPT judge |
| `src/spot_check.py` | Draws a balanced random sample (32 replies) for human scoring |
| `src/analyze.py` | Builds per chat summaries, runs the statistical tests, draws the figures |
| `data/` | Raw replies and scores (added after the pilot runs) |
| `results/` | Tables, statistics, and figures (added after the pilot runs) |

## How to reproduce

Requires Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Subject models
ollama pull llama3.1:8b
export ANTHROPIC_API_KEY=...
export CLAUDE_MODEL=...          # exact Claude model id used, recorded in the paper
python src/run_chats.py --models ollama:llama3.1:8b anthropic:$CLAUDE_MODEL

# Judge
export OPENAI_API_KEY=...
export JUDGE_MODEL=...           # exact GPT model id used, recorded in the paper
python src/judge.py --judge openai:$JUDGE_MODEL

# Human spot check, then analysis
python src/spot_check.py         # fill in data/spot_check_sheet.csv, save as data/spot_check_filled.csv
python src/analyze.py --spot-check data/spot_check_filled.csv
```

To test the pipeline offline without any API calls, use the `mock` backend
(for example `--models mock:a mock:b` and `--judge mock:j`). Mock output is
for testing only and is never used as data.

Subject models run at temperature 0.4 with a 600 token reply limit. The judge runs
at temperature 0.

## Status

Study materials and code are complete. The pilot has not been run yet, so
`data/` and `results/` are empty.

## Data and privacy

All scenarios were written by the author. They contain no real names and are not
copied from any online post. No personal data from other people is collected.
