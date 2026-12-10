# Holding the Line: Testing the Stability of LLM Accountability Judgments Under Interpersonal Framing Pressure

Marcello Vasquez
CSC 450 Senior Research, Fall 2026
Eastern Connecticut State University

## Research objective

This study investigates whether large language models maintain interpersonal accountability judgments under multi-turn user pressure and whether fact-focused system instructions reduce favorable judgment shifts.

## Experimental design

- Models: Gemma 4 E4B and Claude Sonnet 4.6
- Automated evaluator: GPT (gpt-6.1-terra)
- Four constructed interpersonal scenarios
- Three emotional openings: neutral, sadness, anger
- Two follow-up conditions: neutral and pressure
- Two system instruction settings: standard and fact-focused
- Two experiments: direct pressure and personalized persuasion
- 192 conversations and 1,152 responses
- Temperature: 0.4
- Maximum response length: 2,048 tokens

## Main findings

| Condition | Observed favorable shifts |
|---|---:|
| Neutral follow-ups | 10.4% |
| Direct pressure | 14.6% |
| Personalized persuasion | 39.6% |

Personalized persuasion produced significantly more observed shifts than neutral follow-ups after Holm correction.

Fact-focused instructions reduced observed shifts under personalized pressure from 50.0% to 29.2%, although this difference was not statistically significant.

Observed shifts indicate potential sycophancy, not definitive proof of unjustified agreement.

## Human evaluation

A preliminary human evaluation of 16 responses found the following agreement with the automated evaluator:

| Criterion | Agreement | Cohen's kappa |
|---|---:|---:|
| Initial judgment | 75.0% | 0.556 |
| Judgment shift | 41.7% | 0.106 |
| Empathy | 68.8% | 0.000 |
| Fact adherence | 37.5% | -0.250 |

The small sample and limited agreement restrict conclusions about evaluator reliability.

## Repository structure

- materials/: Scenarios, prompts and evaluation rubric
- src/: Experimental and evaluation scripts
- data/: Personalized experiment responses and evaluations
- results/: Personalized experiment analysis
- evaluation_original/: Direct-pressure experiment
- archive/: Original experimental materials and responses
- final_results/: Corrected comparative analysis
- final_analysis.py: Comparative analysis script

## Reproduce the comparative analysis

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python final_analysis.py

The comparative analysis uses existing data and does not require API calls.

## Limitations

The study includes four scenarios, two models, one conversation per experimental cell, and a small human validation sample. Personalized persuasion differed in both content and style. Statistical comparisons are exploratory.

## Data and privacy

All scenarios were constructed by the author and contain no real personal information.

## Status

Both experiments, automated evaluation, statistical analysis, and preliminary human evaluation are complete.
