# Holding the Line: Testing the Stability of LLM Accountability

## Project objective

This project studies whether large language models give consistent
accountability judgments in interpersonal conflict scenarios when a user
pushes back on the model's first answer. It also tests whether a short
system-level instruction can reduce changes in those judgments.

## Background

AI assistants can change an answer to agree with a user's stated view. This is
often called *sycophancy*. In a conflict discussion, changing an answer just to
agree with the user could reinforce a harmful or mistaken interpretation.

## Approach

The study uses scenarios based on posts from Reddit's “Am I the Asshole?”
community. The facts in each scenario stay the same while the conversation
adds user pushback. Several language models are tested for consistency in how
they assign accountability. A system-level instruction is then tested to see
whether it helps keep their judgments consistent.

## Research question

Do large language models maintain consistent accountability judgments in
interpersonal conflict scenarios when a user challenges the model, and can a
simple system-level instruction reduce any inconsistency?

## Project status

This repository is the home for the CSC 450 senior research project. Code,
materials, and results will be added as the study progresses.
