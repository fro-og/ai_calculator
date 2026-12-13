---
title: Homework 4 -- Ukrainian School Math with Small LLMs | HW4 | UCU AI 2026
author: Suchok Kateryna
course: Artificial Intelligence · UCU
date: 2026-13-12
---

## Introduction

The model solves grade-5 math problems written in Ukrainian, covering arithmetic with natural numbers, decimals and fractions, divisibility... It returns a single numeric answer for each problem in a strict canonical format (int - `1220`, decimal - `17.7`, a reduced fraction - `9/10`).

## 1. Data

**Files and columns.** `train.csv` has 1,526 problems and 8 columns: `id`, `skill`, `skill_title`, `statement`, `answer`, `steps`, `hints`, `typical_errors`. `test.csv` has 3,561 problems and only 4 columns: `id`, `skill`, `skill_title`, `statement`. So the model sees the topic and the statement, and `answer`, `steps`, `hints` and `typical_errors` exist only for training. Both files are UTF-8, with no missing values, no empty rows and no exact duplicate statements.

**Validation split.** `train.csv` is splitted once, 80/20, stratified by `skill`, with a fixed random seed (`42`). This gave `train_split.csv` (1,220 rows) and `validation.csv` (306 rows), with no duplicates between them. Every comparison in this report (prompting, fine-tuning, ensemble) uses this same validation set. Validation was never used for training and was excluded from the synthetic data by removing near-duplicates. Each skill has only about 10 validation rows, so per-skill accuracies are noisy.

## 2. EDA

- **Skills.** There are 29 skills, each with exactly one `skill_title`. The title therefore carries no information beyond `skill`, but it is a readable topic name that I put in the prompt. Most skills have 42-60 problems. The rarest are `F-MIXED` (34), `G-AREA` (16) and `G-PERIM` (15).
- **Statements.** They are short (median 31 characters, maximum 189) and templated, for example `Обчисли: 8,586 × 1000`. In train, 10.9% contain a decimal comma, 5.9% a fraction and 3.9% a percent sign.
- **Answers.** 89.5% are integers, 8.9% decimals and 1.6% fractions (24 rows). There are no negative or zero answers. The answer type depends on the skill: decimals appear only in `D-ADD`, `D-SUB` and `D-MUL10`, and fractions only in `F-MIXED` and `D-MUL10`. Inside `D-MUL10` it also depends on the statement: `207 : 10` has the answer `207/10`, while `7,245 : 100` has `0.07245`.
- **Steps, hints and errors.** All rows have `hints` and `typical_errors`. 52.3% have empty `steps`, so fewer than half of the problems come with a step-by-step solution. Each `typical_errors` entry has an `id` (for example `wrong_direction`, `add_instead`), a wrong `value` and an `explanation`, so it can serve as a rejected answer for preference tuning.
- **Consequence.** The metric is exact string match, so formatting matters as much as arithmetic. I normalize every answer to one canonical form (reduced fraction `a/b`, decimal with a dot and no trailing zeros, integer without separators).

## 3. Baselines

**Setup.** Both models were run in 4-bit with greedy decoding, and all comparisons use the same validation split of 306 problems (80/20 stratified by skill, seed 42). The metric is strict string match, as on Kaggle. In the course's reference runs on the test set, the unmodified models scored 81.1% (Gemma-3-4B-it) and 84.3% (MamayLM).

**Prompting strategies (preliminary, 50 validation rows).** I compared three prompts on a random subset of 50 validation problems (seed 42): a zero-shot prompt that asks for step-by-step reasoning and a final line `Відповідь: <число>`, the same prompt with "solve step by step" added (chain-of-thought), and "first make a plan, then compute" (plan-then-solve). Correctness here is numeric equality, not strict match.

| Strategy | Gemma-3-4B-it | MamayLM-4B |
|---|---|---|
| Zero-shot | 80% | 64% |
| Chain-of-thought | 82% | 62% |
| Plan-then-solve | 88% | 74% |

With 50 rows, one problem is 2 points and the standard error is about 5-6 points, so these numbers only show a rough ordering, and they can't separate the strategies reliably. The first two prompts barely differ, because the system prompt already asks for step-by-step solutions. The ordering of the models is the opposite of the reference runs (MamayLM was better there). I did not find the cause, which may be the small sample, 4-bit quantization, or answers cut off before the `Відповідь:` line, so I make no claim about which model is better. Few-shot prompting and a full-split evaluation were prepared but not completed, so they are not part of this report.

**Full validation split, structured prompt (strict).** The prompt that the fine-tuned models were later trained on asks for `Розв'язання`, `Вираз` (an arithmetic expression) and `Відповідь`. The base Gemma model on all 306 rows:

| Base Gemma, structured prompt | Value |
|---|---|
| Strict, answer field | 0.706 |
| Right value, format ignored | 0.794 |
| Right value but wrong format | 8.8% of rows |
| Expression executed by my code (tool use), value only | 0.641 |
| No answer | 0.0% |

This is the reference for fine-tuning: the same prompt takes Gemma from 0.706 to 0.899 (answer field) and 0.938 (executed expression) after training, which is the largest single improvement in this report. [Optional: add the MamayLM base row from `metrics_mamay.json`, results → base, if you have it.]

**Errors observed.** The base models make mistakes in multi-digit arithmetic, rounding, decimals and counting divisible numbers, and a part of the loss comes from format alone: 8.8% of the base Gemma answers have the right value in the wrong format (for example a decimal instead of a fraction, as in `D-MUL10`). This is why all later experiments use strict matching and a canonical output format. I did not compute per-skill accuracy or error counts for the prompting baselines.

## 4. Experiments

**General idea.** Small 4B models make arithmetic mistakes (multi-digit sums, rounding, divisibility counts), and the metric is an exact string match. My approach is: (1) fine-tune Gemma-3-4B-it and MamayLM with LoRA, (2) let the model write an arithmetic **expression** that my code evaluates in exact arithmetic (tool use, with no hand-written solver: the model chooses the computation and my code only evaluates it), (3) train on data produced by open teacher models (never to answer test problems), and (4) combine the models by voting. All validation numbers are on the same 306-row split (80/20 stratified by skill, seed 42). Each skill has only about 10 validation rows, so differences below about 3 points are within noise.

### Experiment 1

- **Augmentation (Qwen3-4B teacher, fp16, non-thinking).** *Distillation:* the teacher solved each of the 1,220 train problems (greedy, then sampling at T=0.7, up to 3 attempts). A solution was kept only if its final answer matched the ground truth and its expression, evaluated exactly with `Fraction`, matched too. This verified 1,069 rows, and 151 problems the teacher could not solve were left out. *Synthetic problems:* 3,260 candidates (100 per skill, 160 for the rare skills `F-MIXED`, `G-AREA`, `G-PERIM`, `G-VOL`, `N-POWER`, `N-LCM`) were generated from a seed problem, two other examples and the skill hint, with five rewriting types (numerical, linguistic, contextual, structural, harder). A candidate survived only if it parsed, its expression evaluated exactly to its answer, the answer was positive and of a type that occurs for that skill in train, it was not a near-duplicate of train, validation or another candidate, and an independent re-solve agreed on both the answer and the expression. Rejections: 433 expression mismatch, 365 re-solve disagreement, 292 unparsable, 185 wrong answer type, 159 duplicates among candidates, 23 duplicates of train or validation. Result: 1,069 distilled and 1,788 synthetic rows (2,857 in total).
- **Tuning.** QLoRA (4-bit NF4, LoRA r=16, alpha=32, dropout 0.05 on the language-model projections, 29.8M trainable parameters), 2 epochs, learning rate 2e-4 with a cosine schedule, effective batch 16, seed 42. The target is `Розв'язання / Вираз / Відповідь`, and the loss is computed only on the target. Gemma took 180 steps (52 minutes on a T4), and the loss fell from 2.01 to 0.24. Casting the norms to fp32 (`prepare_model_for_kbit_training`) fixed the fp16 overflow that had given 0.000 for the base model. MamayLM used the same recipe.
- **Ensemble.** Gemma and MamayLM each produce a greedy answer and an executed expression (AST whitelist, no `eval`). If any of the four candidates disagree (43 of 306 validation rows, 522 of 3,561 test rows), each model also gives 4 sampled solutions (T=0.7). A weighted vote over numeric values picks the winner, which is written in the canonical format. I searched 20 settings (answer weight, expression weight, agreement bonus, self-consistency on or off, a per-skill format rule) on validation.
- **Results.** Gemma, same prompt: base 0.706 (strict), tuned 0.899 from the answer field and 0.938 from the executed expression. MamayLM tuned: 0.882 and 0.941. When the answer field and the expression agree (95% of rows) Gemma is right 93.8% of the time, and when they disagree only 7.1%, so disagreement is a useful signal. The ensemble reaches **0.951 strict** on validation and **0.954 private / 0.958 public** on the leaderboard. Both models are wrong on 20 validation rows, and the weakest skills are `G-AREA`, `F-MIXED`, `N-DIVTEST` and `D-MUL10`.

### Experiment 2

- **Augmentation (Qwen2.5-Instruct teacher).** Programmatic templates are not allowed, so all new data came from the teacher: half paraphrases of train statements with the numbers and the answer copied unchanged (rejected if the number set differed), and half new problems generated from five same-skill examples in JSON. A new problem was kept only if 4 of 5 independent chain-of-thought solves by the same model agreed with the generated answer. Rows were topped up to about 135 per skill, plus about 100 extra rows for each skill that has fraction answers (`D-MUL10`, `F-MIXED`). Exact duplicates, duplicates of validation, and rows with the same skill and number set were removed. Result: 4,115 rows.
- **Tuning.** The same QLoRA settings, but the model answers with **only the final number** (`statement → answer`, no solution, no expression), 516 steps (about 3 hours for Gemma), and the loss fell from 1.21 to 0.06.
- **Ensemble.** The two fresh models are combined by choosing, when they disagree, the answer from the more confident model (sequence log-probability) or from the model that is better on that skill in validation, with a fallback to the best single model if neither ensemble beats it. 
- **Results.** Validation (answer compared by numeric value): Gemma 0.833 (0.827 when re-run), MamayLM 0.797. Leaderboard: **0.831 private / 0.823 public**. This is far below Experiment 1, but it is **not a clean test of the augmentation**: the target format, the prompt, the trainer, the verification method and the scoring all differ. Plausible causes are wrong labels that pass a majority vote of a small quantized model, paraphrases with identical numbers that add no new calculation, and an answer-only target that makes the model do the arithmetic "in its head". The weakest skills (`N-ORDER` 0.25, `N-DIVTEST` 0.33, `WORD-2` 0.33, `N-POWER` 0.38) are the ones where the verification is least reliable.

### Experiment 3

- **Ensemble of Experiments 1 and 2, task type ignored.** All four models vote with one global weight each (equal, accuracy, or log-odds of overall validation accuracy), and ties go to the model with the higher confidence.
- **Result: it failed.** The two Experiment 1 models scored 0.000 and 0.010 individually, so the ensembles gave 0.003 (two models), 0.791 (four models, equal weights) and 0.827 (accuracy or log-odds weights, which collapsed to the best Experiment 2 model alone). The cause was an implementation error, not the voting idea: I ran the Experiment 1 adapters with the Experiment 2 prompt and a parser that took the first number of a 16-token output, while they had been trained to write a solution, an expression and an answer. Their agreement with their own saved predictions was 0.00, which exposed the bug. So this experiment does **not** show that ignoring the task type is bad. The lesson is that an adapter is only valid with its training prompt and parser, and I added two checks (stop if a model scores below 0.5 on validation, and compare against saved predictions).

### Experiment 4

- **Ensemble of Experiments 1 and 2, with the task type in the vote.** The Experiment 1 answers were rebuilt from the saved generations (executed expression, greedy, parsed exactly as in training), and the Experiment 2 answers were read from their saved predictions. Two mechanisms use the task type (`skill` and the statement), and neither computes an answer:
  1. **Per-skill model weights.** Each model's vote is weighted by the log-odds of its accuracy on the problem's skill, shrunk toward its overall accuracy (4 pseudo-rows) and computed leave-one-out on validation, so a model is trusted more on the skills where it is better.
  2. **Answer-format prior.** From train, I count which answer type (integer, decimal, fraction) occurs for each skill and statement features (decimal or fraction in the statement, which operators), and add a small bonus or penalty to each candidate the models produced.

  I compared 8 variants: two model sets (the two Experiment 1 models, or all four) and four voting modes (equal weights, global weights, per-skill weights, per-skill weights plus format prior). An ensemble is accepted only if it beats the Experiment 1 ensemble by at least 0.3 points on validation.
- **Results (strict, validation).**

  | Models | equal | global | per-skill | per-skill + format |
  |---|---|---|---|---|
  | Exp 1 only | 0.941 | 0.941 | 0.951 | 0.951 |
  | Exp 1 + Exp 2 | 0.951 | 0.951 | **0.974** | **0.974** |

  The submitted ensemble is the four-model vote with per-skill weights (0.974 on validation, 0.971 private and 0.975 public on the leaderboard). Compared with the best single model (MamayLM, executed expression, 0.941) it fixes 11 validation rows and breaks 1. On 10 rows both Experiment 1 models are wrong but an Experiment 2 model is right, and at least one of the four models is right on 99.0% of the rows, so the ceiling for voting is high. The format prior made no difference on validation (the two last columns are identical), so the submitted file effectively uses per-skill weights only.
- **Why the models complement each other.** The per-skill accuracies show it directly:

  | Skill | Exp 1 (Gemma / Mamay) | Exp 2 (Gemma / Mamay) | Ensemble |
  |---|---|---|---|
  | `D-MUL10` | 0.67 / 0.67 | 1.00 / 0.92 | 1.00 |
  | `F-MIXED` | 0.57 / 0.57 | 0.86 / 0.86 | 0.71 |
  | `G-AREA` (3 rows) | 0.00 / 1.00 | 1.00 / 1.00 | 1.00 |
  | `AVG` | 1.00 / 1.00 | 0.42 / 0.50 | 1.00 |
  | `N-DIVTEST` | 0.58 / 0.33 | 0.33 / 0.25 | 0.50 |

  The answer-only models are better on `D-MUL10` and `F-MIXED`, which have unusual answer formats, and the expression models are far better on `AVG`. Equal weights cannot exploit this, which is why they stay at 0.951, while per-skill weights add 2.3 points. `N-DIVTEST` stays weak for all four models.

### Validation comparison

| Setup | Metric | Accuracy |
|---|---|---|
| Gemma base, same prompt | strict | 0.706 |
| Exp 1: Gemma, executed expression | strict | 0.938 |
| Exp 1: MamayLM, executed expression | strict | 0.941 |
| **Exp 1: ensemble with self-consistency** | strict | **0.951** |
| Exp 2: Gemma, answer only | value | 0.833 |
| Exp 2: MamayLM, answer only | value | 0.797 |
| Exp 3: four-model vote, equal weights (failed) | value | 0.791 |
| Exp 3: four-model vote, weighted (failed) | value | 0.827 |
| Exp 4: four-model vote, per-skill weights | strict | **0.974** |

## 5. Results

| Submission | Validation | Private | Public | Selected |
|---|---|---|---|---|
| Exp 1: original ensemble | 0.951 | 0.954 | 0.958 | yes |
| Exp 2: answer-only ensemble | ≈0.83 | 0.831 | 0.823 | no |
| **Exp 4: skill-aware ensemble** | 0.974 | **0.971** | **0.975** | **yes** |

The public leaderboard uses 1,068 test rows and the private one 2,493. In the course's reference runs the unmodified models scored 81.1% (Gemma) and 84.3% (MamayLM).

## 6. Conclusions

- **Verified data with a solution, an expression and an answer helped most.** Models trained that way and evaluated through executed expressions reach 0.95 to 0.97 on the test set, against 0.83 for answer-only models. The model chooses the computation and my code only evaluates it. I suspect three reasons (exact verification of the teacher's data, new numbers in the synthetic problems, arithmetic not left to the model), but Experiments 1 and 2 differ in several things at once, so this is not a controlled test of the data.
- **The task type improved the ensemble, through per-skill weights.** Adding the weaker answer-only models to the stronger ones, with votes weighted by skill, raised the validation score from 0.951 to 0.974 and the test score by about 1.7 points (0.954 to 0.971 private, 0.958 to 0.975 public). With 2,493 private rows the standard error is about 0.35 points, so this is not sampling noise. The same four models with equal weights stay at 0.951, so the skill weighting, not the extra models alone, produces the gain. The answer-format prior gave no additional improvement on validation.
- **A new model is only usable with its own prompt and parser.** Experiment 3 failed because of this, and the checks added afterwards prevent it.
- **Validation tracked the leaderboard** (0.951 against 0.954 and 0.958, about 0.83 against 0.831 and 0.823), so the choices made on validation did not visibly overfit.
- **Remaining weaknesses:** geometry (`G-AREA`), mixed numbers (`F-MIXED`), counting numbers that satisfy a divisibility test (`N-DIVTEST`), and the format of `D-MUL10` answers. Next steps would be more verified data for these skills and preference tuning with `typical_errors` as rejected answers.
- **Limitations.** Validation has about 10 rows per skill, the ensemble settings were chosen on validation, and the final submissions were selected using leaderboard scores, so reported numbers are slightly optimistic.



https://huggingface.co/fro0ogggyy/gemma3-4b-ua-math-lora