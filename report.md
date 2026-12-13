---
title: Homework 4 -- Ukrainian School Math with Small LLMs | HW4 | UCU AI 2026
author: Suchok Kateryna
course: Artificial Intelligence · UCU
date: 2026-13-12
---

## Introduction

The model is made by using small open language models: Gemma-3-4B-it and MamayLM-Gemma-3-4B-IT - to solve grade-5 math problems written in Ukrainian, covering arithmetic with natural numbers, decimals and fractions, divisibility... It returns a single numeric answer for each of the 3,561 test problems in a strict canonical format (an integer such as `1220`, a decimal with a dot such as `17.7`, or a reduced fraction such as `9/10`), scored by exact-match accuracy. I started from 1,526 labeled training problems and compared prompting strategies, then fine-tuned both models with LoRA on teacher-verified synthetic data and combined them in an ensemble, evaluating every step on a fixed validation split.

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


## 4. Experiments

**General idea.** Small 4B models make arithmetic mistakes (multi-digit sums, rounding, divisibility counts), and the metric is an exact string match. My approach is: (1) fine-tune Gemma-3-4B-it and MamayLM with LoRA on problems with a short solution, an arithmetic **expression** and the final answer, (2) execute the expression the model wrote in exact arithmetic (tool use, with no hand-written solver: the model chooses the computation and my code only evaluates it), (3) train on data produced by an open teacher (Qwen3-4B, used for training data only, never to answer test problems), and (4) combine both models by voting. All numbers below are on the same 306-row validation split (80/20 stratified by skill, seed 42). Each skill has only about 10 validation rows, so differences below about 3 points are within noise (standard error 1.3 points at 95% and 2.2 points at 83%).

### Experiment 1: teacher-verified data and solution + expression fine-tuning

- **Augmentation.** Qwen3-4B (fp16, non-thinking) worked in two stages. *Distillation:* it solved each of the 1,220 train problems (greedy, then sampling at T=0.7, up to 3 attempts), and a solution was kept only if its final answer matched the ground truth and its expression, evaluated exactly with `Fraction`, matched too. This verified 1,069 of 1,220 rows, and the 151 problems the teacher could not solve were left out. *Synthetic problems:* 3,260 candidates (100 per skill, 160 for the rare skills `F-MIXED`, `G-AREA`, `G-PERIM`, `G-VOL`, `N-POWER`, `N-LCM`) were generated from a seed problem, two other examples and the skill hint, with five rewriting types (numerical, linguistic, contextual, structural, harder). A candidate was kept only if it parsed, its expression evaluated exactly to its answer, the answer was positive and of a type that occurs for that skill in train, it was not a near-duplicate of train, validation or another candidate, and an independent greedy re-solve agreed on both the answer and the expression. Rejections: 433 expression mismatch, 365 re-solve disagreement, 292 unparsable expression or answer, 185 wrong answer type, 159 duplicate among candidates, 23 duplicates of train or validation. The result is 1,788 synthetic and 1,069 distilled rows (2,857 in total).
- **Tuning.** QLoRA (4-bit NF4, LoRA r=16, alpha=32, dropout 0.05 on the language-model projections only, 29.8M trainable parameters), 2 epochs, learning rate 2e-4 with a cosine schedule, effective batch 16, seed 42, loss only on the target `Розв'язання / Вираз / Відповідь`. Gemma took 180 steps (52 minutes on a T4) and the loss fell from 2.01 to 0.24. Norms are cast to fp32 (`prepare_model_for_kbit_training`), which fixed the fp16 overflow that gave 0.000 for the base model. MamayLM was trained with the same recipe.
- **Results (strict string match).** Gemma, same prompt: base 0.706, tuned 0.899 when reading the answer field, and 0.938 when executing the expression (0.951 when only the value is compared). MamayLM tuned: 0.882 from the answer field and 0.941 from the executed expression. When the answer field and the expression agree (95% of rows) Gemma is right 93.8% of the time, and when they disagree only 7.1%, so a disagreement is a useful signal for the ensemble. The gap between 0.951 and 0.938 is mostly `D-MUL10`, where the value is right but the format differs (`69/5` against `13.8`). The weakest skills are `G-AREA`, `F-MIXED`, `N-DIVTEST` (counting divisible numbers) and `N-ROUND`. The ensemble built on these models is described in Experiment 4.

### Experiment 2: answer-only data and my first augmentation

- **Augmentation.** Because programmatic templates are not allowed, all new data came from a Qwen2.5-Instruct teacher [confirm the size used], half paraphrases of train statements with the numbers and answer copied unchanged (rejected if the number set differed), half new problems generated from five same-skill examples in JSON. A new problem was kept only if 4 of 5 independent chain-of-thought solves by the same model agreed with the generated answer. Rows were topped up to about 135 per skill, plus about 100 extra rows for each skill that has fraction answers (`D-MUL10`, `F-MIXED`). Exact duplicates, duplicates of validation, and rows with the same skill and number set were removed. The result is 4,115 rows.
- **Tuning.** The same QLoRA settings, but the model answers with **only the final number** (`statement → answer`, no solution and no expression), 516 steps (about 3 hours for Gemma), and the loss fell from 1.21 to 0.06.
- **Results (value comparison, not strict).** Gemma 0.833, MamayLM 0.797. This is far below Experiment 1, but it is **not a clean test of the data**: the target format, the prompt, the trainer, the verification method and the scoring all differed. Plausible causes are wrong labels that pass a majority vote from a small quantized model, paraphrases with identical numbers that add no new calculation, and an answer-only target that forces the arithmetic to be done "in the model's head". The weakest skills (`N-ORDER` 0.25, `N-DIVTEST` 0.33, `WORD-2` 0.33, `N-POWER` 0.38) are exactly the ones the verification handles worst. [TODO: add the score of a plain two-model ensemble of these models if you ran one.]

### Experiment 3: a failed four-model ensemble

I combined the two Experiment 1 models and the two Experiment 2 models with confidence and accuracy-weighted voting. It failed: the Experiment 1 models scored 0.000 and 0.010 individually, so the ensemble was 0.003 (two models), 0.791 (all four, equal weights) and 0.827 (weighted, which simply collapsed to the best Experiment 2 model). The cause was that the adapters were run with the Experiment 2 prompt and a parser that took the first number of a 16-token output, while they had been trained to write a solution, an expression and an answer. The agreement with their own saved predictions was 0.00, which showed the bug. The lesson is that an adapter is only valid with its training prompt and output parser. I added two checks: stop if any single model scores below 0.5, and compare against saved predictions.

### Experiment 4: the best ensemble (two Experiment 1 models, execution plus self-consistency)

For each problem, Gemma and MamayLM each produce a greedy answer and an executed expression (exact `Fraction` arithmetic through an AST whitelist, with no `eval`). If any of these four candidates disagree (43 of 306 validation rows, 522 of 3,561 test rows), each model also gives 4 sampled solutions (T=0.7). A weighted vote over numeric values then picks the winner, which is written in the canonical format. I searched 20 settings (weights for the answer and the expression, an agreement bonus, self-consistency on or off, and a per-skill format rule learned from train) on validation. The best setting reaches **0.951 strict**. Without self-consistency the same models reach 0.938, which is the level of a single model executing its expression (0.938 Gemma, 0.941 MamayLM). Both models are wrong on 20 rows. The weakest skills remain `G-AREA` (3 rows), `F-MIXED` (0.57), `N-DIVTEST` (0.58) and `D-MUL10` (0.67). Since the setting was chosen on validation and the gain over the best single model is about 3 rows, 0.951 is slightly optimistic.

### Validation comparison

| Setup | Metric | Accuracy |
|---|---|---|
| Gemma base, same prompt | strict | 0.706 |
| Exp 2: Gemma, answer-only, augmentation | value | 0.833 |
| Exp 2: MamayLM, answer-only, augmentation | value | 0.797 |
| Exp 1: Gemma, answer field | strict | 0.899 |
| Exp 1: MamayLM, answer field | strict | 0.882 |
| Exp 1: Gemma, executed expression | strict | 0.938 |
| Exp 1: MamayLM, executed expression | strict | 0.941 |
| Exp 3: four-model ensemble (failed) | value | 0.827 |
| **Exp 4: two-model ensemble, execution and self-consistency** | strict | **0.951** |

## Results

| Model    | Accuracy | F1   |
|----------|----------|------|
| Baseline | 0.71     | 0.68 |
| Ours     | 0.84     | 0.82 |

Images go into the `images/` folder:

<!-- ![Training loss](images/loss.png) -->

## Conclusion

> Summarize your findings here.
