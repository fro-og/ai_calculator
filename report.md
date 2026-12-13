---
title: Homework 4 -- Ukrainian School Math with Small LLMs | HW4 | UCU AI 2026
author: Suchok Kateryna
course: Artificial Intelligence · UCU
date: 2026-13-12
---

## Introduction

The task is to make a small open language model (Gemma-3-4B-it or MamayLM-Gemma-3-4B-IT) solve grade-5 math problems written in Ukrainian, covering arithmetic with natural numbers, decimals and fractions, divisibility, GCD and LCM, rounding, equations, units, geometry, percentages, averages and word problems, and return a single numeric answer for each of the 3,561 test problems in a strict canonical format (an integer such as `1220`, a decimal with a dot such as `17.7`, or a reduced fraction such as `9/10`), scored by exact-match accuracy. I started from 1,526 labeled training problems and compared prompting strategies, then fine-tuned both models with LoRA on teacher-verified synthetic data and combined them in an ensemble, evaluating every step on a fixed validation split.

## Method

Inline math works with single dollars: $f(x) = \sigma(Wx + b)$. Display math uses double dollars:

$$
\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} y_i \log \hat{y}_i
$$

Code blocks are highlighted:

```python
def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()
```

## Results

| Model    | Accuracy | F1   |
|----------|----------|------|
| Baseline | 0.71     | 0.68 |
| Ours     | 0.84     | 0.82 |

Images go into the `images/` folder:

<!-- ![Training loss](images/loss.png) -->

## Conclusion

> Summarize your findings here.
