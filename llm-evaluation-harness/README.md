# LLM Evaluation Harness

A from-scratch evaluation harness for benchmarking large language models, built in
Python using HuggingFace Transformers on a T4 GPU in Google Colab.

## Model Evaluated

- **Model:** google/flan-t5-base
- **Parameters:** 247,577,856
- **Hardware:** NVIDIA T4 GPU (15.8 GB VRAM)

## What This Project Does

This harness evaluates an LLM across multiple question categories using progressively
refined evaluation methodology — from naive exact match scoring to category-aware
prompting with fuzzy matching.

## Key Findings

| Evaluation Run         | Scoring Method | Accuracy |
| ---------------------- | -------------- | -------- |
| Baseline               | Exact match    | 25.0%    |
| Engineered prompts     | Exact match    | 12.5%    |
| Engineered prompts     | Fuzzy match    | 25.0%    |
| Category-aware prompts | Fuzzy match    | 25.0%    |

**Insight 1 — Prompt engineering isn't always additive:** Adding a "single word only"
constraint reduced exact match accuracy from 25% to 12.5%. The harness revealed that
naive constraints caused the model to spell out numbers ("seven" instead of "7"),
which exact match scoring penalizes.

**Insight 2 — Scoring methodology matters as much as prompting:** Introducing fuzzy
matching with number-word normalization recovered the lost accuracy, demonstrating
that evaluation design is as important as model or prompt design.

**Insight 3 — Performance varies by category:**

- Numeric questions: 33.3% accuracy
- Factual questions: 25.0% accuracy
- Scientific notation: 0.0% accuracy

## Results Chart

![Evaluation Results](eval_results_chart.png)

## Project Structure

├── llm_evaluation_harness.ipynb # Full notebook
├── eval_results_flan_t5_base.csv # Raw results data
├── eval_results_chart.png # Visualization
└── README.md

## Tech Stack

- Python 3.12
- HuggingFace Transformers 5.0.0
- PyTorch 2.10.0
- Google Colab (T4 GPU)
- Pandas, Matplotlib
