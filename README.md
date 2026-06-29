# Multi-Agent AI Hub — Prompt Refinement Module

> Submission Title: **Multi-Agent AI Hub: Intelligent Prompt Refinement and Task Allocation for Collaborative Generative AI**

## Project Description

Refine input prompts to effectively guide generative AI models in producing desired outputs.

This repository contains a reference implementation of the **Prompt Refinement Module** and **Intelligent Task Allocation Module** from the Multi-Agent AI Hub project. Instead of relying on a single monolithic model, raw user prompts are:

1. Cleaned and normalized
2. Classified into a task type (research, summarization, planning, data analysis, visualization, code generation, etc.)
3. Expanded into a structured, context-rich prompt using a task-specific template
4. Routed to the most suitable specialized agent

## Files

| File | Purpose |
|---|---|
| `prompt_refinement.py` | Core algorithm: cleaning, classification, refinement, routing |
| `dataset/sample_prompts.csv` | Sample dataset of raw prompts with task-type labels |
| `Project_Description.pdf` | Project abstract / write-up for submission |

## How to Run

```bash
# Run the built-in demo
python prompt_refinement.py

# Refine a single prompt
python prompt_refinement.py --prompt "make a report on sales"

# Run on the full sample dataset
python prompt_refinement.py --csv dataset/sample_prompts.csv
```

## Example

**Input:** `"make a report on sales"`

**Output:**
```json
{
  "raw_prompt": "make a report on sales",
  "cleaned_prompt": "make a report on sales",
  "assigned_agent": "data_analysis_agent",
  "confidence": 1.0,
  "refined_prompt": "Task: Data Analysis.\nObjective: Analyze the data/topic related to: make a report on sales.\nRequirements: Identify key trends, outliers, and actionable insights; state assumptions explicitly."
}
```

## Extending

To connect this to a real generative model instead of the simulated output, replace the body of `call_llm_agent()` in `prompt_refinement.py` with an actual API call.

## License

MIT
