"""
prompt_refinement.py
======================
Source code for: Multi-Agent AI Hub - Prompt Refinement Module

Project description (matches submitted abstract):
    "Refine input prompts to effectively guide generative AI models in
    producing desired outputs."

This script implements the core algorithm behind the Prompt Refinement
Module and the Intelligent Task Allocation Module described in the
Multi-Agent AI Hub project abstract. It takes a raw, often vague user
prompt and:

    1. Cleans and normalizes the text
    2. Classifies the likely task type (research, summarization, planning,
       data analysis, visualization, code generation, etc.)
    3. Expands the prompt into a structured, context-rich version using a
       task-specific template
    4. Routes (allocates) the refined prompt to the most suitable
       specialized agent

This is a rule-based / keyword-scoring reference implementation. It is
designed to be lightweight, dependency-free, and easy to extend with a
real LLM call (see `call_llm_agent()` for where that would plug in).

Usage:
    python prompt_refinement.py
    python prompt_refinement.py --csv dataset/sample_prompts.csv
    python prompt_refinement.py --prompt "make a report on sales"
"""

import argparse
import csv
import json
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1. Task taxonomy: keywords mapped to agent specializations
# ---------------------------------------------------------------------------

AGENT_KEYWORDS: Dict[str, List[str]] = {
    "research_agent": ["research", "investigate", "find information", "look up", "study"],
    "summarization_agent": ["summarize", "summarise", "tl;dr", "shorten", "condense", "summary"],
    "planning_agent": ["plan", "schedule", "itinerary", "organize", "roadmap", "timeline"],
    "data_analysis_agent": ["analyze", "analyse", "data", "report on", "statistics", "trends", "sales"],
    "visualization_agent": ["chart", "graph", "plot", "visualize", "visualise", "dashboard"],
    "code_agent": ["code", "script", "function", "debug", "fix my", "program", "python", "algorithm"],
    "creative_writing_agent": ["write about", "essay", "story", "poem", "blog", "article"],
    "translation_agent": ["translate", "translation", "convert language"],
    "comparison_agent": ["compare", "comparison", "versus", " vs "],
    "brainstorming_agent": ["ideas", "brainstorm", "suggest", "options"],
    "explanation_agent": ["explain", "what is", "how does", "define"],
}

# Structured prompt templates per agent type. {prompt} is replaced with the
# cleaned raw input.
PROMPT_TEMPLATES: Dict[str, str] = {
    "research_agent": (
        "Task: Research.\n"
        "Objective: Gather accurate, up-to-date, well-sourced information about: {prompt}.\n"
        "Requirements: Cite sources where possible, distinguish fact from opinion, "
        "and organize findings under clear headings."
    ),
    "summarization_agent": (
        "Task: Summarization.\n"
        "Objective: Produce a concise summary of the following content: {prompt}.\n"
        "Requirements: Preserve key facts, remove redundancy, target 3-5 sentences "
        "unless otherwise specified."
    ),
    "planning_agent": (
        "Task: Planning.\n"
        "Objective: Create a structured, step-by-step plan for: {prompt}.\n"
        "Requirements: Include milestones, estimated timeframes, and dependencies "
        "between steps."
    ),
    "data_analysis_agent": (
        "Task: Data Analysis.\n"
        "Objective: Analyze the data/topic related to: {prompt}.\n"
        "Requirements: Identify key trends, outliers, and actionable insights; "
        "state assumptions explicitly."
    ),
    "visualization_agent": (
        "Task: Visualization.\n"
        "Objective: Design a clear visual representation for: {prompt}.\n"
        "Requirements: Choose an appropriate chart type, label axes/legends, "
        "and highlight the single most important insight."
    ),
    "code_agent": (
        "Task: Code Generation/Debugging.\n"
        "Objective: Produce working, well-commented code for: {prompt}.\n"
        "Requirements: Specify language/framework if known, include example "
        "usage, and note edge cases handled."
    ),
    "creative_writing_agent": (
        "Task: Creative Writing.\n"
        "Objective: Write engaging content about: {prompt}.\n"
        "Requirements: Specify tone, target audience, and approximate length."
    ),
    "translation_agent": (
        "Task: Translation.\n"
        "Objective: Translate the following content: {prompt}.\n"
        "Requirements: Preserve meaning and tone; specify source and target language."
    ),
    "comparison_agent": (
        "Task: Comparison.\n"
        "Objective: Compare the items/options in: {prompt}.\n"
        "Requirements: Use a consistent set of criteria and present results "
        "in a structured table."
    ),
    "brainstorming_agent": (
        "Task: Brainstorming.\n"
        "Objective: Generate diverse, creative ideas for: {prompt}.\n"
        "Requirements: Provide at least 5 distinct ideas with a one-line "
        "rationale for each."
    ),
    "explanation_agent": (
        "Task: Explanation.\n"
        "Objective: Explain clearly: {prompt}.\n"
        "Requirements: Use simple language first, then add technical depth; "
        "include an example or analogy."
    ),
    "general_agent": (
        "Task: General.\n"
        "Objective: Address the following request as clearly as possible: {prompt}.\n"
        "Requirements: Ask a clarifying question only if the request is "
        "genuinely ambiguous; otherwise proceed with the most reasonable "
        "interpretation."
    ),
}


@dataclass
class RefinedPrompt:
    raw_prompt: str
    cleaned_prompt: str
    assigned_agent: str
    confidence: float
    refined_prompt: str


# ---------------------------------------------------------------------------
# 2. Cleaning / normalization
# ---------------------------------------------------------------------------

def clean_text(raw: str) -> str:
    """Lowercase, strip extra whitespace/punctuation noise from a raw prompt."""
    text = raw.strip()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" .!?")
    return text


# ---------------------------------------------------------------------------
# 3. Task classification (Intelligent Task Allocation Module)
# ---------------------------------------------------------------------------

def classify_task(cleaned_prompt: str) -> Tuple[str, float]:
    """
    Score the cleaned prompt against each agent's keyword list and return
    the best-matching agent plus a simple confidence score (0-1).
    """
    text = f" {cleaned_prompt.lower()} "
    scores: Dict[str, int] = {agent: 0 for agent in AGENT_KEYWORDS}

    for agent, keywords in AGENT_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                # Longer keyword matches count more (more specific signal)
                scores[agent] += len(kw.split())

    best_agent = max(scores, key=scores.get)
    best_score = scores[best_agent]
    total_signal = sum(scores.values()) or 1

    if best_score == 0:
        return "general_agent", 0.0

    confidence = round(best_score / total_signal, 2)
    return best_agent, confidence


# ---------------------------------------------------------------------------
# 4. Prompt refinement (Prompt Refinement Module)
# ---------------------------------------------------------------------------

def refine_prompt(raw_prompt: str) -> RefinedPrompt:
    cleaned = clean_text(raw_prompt)
    agent, confidence = classify_task(cleaned)
    template = PROMPT_TEMPLATES.get(agent, PROMPT_TEMPLATES["general_agent"])
    refined = template.format(prompt=cleaned)

    return RefinedPrompt(
        raw_prompt=raw_prompt,
        cleaned_prompt=cleaned,
        assigned_agent=agent,
        confidence=confidence,
        refined_prompt=refined,
    )


# ---------------------------------------------------------------------------
# 5. (Optional) Hook for a real generative model call
# ---------------------------------------------------------------------------

def call_llm_agent(refined: RefinedPrompt) -> str:
    """
    Placeholder showing where the refined prompt would be sent to a real
    generative model / specialized agent. Replace this with an actual API
    call (e.g. the Anthropic Messages API) in production.
    """
    return (
        f"[SIMULATED OUTPUT from {refined.assigned_agent}] "
        f"Would process refined prompt:\n{refined.refined_prompt}"
    )


# ---------------------------------------------------------------------------
# 6. CLI entry point
# ---------------------------------------------------------------------------

def run_on_csv(path: str) -> List[Dict]:
    results = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            refined = refine_prompt(row["raw_prompt"])
            results.append(asdict(refined))
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Agent AI Hub - Prompt Refinement Module"
    )
    parser.add_argument("--prompt", type=str, help="A single raw prompt to refine")
    parser.add_argument("--csv", type=str, help="Path to a CSV with a 'raw_prompt' column")
    args = parser.parse_args()

    if args.prompt:
        result = refine_prompt(args.prompt)
        print(json.dumps(asdict(result), indent=2))
        print("\n--- Simulated downstream agent output ---")
        print(call_llm_agent(result))

    elif args.csv:
        results = run_on_csv(args.csv)
        print(json.dumps(results, indent=2))

    else:
        # Default demo using the sample dataset's examples inline
        demo_prompts = [
            "write about dogs",
            "fix my code",
            "make a report on sales",
            "plan a trip",
            "explain what is ai",
        ]
        for p in demo_prompts:
            result = refine_prompt(p)
            print("=" * 70)
            print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
