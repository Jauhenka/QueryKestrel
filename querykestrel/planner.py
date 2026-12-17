"""Compact validated planner input and privacy-safe provider configuration."""

import json

from querykestrel.planning import PlanningState

SCHEMA = (
    'JSON only: {"path":"fast|structured","complexity":"simple|complex",'
    '"answer_format":"short text","requirements":[{"id":"R1","text":"essential rule or evidence","type":"information|computation|format"}],'
    '"steps":[{"id":"S1","objective":"short action","tool_group":"research|document|vision|audio|computation|comparison|synthesis",'
    '"requirements":["R1"],"dependencies":[],"completion_criteria":"short criterion"}]}.'
)
INITIAL = (
    "Identify essential requirements and preserve all task constraints; do not solve the task. "
    "Choose fast for straightforward tasks; otherwise structured with 2-6 concise steps. "
    "Each step refers to requirement IDs and prior dependency IDs. Include computation as a tool group when needed. "
    "Defer detailed equations, transitions and checks until computation. Do not invent facts. "
)
RECOVERY = (
    "Repair the failed plan. Preserve the task rules and format; return a minimal valid plan, not an answer. "
    "Use fast for simple tasks or 2 concise structured steps for complex tasks. "
)


def planning_prompt(question, filename, recovery=False):
    return (
        (RECOVERY if recovery else INITIAL)
        + SCHEMA
        + "\nAttachment: "
        + (filename or "none")
        + "\nQuestion: "
        + question
    )


def parse_compact(raw, finish_reason, question, max_steps=6, max_replans=1):
    if finish_reason == "length":
        return None, "truncated"
    try:
        data = json.loads((raw or "").strip().removeprefix("```json").removesuffix("```").strip())
    except (ValueError, TypeError, AttributeError):
        return None, "invalid_json"
    if not isinstance(data, dict):
        return None, "invalid_plan"
    try:
        return PlanningState(data, question, max_steps, max_replans), "valid"
    except (ValueError, TypeError, KeyError, AttributeError):
        return None, "invalid_plan"


def provider_options(host, thinking_enabled):
    if host == "api.deepseek.com" and thinking_enabled is False:
        return {"extra_body": {"thinking": {"type": "disabled"}}}
    if host == "api.deepseek.com" and thinking_enabled is True:
        return {"extra_body": {"thinking": {"type": "enabled"}}}
    return {}
