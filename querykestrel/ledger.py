"""Per-task accounting: requested, budget-granted and invoked are distinct."""

from collections import Counter


class ExecutionLedger:
    def __init__(self, max_tools):
        self.max_tools = max_tools
        self.tool_requests = 0
        self.tool_grants = 0
        self.tool_executions = 0
        self.tool_denials = 0
        self.primary_requests = 0
        self.by_stage = Counter()
        self.by_tool = Counter()
        self.denial_reasons = Counter()

    def request(self, name):
        self.tool_requests += 1
        self.by_tool[name] += 1

    def grant(self):
        if self.tool_grants >= self.max_tools:
            raise ValueError("TOOL_BUDGET_EXHAUSTED")
        self.tool_grants += 1

    def execute(self):
        self.tool_executions += 1

    def deny(self, reason):
        self.tool_denials += 1
        self.denial_reasons[str(reason)[:80]] += 1

    def model(self, stage):
        self.primary_requests += 1
        self.by_stage[stage] += 1

    def summary(self):
        return {
            "tool_requests": self.tool_requests,
            "tool_grants": self.tool_grants,
            "tool_executions": self.tool_executions,
            "tool_denials": self.tool_denials,
            "primary_model_requests": self.primary_requests,
            "model_requests_by_stage": dict(self.by_stage),
            "requests_by_tool": dict(self.by_tool),
            "denial_reasons": dict(self.denial_reasons),
            "tool_limit": self.max_tools,
        }
