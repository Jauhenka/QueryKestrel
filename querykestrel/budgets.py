"""Conservative routing around a task's existing deadline and step budget."""

import time


class ExecutionBudget:
    def __init__(self, total_seconds, reserve_seconds, clock=time.monotonic):
        if total_seconds <= 0 or not 0 < reserve_seconds < total_seconds:
            raise ValueError("Invalid execution budget")
        self.clock = clock
        self.started = clock()
        self.deadline = self.started + total_seconds
        self.reserve = reserve_seconds

    def remaining(self):
        return max(0, self.deadline - self.clock())

    def research_remaining(self):
        return max(0, self.deadline - self.clock() - self.reserve)

    def research_timeout(self, cap=60):
        remaining = self.research_remaining()
        if remaining <= 0:
            raise TimeoutError("Time reserved for finalization")
        return min(cap, remaining)


CHEAP_TOOLS = {"calculator", "audio_number_mentions", "chess_position"}


def allow_tool_call(name, remaining_seconds, reserve_seconds=15):
    return remaining_seconds > 0 and (name in CHEAP_TOOLS or remaining_seconds > reserve_seconds)


def route_after_tools(steps, max_steps, remaining_seconds, has_evidence, reserve_seconds=15):
    if remaining_seconds <= 0:
        return "finalization"
    if remaining_seconds <= reserve_seconds:
        return "synthesis" if has_evidence else "finalization"
    if steps >= max_steps:
        return "synthesis"
    return "execution"
