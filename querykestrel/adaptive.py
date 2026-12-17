"""Task-local resource, candidate and deterministic recovery controls."""

import re
import time
from collections import Counter


class AdaptiveBudget:
    def __init__(self, mode, start, seconds, steps, tools, reserve):
        if (
            mode not in ("fixed", "adaptive")
            or min(seconds, steps, tools, reserve) <= 0
            or reserve >= seconds
        ):
            raise ValueError("INVALID_BUDGET")
        self.mode = mode
        self.start = start
        self.initial_seconds = seconds
        self.initial_steps = steps
        self.initial_tools = tools
        self.deadline = start + seconds
        self.max_steps = steps
        self.max_tools = tools
        self.reserve = reserve
        self.escalated = False
        self.events = []

    @property
    def research_deadline(self):
        return self.deadline - self.reserve

    def escalate(self, issue, operation, viable):
        allowed = (
            self.mode == "adaptive"
            and not self.escalated
            and bool(isinstance(issue, str) and issue.strip())
            and bool(isinstance(operation, str) and operation.strip())
            and viable is True
        )
        self.events.append(
            {
                "decision": "extended" if allowed else "denied",
                "issue": str(issue)[:300],
                "operation": str(operation)[:300],
            }
        )
        if allowed:
            self.deadline += min(180, self.initial_seconds)
            self.max_steps += min(10, self.initial_steps)
            self.max_tools += min(12, self.initial_tools)
            self.escalated = True
        return allowed

    def snapshot(self, now, steps, tools):
        return {
            "mode": self.mode,
            "initial": {
                "seconds": self.initial_seconds,
                "steps": self.initial_steps,
                "tools": self.initial_tools,
            },
            "limits": {
                "seconds": self.deadline - self.start,
                "steps": self.max_steps,
                "tools": self.max_tools,
            },
            "reserve_seconds": self.reserve,
            "escalated": self.escalated,
            "additional_consumed": {
                "seconds": max(0, now - self.start - self.initial_seconds),
                "steps": max(0, steps - self.initial_steps),
                "tools": max(0, tools - self.initial_tools),
            },
            "decisions": self.events,
        }


class CandidateRegistry:
    def __init__(self, question=""):
        from querykestrel.representation import derive_contract

        self.question = question
        self.contract = derive_contract(question)
        self.items = []
        self.events = []

    def add(
        self,
        answer,
        evidence_ids=(),
        computational_ids=(),
        status="unverified",
        requirements=None,
        contradictions=(),
        strategy="execution",
    ):
        from querykestrel.representation import represent
        from querykestrel.selection import equivalent

        if not isinstance(answer, str) or not answer.strip():
            return None
        typed = represent(answer, self.contract, evidence_ids)
        group = next(
            (
                x["semantic_group"]
                for x in self.items
                if equivalent(x["representation"]["rendered_answer"], typed["rendered_answer"])
            ),
            len(self.items),
        )
        item = {
            "answer": answer.strip(),
            "representation": typed,
            "semantic_group": group,
            "contract": dict(self.contract),
            "evidence_ids": list(evidence_ids),
            "computational_ids": list(computational_ids),
            "requirements": requirements or {},
            "verification_findings": None,
            "status": status,
            "contradictions": list(contradictions),
            "created_at": time.time(),
            "creation_order": len(self.items),
            "strategy": strategy,
        }
        self.items.append(item)
        self.events.append(
            {
                "event": "candidate_created",
                "index": len(self.items) - 1,
                "semantic_group": group,
                "strategy": strategy,
                "status": status,
            }
        )
        return item

    def update(self, answer, status, contradictions=(), findings=None):
        for index in range(len(self.items) - 1, -1, -1):
            item = self.items[index]
            if item["answer"] == answer:
                item.update(
                    status=status, contradictions=list(contradictions), verification_findings=findings
                )
                self.events.append({"event": "candidate_verified", "index": index, "status": status})
                return

    def select(self):
        valid = [
            (i, x)
            for i, x in enumerate(self.items)
            if x["status"] not in ("CONTRADICTED", "FORMAT_ERROR") and not x["contradictions"]
        ]
        if not valid:
            return None
        # Retain the first noncontradicted candidate while disagreements remain unresolved.
        index, item = valid[0]
        self.events.append(
            {
                "event": "candidate_selected",
                "index": index,
                "reason": "first_noncontradicted_pending_adjudication",
            }
        )
        return item


def answer_contract(question):
    q = str(question)
    contract = {
        "type": "unknown",
        "item_count": None,
        "units": None,
        "temporal_scope": None,
        "exclusions": [],
        "textual_representation": None,
    }
    if re.search(r"\b(?:only (?:the|an?) |return (?:only )?(?:the |an? )?)integer\b", q, re.I):
        contract["type"] = "integer"
    elif re.search(r"\b(?:only (?:the|a) |return (?:only )?(?:the |a )?)number\b", q, re.I):
        contract["type"] = "number"
    if re.search(r"comma[ -](?:separated|delimited)", q, re.I):
        contract["textual_representation"] = "comma_separated"
    dates = re.findall(r"\b(?:19|20)\d{2}\b", q)
    if dates:
        contract["temporal_scope"] = dates[:4]
    return contract


def validate_contract(contract, answer):
    text = str(answer).strip()
    kind = contract.get("type")
    if kind == "integer":
        return {
            "status": "match" if re.fullmatch(r"[+-]?\d+", text) else "mismatch",
            "reason": "integer_format",
        }
    if kind == "number":
        return {
            "status": "match" if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text) else "mismatch",
            "reason": "number_format",
        }
    return {"status": "unknown", "reason": "semantic_or_unspecified_requirement"}


class RecoveryTracker:
    def __init__(self):
        self.failures = Counter()
        self.signaled = set()
        self.events = []

    def record(self, tool, signature, outcome):
        if tool not in ("web_search", "search_sources", "read_web_page") or outcome not in (
            "empty",
            "unavailable",
            "failure",
            "budget_exhausted",
            "duplicate",
        ):
            return None
        self.failures[tool] += 1
        if self.failures[tool] < 2 or tool in self.signaled:
            return None
        self.signaled.add(tool)
        event = {
            "reason": "repeated_no_progress",
            "tool": tool,
            "recovery": "Use a different eligible source category or a targeted inspection; avoid repeating the same failed query.",
        }
        self.events.append(event)
        return event


def specialized_research_visible(question, steps, requirements):
    from querykestrel.sources import route_category

    if any(
        x.get("tool_group") == "research" and x.get("status") in ("pending", "ready", "running")
        for x in steps
    ):
        return True
    unresolved = any(
        x.get("status") in ("UNKNOWN", "PARTIALLY_SUPPORTED", "AMBIGUOUS", "CONTRADICTED")
        for x in requirements
    )
    return bool(unresolved and route_category(question) != "web")


class PlanningUpdateGuard:
    def __init__(self):
        self.successful = set()
        self.denials = 0

    def _key(self, request):
        import json

        return json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def seen(self, request):
        return self._key(request) in self.successful

    def record(self, request):
        self.successful.add(self._key(request))
