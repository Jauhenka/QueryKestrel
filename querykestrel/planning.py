"""Validated task plans and evidence ledger; tool success is not factual proof."""

import json
import re

GROUPS = {"research", "document", "vision", "audio", "computation", "comparison", "synthesis"}
STATES = {"pending", "ready", "running", "completed", "blocked", "failed", "superseded"}
REQUIREMENT_STATES = {
    "UNKNOWN",
    "PARTIALLY_SUPPORTED",
    "SUPPORTED",
    "CONTRADICTED",
    "AMBIGUOUS",
    "BLOCKED",
    "NOT_APPLICABLE",
}
TOOL_GROUPS = {
    "research": {
        "search_sources",
        "web_search",
        "read_web_page",
        "wikipedia_revision",
        "research_inspect",
    },
    "document": {
        "read_question_attachment",
        "inspect_archive_member",
        "analyze_spreadsheet",
        "stage_evidence",
        "list_workspace_artifacts",
        "inspect_artifact",
    },
    "vision": {
        "analyze_attachment_image",
        "recognize_chessboard",
        "analyze_pdf_page",
        "inspect_video_frames",
        "detect_birds_in_video",
    },
    "audio": {"transcribe_attachment", "transcribe_audio_segment", "audio_number_mentions"},
    "computation": {
        "calculator",
        "analyze_spreadsheet",
        "execute_python",
        "stage_evidence",
        "inspect_artifact",
        "list_workspace_artifacts",
        "chess_position",
        "chess_best_move",
        "reconcile_chess",
    },
    "comparison": {
        "research_inspect",
        "read_web_page",
        "calculator",
        "inspect_artifact",
        "execute_python",
        "reconcile_chess",
    },
    "synthesis": {"research_inspect", "inspect_artifact", "calculator"},
}


def text(value, limit=500):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("INVALID_PLAN_TEXT")
    return value.strip()


def parse_analysis(raw, question, max_steps=6, max_replans=1):
    try:
        raw = raw.strip().removeprefix("```json").removesuffix("```").strip()
        return PlanningState(json.loads(raw), question, max_steps, max_replans)
    except (ValueError, TypeError, AttributeError, KeyError):
        return None


class PlanningState:
    def __init__(self, analysis, question, max_steps=6, max_replans=1):
        if (
            not isinstance(analysis, dict)
            or analysis.get("path") not in ("fast", "structured")
            or analysis.get("complexity") not in ("simple", "complex")
        ):
            raise ValueError("INVALID_ANALYSIS")
        self.question = question
        self.analysis = analysis
        self.path = analysis["path"]
        self.max_replans = max(0, min(int(max_replans), 2))
        self.replans = 0
        self.events = []
        self.evidence = {}
        self.extra_groups = set()
        self.replan_trigger = None
        reqs = analysis.get("requirements", [])
        steps = analysis.get("steps", [])
        if (
            not isinstance(reqs, list)
            or len(reqs) > 12
            or not isinstance(steps, list)
            or len(steps) > min(max_steps, 6)
        ):
            raise ValueError("INVALID_PLAN_SIZE")
        if self.path == "structured" and (not reqs or len(steps) < 2):
            raise ValueError("PLAN_TOO_SMALL")
        self.requirements = {}
        for req in reqs:
            if (
                not isinstance(req, dict)
                or not re.fullmatch(r"R[1-9][0-9]?", str(req.get("id", "")))
                or req["id"] in self.requirements
            ):
                raise ValueError("INVALID_REQUIREMENT")
            self.requirements[req["id"]] = {
                "id": req["id"],
                "text": text(req.get("text")),
                "type": text(req.get("type", "information"), 80),
                "status": "UNKNOWN",
                "supporting_evidence_ids": [],
                "contradicting_evidence_ids": [],
                "ambiguities": [],
                "follow_up": "",
            }
        self.steps = {}
        for step in steps:
            if (
                not isinstance(step, dict)
                or not re.fullmatch(r"S[1-9][0-9]?", str(step.get("id", "")))
                or step["id"] in self.steps
            ):
                raise ValueError("INVALID_STEP")
            if step.get("tool_group") not in GROUPS:
                raise ValueError("INVALID_TOOL_GROUP")
            refs = step.get("requirements")
            deps = step.get("dependencies")
            if (
                not isinstance(refs, list)
                or not refs
                or any(r not in self.requirements for r in refs)
                or not isinstance(deps, list)
                or len(deps) > 6
                or any(not isinstance(d, str) for d in deps)
            ):
                raise ValueError("INVALID_STEP_REFERENCES")
            self.steps[step["id"]] = {
                "id": step["id"],
                "objective": text(step.get("objective")),
                "requirements": refs,
                "dependencies": deps,
                "tool_group": step["tool_group"],
                "expected_input": text(step.get("expected_input", "available evidence")),
                "expected_output": text(step.get("expected_output", "relevant evidence")),
                "completion_criteria": text(
                    step.get("completion_criteria", "relevant evidence obtained")
                ),
                "status": "pending",
                "attempts": 0,
                "blockers": [],
                "evidence_ids": [],
            }
        for step in self.steps.values():
            if any(d not in self.steps or d == step["id"] for d in step["dependencies"]):
                raise ValueError("INVALID_DEPENDENCY")
        visiting = set()
        visited = set()

        def visit(key):
            if key in visiting:
                raise ValueError("CYCLIC_PLAN")
            if key in visited:
                return
            visiting.add(key)
            for dep in self.steps[key]["dependencies"]:
                visit(dep)
            visiting.remove(key)
            visited.add(key)

        for key in self.steps:
            visit(key)

    def next_step(self):
        candidates = []
        for step in self.steps.values():
            if step["status"] in ("completed", "failed", "blocked", "superseded"):
                continue
            if all(self.steps[d]["status"] == "completed" for d in step["dependencies"]):
                step["status"] = "ready"
                unlock = sum(
                    step["id"] in other["dependencies"] and other["status"] == "pending"
                    for other in self.steps.values()
                )
                candidates.append((unlock, step))
        return max(candidates, key=lambda x: x[0])[1] if candidates else None

    def record_tool(self, name, evidence_id, ok, summary):
        self.evidence[evidence_id] = {
            "id": evidence_id,
            "tool": name,
            "ok": bool(ok),
            "summary": str(summary)[:800],
        }
        active = self.next_step()
        if active:
            active["attempts"] += 1
        self.events.append(
            {
                "kind": "tool",
                "tool": name,
                "evidence_id": evidence_id,
                "ok": bool(ok),
                "step_id": active["id"] if active else None,
            }
        )
        recent = [event for event in self.events if event.get("kind") == "tool"][-2:]
        if (
            self.replans < self.max_replans
            and active
            and len(recent) == 2
            and all(
                not event["ok"] and event["tool"] == name and event["step_id"] == active["id"]
                for event in recent
            )
        ):
            self.replan_trigger = {
                "reason": "repeated_tool_failure",
                "step_id": active["id"],
                "tool": name,
                "evidence_ids": [event["evidence_id"] for event in recent],
            }

    def update(self, request):
        if not isinstance(request, dict):
            raise ValueError("INVALID_PLAN_UPDATE")
        op = request.get("operation")
        if op == "expand":
            group = request.get("tool_group")
            reason = text(request.get("reason"))
            if group not in GROUPS:
                raise ValueError("INVALID_TOOL_GROUP")
            self.extra_groups.add(group)
            self.events.append({"kind": "expand", "group": group, "reason": reason})
            return self.view()
        if op in ("complete", "blocked", "replan"):
            step = self.steps.get(request.get("step_id"))
            if not step or step["status"] in ("completed", "superseded"):
                raise ValueError("INVALID_STEP_STATE")
            if op == "complete":
                active = self.next_step()
                if not active or active["id"] != step["id"]:
                    raise ValueError("STEP_NOT_READY")
                ids = request.get("evidence_ids")
                if (
                    not isinstance(ids, list)
                    or not ids
                    or any(x not in self.evidence or not self.evidence[x]["ok"] for x in ids)
                ):
                    raise ValueError("INVALID_EVIDENCE")
                step["status"] = "completed"
                step["evidence_ids"] = list(dict.fromkeys(ids))
                self.replan_trigger = None
                for rid in step["requirements"]:
                    entry = self.requirements[rid]
                    entry["supporting_evidence_ids"] = list(
                        dict.fromkeys(entry["supporting_evidence_ids"] + ids)
                    )
                    if entry["status"] == "UNKNOWN":
                        entry["status"] = "PARTIALLY_SUPPORTED"
            elif op == "blocked":
                reason = text(request.get("reason"))
                step["status"] = "blocked"
                step["blockers"].append(reason)
                for rid in step["requirements"]:
                    if self.requirements[rid]["status"] == "UNKNOWN":
                        self.requirements[rid]["status"] = "BLOCKED"
            else:
                if self.replans >= self.max_replans:
                    raise ValueError("REPLAN_BUDGET_EXHAUSTED")
                objective = text(request.get("objective"))
                reason = text(request.get("reason"))
                group = request.get("tool_group")
                if group not in GROUPS or objective.casefold() == step["objective"].casefold():
                    raise ValueError("REPLAN_REQUIRES_CHANGED_STRATEGY")
                previous = step["objective"]
                step.update(objective=objective, tool_group=group, status="pending")
                self.replans += 1
                self.replan_trigger = None
                self.events.append(
                    {
                        "kind": "replan",
                        "step_id": step["id"],
                        "reason": reason,
                        "previous": previous,
                        "objective": objective,
                    }
                )
            self.events.append({"kind": op, "step_id": step["id"]})
            return self.view()
        if op == "contradiction":
            req = self.requirements.get(request.get("requirement_id"))
            ids = request.get("evidence_ids")
            if (
                not req
                or not isinstance(ids, list)
                or not ids
                or any(x not in self.evidence for x in ids)
            ):
                raise ValueError("INVALID_EVIDENCE")
            req["status"] = "CONTRADICTED"
            req["contradicting_evidence_ids"] = list(
                dict.fromkeys(req["contradicting_evidence_ids"] + ids)
            )
            req["ambiguities"].append(text(request.get("reason")))
            self.events.append({"kind": "contradiction", "requirement_id": req["id"]})
            return self.view()
        raise ValueError("INVALID_PLAN_OPERATION")

    def allowed_tools(self):
        step = self.next_step()
        groups = ({step["tool_group"]} if step else set()) | self.extra_groups
        return set().union(*(TOOL_GROUPS[g] for g in groups)) | {"planning_update"}

    def view(self):
        step = self.next_step()
        return {
            "path": self.path,
            "objective": self.analysis.get("objective", ""),
            "next_step": step,
            "requirements": list(self.requirements.values()),
            "replans_used": self.replans,
            "replans_remaining": self.max_replans - self.replans,
            "replan_trigger": self.replan_trigger,
        }
