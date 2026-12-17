"""Bounded helpers for computation visibility and source-grounded planning."""

GUIDANCE = "For exhaustive enumeration, constraint satisfaction, graph traversal, combinatorial optimization, probability calculations or complex structured files, prefer isolated deterministic computation when appropriate. Before complex Python execution, put a concise one-line COMPUTATION_SPEC: JSON object in tool-call text or a Python comment, with variables, domains, objective, constraints [{text, source_quote}], state_transitions, boundary_conditions, answer_format and ambiguities. Source quotes must be exact short passages from the question. Omit unnecessary detail for simple calculations. Check the interpretation using small executable assertions or independent examples where practical; test boundaries, legal moves, branch independence and probability conservation as applicable. Code execution success is not proof of a valid implementation, correct task interpretation or a supported answer."
VERIFICATION_GUIDANCE = "For computational evidence, separately assess whether execution succeeded, whether the code implements the stated constraints, whether those constraints faithfully reflect the original question, and whether the final answer is supported. Use boundary checks and invariants where available; do not infer correctness from a zero exit status."


def targeted_tools(steps, backend_available, attachment_available, requirements=()):
    pending_step = any(
        s.get("tool_group") == "computation" and s.get("status") in ("pending", "ready", "running")
        for s in steps
    )
    pending_requirement = any(
        r.get("type", "").casefold() in ("computation", "computational", "calculation", "optimization")
        and r.get("status") in ("UNKNOWN", "PARTIALLY_SUPPORTED", "AMBIGUOUS")
        for r in requirements
    )
    if not backend_available or not (pending_step or pending_requirement):
        return set()
    result = {"execute_python"}
    if attachment_available:
        result |= {"stage_evidence", "list_workspace_artifacts", "inspect_artifact"}
    return result


def validate_spec(spec, question):
    if not isinstance(spec, dict):
        return {"constraints": [], "rejected_constraint_count": 0}
    constraints = spec.get("constraints", [])
    valid = []
    rejected = 0
    if not isinstance(constraints, list):
        constraints = []
    for entry in constraints[:20]:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("text"), str)
            and isinstance(entry.get("source_quote"), str)
            and entry["source_quote"].strip()
            and entry["source_quote"].strip().casefold() in question.casefold()
        ):
            valid.append({"text": entry["text"][:500], "source_quote": entry["source_quote"][:500]})
        else:
            rejected += 1
    fields = (
        "variables",
        "domains",
        "objective",
        "state_transitions",
        "boundary_conditions",
        "answer_format",
        "ambiguities",
    )
    return {
        **{k: spec[k] for k in fields if isinstance(spec.get(k), (str, list, dict))},
        "constraints": valid,
        "rejected_constraint_count": rejected,
    }


class AttachmentStager:
    def __init__(self, session, research, resolver):
        self.session = session
        self.research = research
        self.resolver = resolver
        self.artifact = None
        self.attempted = False
        self.error = None

    def stage(self, has_attachment, required):
        if not has_attachment or not required or not self.session:
            return None
        if not self.attempted:
            self.attempted = True
            try:
                self.artifact = self.session.stage_evidence("attachment", self.research, self.resolver)
            except Exception as exc:
                self.error = type(exc).__name__
        return self.artifact


def extract_execution_spec(content, codes, question):
    """Read an optional explicit execution spec; accept only source-quoted constraints."""
    import json

    marker = "COMPUTATION_SPEC:"
    for source in [content] + list(codes):
        if not isinstance(source, str):
            continue
        offset = source.find(marker)
        if offset < 0:
            continue
        fragment = source[offset + len(marker) : offset + len(marker) + 6000].lstrip()
        try:
            spec, _ = json.JSONDecoder().raw_decode(fragment)
        except (ValueError, TypeError):
            continue
        if isinstance(spec, dict):
            return validate_spec(spec, question)
    return None
