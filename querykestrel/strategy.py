"""Task-local, bounded failure signals; stores argument hashes, not input content."""

import hashlib
import json


class StrategyTracker:
    def __init__(self, threshold=2, max_signals=2):
        self.threshold = max(2, min(int(threshold), 4))
        self.max_signals = max_signals
        self.events = []
        self.signaled = set()

    def record(self, tool, args, requirement, error_category, evidence_fingerprint):
        normalized = json.dumps(
            args, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
        )
        signature = hashlib.sha256((tool + "\0" + normalized).encode()).hexdigest()
        item = {
            "tool": tool,
            "signature": signature,
            "requirement": str(requirement or ""),
            "error": error_category,
            "evidence": evidence_fingerprint,
        }
        self.events.append(item)
        matches = [
            e
            for e in self.events
            if e["tool"] == tool
            and e["signature"] == signature
            and e["requirement"] == item["requirement"]
        ]
        reason = None
        if error_category and sum(e["error"] == error_category for e in matches) >= self.threshold:
            reason = "repeated_identical_failure"
        elif (
            error_category == "UNSUPPORTED_OPERATION"
            and sum(
                e["tool"] == tool
                and e["requirement"] == item["requirement"]
                and e["error"] == error_category
                for e in self.events
            )
            >= self.threshold
        ):
            reason = "repeated_unsupported_operation"
        elif (
            evidence_fingerprint
            and sum(e["evidence"] == evidence_fingerprint and not e["error"] for e in matches)
            >= self.threshold
        ):
            reason = "repeated_no_new_evidence"
        if not reason or len(self.signaled) >= self.max_signals or signature in self.signaled:
            return None
        self.signaled.add(signature)
        recovery = (
            "Consider staging the authorized input and using sandboxed Python if this calculation needs a more general operation."
            if tool in ("analyze_spreadsheet", "calculator")
            else "Consider a different legitimate source or a targeted alternative operation."
        )
        return {
            "reason": reason,
            "tool": tool,
            "signature": signature,
            "requirement": item["requirement"],
            "recovery": recovery,
        }
