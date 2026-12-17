"""In-memory, task-scoped evidence with exact and near-duplicate detection."""

import hashlib
from datetime import datetime, timezone


class EvidenceStore:
    def __init__(self, max_items=100, max_chars=200000):
        self.items = []
        self.duplicates = 0
        self.max_items = max_items
        self.max_chars = max_chars

    def add(self, url, text, method, **metadata):
        text = str(text)[: self.max_chars]
        normalized = " ".join(text.split()).casefold()
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for prior in self.items:
            old = prior["_normalized"]
            truncated = "output_truncated" in metadata.get(
                "limitations", []
            ) or "output_truncated" in prior.get("limitations", [])
            same_full_source = bool(
                metadata.get("source_content_hash")
                and metadata.get("source_content_hash") == prior.get("source_content_hash")
            )
            if (truncated and same_full_source) or (
                not truncated
                and (digest == prior["content_hash"] or (len(normalized) > 50 and normalized == old))
            ):
                self.duplicates += 1
                return self._public(prior)
        if len(self.items) >= self.max_items:
            raise ValueError("EVIDENCE_LIMIT")
        item = {
            "id": f"R{len(self.items) + 1}",
            "url": str(url),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "publication_date": metadata.get("publication_date"),
            "method": method,
            "text": text,
            "source_location": metadata.get("source_location"),
            "content_hash": digest,
            "source_content_hash": metadata.get("source_content_hash"),
            "claim": metadata.get("claim"),
            "limitations": metadata.get("limitations", []),
            "contamination_status": metadata.get("contamination_status", "unchecked"),
            "structured": metadata.get("structured", {}),
            "_normalized": normalized,
        }
        self.items.append(item)
        return self._public(item)

    def _public(self, item):
        return {k: v for k, v in item.items() if k != "_normalized"}

    def get(self, evidence_id):
        return next((self._public(x) for x in self.items if x["id"] == evidence_id), None)

    def search(self, term):
        return [self._public(x) for x in self.items if str(term).casefold() in x["_normalized"]]

    def groups(self):
        result = {}
        for item in self.items:
            result.setdefault(item["url"], []).append(item["id"])
        return result
