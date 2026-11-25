"""Part 4: exact-document deduplication with an auditable representative rule."""
import unicodedata


def normalize_text(text):
    """NFC, CRLF/CR -> LF, strip outer whitespace. Preserve case and internal whitespace."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").strip()


def deduplicate(documents):
    """Input: list of {'id': nonempty str, 'text': str, ...} with unique IDs.

    Return (retained_documents, removed_to_retained_id). Preserve the original
    dictionary/text for the lexicographically smallest ID per normalized group;
    sort retained documents by ID. Empty input returns ([], {}). Reject blank
    normalized text, duplicate IDs, or invalid id/text fields with ValueError.
    Do not alter input. Related-but-distinct text must remain distinct.
    """
    seen_ids = set()
    groups = {}
    normalized_records = []
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("each document must be a dictionary")
        identifier, text = document.get("id"), document.get("text")
        if not isinstance(identifier, str) or not identifier or not isinstance(text, str):
            raise ValueError("documents require a nonempty string id and string text")
        if identifier in seen_ids:
            raise ValueError(f"repeated document id: {identifier}")
        seen_ids.add(identifier)
        normalized = normalize_text(text)
        if not normalized:
            raise ValueError("normalized document text must not be blank")
        normalized_records.append((identifier, normalized))
        if normalized not in groups or identifier < groups[normalized]["id"]:
            groups[normalized] = document
    retained = sorted(groups.values(), key=lambda document: document["id"])
    removed = {
        identifier: groups[normalized]["id"]
        for identifier, normalized in sorted(normalized_records)
        if identifier != groups[normalized]["id"]
    }
    return retained, removed
