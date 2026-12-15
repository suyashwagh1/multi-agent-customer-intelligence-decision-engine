from uuid import NAMESPACE_URL, uuid5

POLICY_SCOPE = uuid5(
    NAMESPACE_URL,
    "https://github.com/suyashwagh1/multi-agent-customer-intelligence-decision-engine",
)


def policy_source_id(doc_filename: str) -> str:
    document_id = uuid5(POLICY_SCOPE, doc_filename)
    return f"v1:{POLICY_SCOPE}:{document_id}"
