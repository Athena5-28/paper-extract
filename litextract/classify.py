"""Deposited-vs-cited LLM classifier (§8, §14, §19).

Regex sets a first-pass :class:`Role` (DEPOSITED_CANDIDATE vs UNKNOWN); this is the
deferred step that *refines* it — deciding whether a paper **deposited** an
accession (it made the structure) or merely **cited** one deposited elsewhere.
It calls Claude (``claude-opus-4-8``) with **forced tool use** so the model must
return a strict JSON classification, batching every accession for a paper into
one call.

**Degrades gracefully**: with no API key — or if the ``anthropic`` SDK is absent,
or any API error occurs — the regex role stands and nothing changes. So this is
fully optional and never blocks an extraction run (network-free by default).
"""

from __future__ import annotations

from .models import Role, StructureEntity

# Forced-tool schema: the model MUST call this and return strict JSON (§19).
_CLASSIFY_TOOL = {
    "name": "classify_accessions",
    "description": (
        "Classify each structural-biology accession by the paper's relationship to it: "
        "'deposited' if THIS paper generated/deposited the structure or sequence (it is a "
        "contribution of the work), 'cited' if the paper only references a structure deposited "
        "by other work, or 'unknown' if the context is insufficient to tell."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "classifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "accession": {"type": "string"},
                        "role": {"type": "string", "enum": ["deposited", "cited", "unknown"]},
                        "confidence": {"type": "number"},
                        # Optional (§2 organism/protein linking): omitted when the
                        # context doesn't state them — NOT in `required`, so the
                        # model never has to invent a value.
                        "organism": {
                            "type": "string",
                            "description": "Source organism as a binomial (e.g. 'Escherichia coli'); omit if the context does not state it.",
                        },
                        "protein": {
                            "type": "string",
                            "description": "Protein/macromolecule name for this accession; omit if the context does not state it.",
                        },
                    },
                    "required": ["accession", "role", "confidence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["classifications"],
        "additionalProperties": False,
    },
}

_SYSTEM = (
    "You are a structural-biology curator. Decide, for each accession, whether the paper "
    "DEPOSITED it (the structure/sequence is an original contribution of this work — language "
    "like 'we deposited', 'coordinates have been deposited', 'reported here') or merely CITED a "
    "structure deposited by other work (used as a reference/template/comparison). Use only the "
    "provided context. Be conservative: if it's genuinely ambiguous, answer 'unknown'. "
    "Additionally, when the context states them, extract the source organism (as a binomial, "
    "e.g. 'Escherichia coli') and the protein/macromolecule name for each accession; omit "
    "either field when the context does not state it — never guess."
)

_LLM_ROLE = {"deposited": Role.DEPOSITED, "cited": Role.CITED, "unknown": Role.UNKNOWN}


def _build_prompt(entities: list[StructureEntity], paper_title: str | None) -> str:
    lines = [f"Paper: {paper_title or '(title unavailable)'}", "", "Accessions to classify:"]
    for e in entities:
        ctx = "; ".join(e.contexts[:3]) if e.contexts else "(no context captured)"
        lines.append(f"- {e.accession} [{e.type.value}] sections={','.join(e.sections) or '?'} :: {ctx[:600]}")
    lines.append("\nClassify every accession above via the classify_accessions tool.")
    return "\n".join(lines)


def _make_client(cfg):
    """Build an Anthropic client from the config key, or return ``None`` to degrade."""
    if not getattr(cfg, "anthropic_api_key", None):
        return None
    try:
        import anthropic  # lazy: optional dependency (§18)
    except Exception:
        return None
    try:
        return anthropic.Anthropic(api_key=cfg.anthropic_api_key)
    except Exception:
        return None


def classify_roles(
    entities: list[StructureEntity], cfg, *, paper_title: str | None = None,
    client=None, max_items: int = 60,
) -> list[StructureEntity]:
    """Refine each entity's ``role`` (deposited vs cited) via Claude (§8, §19).

    Mutates and returns ``entities``. No-op (regex role stands) when there's no API
    key / SDK / a call fails. ``client`` may be injected for testing. Also folds a
    regex↔LLM **agreement** signal into the confidence score (§14): agreement nudges
    confidence up, disagreement down.
    """
    if not entities:
        return entities
    client = client or _make_client(cfg)
    if client is None:
        return entities  # graceful degradation — regex role unchanged

    targets = entities[:max_items]
    try:
        resp = client.messages.create(
            model=getattr(cfg, "llm_model", "claude-opus-4-8"),
            max_tokens=2000,
            system=_SYSTEM,
            messages=[{"role": "user", "content": _build_prompt(targets, paper_title)}],
            tools=[_CLASSIFY_TOOL],
            tool_choice={"type": "tool", "name": "classify_accessions"},
        )
    except Exception:
        return entities  # any API/auth/rate-limit error → keep the regex role

    payload = None
    for block in getattr(resp, "content", []) or []:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", "") == "classify_accessions":
            payload = block.input
            break
    if not isinstance(payload, dict):
        return entities

    verdicts = {
        str(c.get("accession")): c
        for c in payload.get("classifications", [])
        if isinstance(c, dict) and c.get("accession")
    }
    for e in targets:
        c = verdicts.get(e.accession)
        if not c:
            continue
        # Organism/protein (§2): fill-blank, BEFORE the unknown-role short-circuit
        # so they're kept even when the model can't decide deposited-vs-cited.
        org = c.get("organism")
        if org and not e.organism:
            e.organism = str(org).strip() or None
        prot = c.get("protein")
        if prot and not e.protein:
            e.protein = str(prot).strip() or None

        llm_role = _LLM_ROLE.get(str(c.get("role")), Role.UNKNOWN)
        if llm_role is Role.UNKNOWN:
            continue
        # Regex↔LLM agreement → confidence nudge (§14), then adopt the refined role.
        regex_deposited = e.role in (Role.DEPOSITED, Role.DEPOSITED_CANDIDATE)
        agree = (regex_deposited and llm_role is Role.DEPOSITED) or (
            not regex_deposited and llm_role is Role.CITED
        )
        if e.confidence is not None:
            e.confidence = max(0.0, min(1.0, e.confidence + (0.10 if agree else -0.10)))
        e.role = llm_role
    return entities
