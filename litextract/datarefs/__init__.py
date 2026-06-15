"""Undeposited-data (B/C) sub-pipeline — discover → fetch → parse → classify (§9).

Mirrors the article pipeline but for **data references** rather than the article
itself: it recovers the undeposited data a paper reports (designed sequences,
mutant constructs, computational models) that lives in **supplementary files**
and **external repositories**, not in deposited databases (those are §8).

Targets the **rung-2 / 80-20 boundary** only (§9, §14): JATS-tagged supplements
plus DataCite-/GitHub-resolvable repositories in clean formats (FASTA, .cif/.pdb,
.xlsx). Anything past that boundary (PDF-supplement table parsing = rung 3, figures
= rung 4) is deferred (§19).

The four stages and the orchestrator are re-exported here for convenience::

    from litextract.datarefs import run_datarefs

Each stage degrades gracefully: network failures leave ``file_path=None`` and a
note in ``parsed_payload``; a failed parse never crashes the run. Sibling modules
(``litextract.fetch``, ``litextract.extract``) are imported **lazily** inside the
functions that need them so this package stays independently importable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# Offline-core stages import eagerly (no network deps at module top). The
# network stage (``fetch``) imports ``requests`` at top, so it is re-exported
# LAZILY via PEP 562 ``__getattr__`` below — otherwise importing any offline
# submodule (discover/parse/classify) would transitively pull ``requests`` and
# break the offline-core guarantee (§2, §9).
from .classify import classify, run_datarefs
from .discover import discover
from .parse import parse_dataref

if TYPE_CHECKING:  # for type-checkers / IDEs only — not executed at runtime
    from .fetch import fetch_dataref

__all__ = [
    "discover",
    "fetch_dataref",
    "parse_dataref",
    "classify",
    "run_datarefs",
]


def __getattr__(name: str):
    """Lazily expose the network-stage ``fetch_dataref`` (PEP 562) (§9)."""
    if name == "fetch_dataref":
        from .fetch import fetch_dataref

        return fetch_dataref
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
