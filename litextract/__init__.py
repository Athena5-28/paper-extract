"""litextract — turn a literature search into structured structural-biology data.

The data-extraction half of a wider literature pipeline (the analysis half is the
*Literature Embedder*): it takes the embedder's CSV of papers (one DOI per row),
pulls each paper's full text, and extracts the **deposited** accessions a paper
contributes and the **undeposited** data it reports, accumulating everything into
one DOI-keyed corpus (see ``DESIGN.md``).

This package is a **Streamlit-free library** (§2). The lightweight, network-free
contract (``models`` + ``Config``) imports eagerly; the network-touching
entry points (``process_doi`` / ``run_batch``) are exposed **lazily** so
``import litextract`` never drags in ``requests``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import models
from .config import Config
from .models import (
    AccessionHit,
    AccessionType,
    DataClass,
    DataReference,
    DocFormat,
    ErrorClass,
    RefType,
    Role,
    Route,
    RouteKind,
    SectionedDoc,
    Status,
    StructureEntity,
)

__version__ = "0.1.0"

if TYPE_CHECKING:  # type-checkers only
    from .pipeline import PipelineResult, process_doi, run_batch

__all__ = [
    "Config",
    "models",
    "AccessionHit",
    "AccessionType",
    "DataClass",
    "DataReference",
    "DocFormat",
    "ErrorClass",
    "RefType",
    "Role",
    "Route",
    "RouteKind",
    "SectionedDoc",
    "Status",
    "StructureEntity",
    "process_doi",
    "run_batch",
    "PipelineResult",
    "__version__",
]

_LAZY = {"process_doi", "run_batch", "PipelineResult"}


def __getattr__(name: str):
    """Lazily expose the network-touching pipeline API (PEP 562) (§2)."""
    if name in _LAZY:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
