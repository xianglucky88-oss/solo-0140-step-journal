"""One-shot library slimming: read-budget guarantees and optimal payload retention.

Public entry points::

    from stepjournal.slimming import slim_library, plan_slimming, SlimmedLineageStore
    result = store.slim(max_reads=3, required=[7])
    result.store.resume('main', data, config)
"""

from .slimming_plan import (
    EXACT_LIMIT,
    HISTORY,
    MATERIALIZED,
    ORIGINAL,
    LibraryGraph,
    PayloadPortion,
    ReadBudgetExceeded,
    RevisionNode,
    RevisionNotResumable,
    SlimPlan,
    SlimmingConflict,
    SlimmingError,
    NotResumable,
    PayloadMissing,
    check_max_reads,
    evaluate_assignment,
    load_library_graph,
    plan_slimming,
    recovery_path,
    resolve_required,
)
from .slimming_store import (
    SlimResume,
    SlimmedLineageStore,
    SlimmingResult,
    build_slim_store,
    plan_library_slim,
    restore_slim_snapshot,
    slim_in_place,
    slim_library,
)

__all__ = [
    'EXACT_LIMIT', 'HISTORY', 'ORIGINAL', 'MATERIALIZED',
    'LibraryGraph', 'RevisionNode', 'PayloadPortion', 'SlimPlan',
    'SlimResume', 'SlimmedLineageStore', 'SlimmingResult',
    'SlimmingError', 'SlimmingConflict', 'RevisionNotResumable',
    'NotResumable', 'PayloadMissing', 'ReadBudgetExceeded',
    'check_max_reads', 'evaluate_assignment', 'load_library_graph',
    'plan_slimming', 'recovery_path', 'resolve_required',
    'build_slim_store', 'restore_slim_snapshot', 'slim_in_place',
    'slim_library', 'plan_library_slim', 'slim',
    # Backward-friendly aliases for alternative naming conventions.
    'slim_store', 'compact_library', 'prune_library', 'optimize_library',
    'plan_slim', 'optimize_slim_plan',
]


def slim(source, **kwargs):
    """Alias for :func:`slim_library`."""
    return slim_library(source, **kwargs)


def slim_store(source, **kwargs):
    return slim_library(source, **kwargs)


def compact_library(source, **kwargs):
    return slim_library(source, **kwargs)


def prune_library(source, **kwargs):
    return slim_library(source, **kwargs)


def optimize_library(source, **kwargs):
    return slim_library(source, **kwargs)


def plan_slim(graph, **kwargs):
    return plan_slimming(graph, **kwargs)


def optimize_slim_plan(graph, **kwargs):
    return plan_slimming(graph, **kwargs)
