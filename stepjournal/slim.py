"""Alias module for :mod:`stepjournal.slimming`."""

from .slimming import *  # noqa: F401,F403
from .slimming import (  # noqa: F401
    SlimPlan, SlimmingResult, SlimmedLineageStore, LibraryGraph, RevisionNode,
    PayloadPortion, SlimResume, SlimmingError, SlimmingConflict,
    RevisionNotResumable, NotResumable, PayloadMissing, ReadBudgetExceeded,
    plan_slimming, load_library_graph, slim_library, plan_library_slim, slim,
    slim_in_place, build_slim_store, restore_slim_snapshot, evaluate_assignment,
)
