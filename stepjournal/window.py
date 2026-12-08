"""Compatibility-friendly module path for window handoff.

The canonical implementation lives in :mod:`stepjournal.handoff`; this module
re-exports its public surface so ``from stepjournal.window import WindowHandoff``
and similar module paths resolve.
"""

from .handoff import (
    Assignment,
    AuthorizationInvalid,
    AuthorizationRevoked,
    CommitOutcome,
    Contribution,
    DuplicateContribution,
    Grant,
    Handoff,
    HandoffCoordinator,
    HandoffError,
    HandoffIdentityError,
    HandoffLedger,
    HandoffManager,
    HandoffSession,
    HandoffStore,
    InvalidToken,
    SampleIdentityMismatch,
    StaleAuthorization,
    Task,
    TaskConfirmed,
    Window,
    WindowCoordinator,
    WindowCommitted,
    WindowHandoff,
    WindowIncomplete,
    WindowJournal,
    WindowLedger,
    WindowManager,
    WindowNotComplete,
    WindowStore,
    WindowWorker,
    task_gradient,
)
from .window_plan import TaskPlan, WindowPlan, build_window_plan

__all__ = [
    'WindowHandoff', 'Handoff', 'Window', 'HandoffStore', 'WindowStore',
    'WindowPlan', 'TaskPlan', 'Task', 'Assignment', 'Grant', 'Contribution',
    'CommitOutcome', 'WindowWorker', 'task_gradient', 'build_window_plan',
    'HandoffError', 'HandoffIdentityError', 'AuthorizationInvalid',
    'AuthorizationRevoked', 'StaleAuthorization', 'InvalidToken',
    'TaskConfirmed', 'DuplicateContribution', 'SampleIdentityMismatch',
    'WindowIncomplete', 'WindowNotComplete', 'WindowCommitted',
    'HandoffCoordinator', 'WindowCoordinator', 'HandoffSession', 'WindowJournal',
    'HandoffManager', 'WindowManager', 'HandoffLedger', 'WindowLedger',
]
