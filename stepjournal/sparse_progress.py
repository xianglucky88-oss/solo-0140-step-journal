"""Progress summaries for sparse regression training."""

from dataclasses import dataclass

from .sparse_model import mean_sparse_loss


@dataclass(frozen=True)
class SparseProgress:
    batches: int
    updates: int
    pending_examples: int
    epoch: int
    offset: int
    mse: float


def sparse_summary(run):
    state, order = run.state, run.order
    return SparseProgress(state.batches, state.updates, state.accumulated.examples, order.epoch, order.offset,
                          mean_sparse_loss(state.weights, run.dataset))
