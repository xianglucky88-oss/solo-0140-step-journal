from math import isfinite

from .sparse_accumulator import SparseAccumulator
from .sparse_data import row_entries
from .sparse_model import sparse_gradient
from .sparse_optimizer import l1_step


def process_sparse_batch(state, rows, config):
    """Accumulate one short batch; commit once the window reaches the threshold."""
    pending = state.pending.add(sparse_gradient(state.weights, row_entries(rows)), len(rows))
    if any(not isfinite(value) for value in pending.gradient.values()):
        raise ArithmeticError('nonfinite accumulated gradient')
    weights, updates = state.weights, state.updates
    if pending.batches == config.accumulation:
        weights = l1_step(weights, pending.gradient, pending.examples, config)
        pending = SparseAccumulator.empty()
        updates += 1
    return state.replace(weights=weights, pending=pending, updates=updates, batches=state.batches + 1)
