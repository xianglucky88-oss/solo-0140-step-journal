from dataclasses import dataclass


@dataclass(frozen=True)
class PrivateProgress:
    """Publicly observable progress. It never exposes losses, records, gradients or noise."""

    batches: int
    updates: int
    pending_examples: int
    window_batches: int
    epoch: int
    offset: int
    subjects: int


def private_summary(run):
    state, order = run.state, run.order
    return PrivateProgress(state.batches, state.updates, state.pending.examples, state.pending.batches,
                           order.epoch, order.offset, len(state.subjects))
