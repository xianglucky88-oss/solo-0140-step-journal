from dataclasses import dataclass
from .loss import mean_loss


@dataclass(frozen=True)
class Progress:
    batches: int
    updates: int
    pending_examples: int
    epoch: int
    offset: int
    mse: float


def summary(run):
    state, order = run.state, run.order
    return Progress(state.batches, state.updates, state.pending.examples, order.epoch, order.offset,
                    mean_loss(state.weights, run.dataset))
