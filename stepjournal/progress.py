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
    scale: int | None = None
    skips: int | None = None
    window_batches: int | None = None


def summary(run):
    state, order = run.state, run.order
    if run.mixed is None:
        return Progress(state.batches, state.updates, state.pending.examples, order.epoch, order.offset,
                        mean_loss(state.weights, run.dataset))
    return Progress(state.batches, state.updates, run.mixed.examples, order.epoch, order.offset,
                    mean_loss(state.weights, run.dataset), run.mixed.scale, run.mixed.skips,
                    run.mixed.batches)
