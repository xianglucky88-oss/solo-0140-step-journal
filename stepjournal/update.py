from math import isfinite
from .accumulator import Accumulator
from .gradient import gradient
from .optimizer import momentum_step
from .training_state import TrainingState


def process_batch(state, rows, config):
    pending = state.pending.add(gradient(state.weights, rows), len(rows))
    if not all(map(isfinite, pending.gradient)):
        raise ArithmeticError('nonfinite accumulated gradient')
    weights, velocity, updates = state.weights, state.velocity, state.updates
    if pending.batches == config.accumulation:
        weights, velocity = momentum_step(weights, velocity, pending.gradient, pending.examples, config)
        if not all(map(isfinite, (*weights, *velocity))):
            raise ArithmeticError('nonfinite optimizer state')
        pending = Accumulator.empty(len(weights))
        updates += 1
    return TrainingState(weights, velocity, pending, updates, state.batches + 1)
