from math import isfinite

from .accumulator import Accumulator
from .gradient import gradient
from .optimizer import momentum_step
from .training_state import TrainingState
from .update import process_batch


def initial_state(width):
    return TrainingState.initial(width + 1)


def replay_original(commits, config, width):
    """Replay the recorded training through its original mini-batches."""
    state = initial_state(width)
    for window in commits:
        for batch in window.batches:
            state = process_batch(state, list(batch), config)
    return state


def apply_cancellation(state, width):
    """An empty replacement batch cancels the window without any optimizer step."""
    return TrainingState(state.weights, state.velocity, Accumulator.empty(width + 1),
                         state.updates, state.batches)


def apply_replacement(state, samples, batch_pattern, config):
    """One replacement window: a single optimizer step over every replacement sample.

    Gradients are evaluated at the window's starting weights, mirroring ``process_batch`` across
    the accumulation window, and the same finiteness guards apply.
    """
    if sum(batch_pattern) != len(samples) or any(size < 1 for size in batch_pattern):
        raise ValueError('replacement mini-batch pattern does not cover the replacement samples')
    width = len(state.weights) - 1
    pending = Accumulator.empty(width + 1)
    remaining = list(samples)
    for size in batch_pattern:
        chunk, remaining = remaining[:size], remaining[size:]
        derivative = _batch_gradient(state.weights, chunk)
        if not all(map(isfinite, derivative)):
            raise ArithmeticError('nonfinite accumulated gradient')
        pending = pending.add(derivative, len(chunk))
    weights, velocity = momentum_step(state.weights, state.velocity, pending.gradient, pending.examples, config)
    if not all(map(isfinite, (*weights, *velocity))):
        raise ArithmeticError('nonfinite optimizer state')
    return TrainingState(weights, velocity, Accumulator.empty(width + 1),
                         state.updates + 1, state.batches + len(batch_pattern))


def replacement_pattern(window, sample_count, batch_size):
    """Keep the original mini-batch sizes when lengths match; otherwise the standard schedule."""
    if sample_count == window.sample_count:
        return tuple(len(batch) for batch in window.batches)
    full, tail = divmod(sample_count, batch_size)
    return (batch_size,) * full + ((tail,) if tail else ())


def _batch_gradient(weights, rows):
    return gradient(weights, rows)
