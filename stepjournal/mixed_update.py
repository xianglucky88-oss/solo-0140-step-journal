from math import isfinite

from .accumulator import Accumulator
from .gradient import gradient
from .halffloat import round_float32, to_half
from .mixed import MixedState
from .training_state import TrainingState


def link_gradient(derivative, scale):
    """Scaled regression gradient as observed on the binary16 link.

    Each coordinate is the round-to-nearest-even binary16 result of the
    regression gradient multiplied by the current power-of-two loss scale.
    """
    factor = float(scale)
    return tuple(to_half(g * factor) for g in derivative)


def _commit(weights, velocity, pending, examples, scale, config):
    derivative = tuple(
        round_float32(round_float32(total / float(scale)) / examples) for total in pending
    )
    next_velocity = tuple(
        round_float32(round_float32(config.momentum * v) + g)
        for v, g in zip(velocity, derivative, strict=True)
    )
    next_weights = tuple(
        round_float32(w - round_float32(config.learning_rate * v))
        for w, v in zip(weights, next_velocity, strict=True)
    )
    if not all(map(isfinite, (*next_weights, *next_velocity, *derivative))):
        raise ArithmeticError('nonfinite mixed precision optimizer state')
    return next_weights, next_velocity


def process_mixed_batch(state, mixed, rows, config, mixed_config):
    """Consume one batch under mixed precision and return the next pair of states.

    Every consumed batch advances ``TrainingState.batches`` and the sample
    cursor, including batches whose window is skipped. An overflow discards the
    whole uncommitted window, keeps the master weights and velocity untouched,
    halves the scale (down to the floor) and clears the consecutive-success
    counter. Full windows commit through binary32-only arithmetic; reaching the
    growth interval arms a doubling that applies to the next opened window.
    """
    # A freshly opened window applies any scale change armed by the prior window.
    if mixed.batches == 0 and mixed.growth_due:
        mixed = MixedState(min(mixed_config.maximum_scale, mixed.scale * 2), 0,
                           mixed.skips, mixed.commits, mixed.pending, 0, 0, False)

    scaled = link_gradient(gradient(state.weights, rows), mixed.scale)
    consumed = state.batches + 1

    if not all(map(isfinite, scaled)):
        next_scale = max(mixed_config.minimum_scale, mixed.scale // 2)
        dropped = MixedState(next_scale, 0, mixed.skips + 1, mixed.commits,
                             (0.0,) * len(state.weights), 0, 0, False)
        return TrainingState(state.weights, state.velocity, state.pending,
                             state.updates, consumed), dropped

    pending = tuple(
        round_float32(total + value)
        for total, value in zip(mixed.pending, scaled, strict=True)
    )
    batches, examples = mixed.batches + 1, mixed.examples + len(rows)

    if batches != config.accumulation:
        return TrainingState(state.weights, state.velocity, state.pending,
                             state.updates, consumed), \
            MixedState(mixed.scale, mixed.successes, mixed.skips, mixed.commits,
                       pending, batches, examples, mixed.growth_due)

    weights, velocity = _commit(state.weights, state.velocity, pending, examples,
                                mixed.scale, config)
    successes = mixed.successes + 1
    growth_due = successes >= mixed_config.growth_interval
    if growth_due:
        successes = 0
    committed = MixedState(mixed.scale, successes, mixed.skips, mixed.commits + 1,
                           (0.0,) * len(weights), 0, 0, growth_due)
    return TrainingState(weights, velocity, Accumulator.empty(len(weights)),
                         state.updates + 1, consumed), committed
